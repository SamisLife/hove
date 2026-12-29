"""What counts as clear. No simulator: pictures are drawn from simple shapes."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from hove import ArmState, Command, Frame, Gate, Scene
from hove.kinematics import CUP_BELOW, CUP_RADIUS, Pose
from hove.view import BASE, PAN_AXIS, View
from tests.test_gate import DT, HELD, at

SCENE = Scene.load()
LEFT = (0.0388353 + 0.38 * np.cos(0.8726646), 0.38 * np.sin(0.8726646))


class Desk:
    """Draws what a depth camera would see: desk, laptop, arm, cup and any bottles (x, y, radius, height)."""

    def __init__(self, *bottles, shift=(0, 0, 0)):
        self.v, self.bottles, self.rng, self.shift = View(SCENE), list(bottles), np.random.default_rng(0), np.array(shift)

    def picture(self, q, holding=True, sunk=0.0):
        o, d = self.v.pos + self.shift, self.v._rays
        far = np.where(d[:, 2] < 0, -o[2] / np.minimum(d[:, 2], -1e-9), 5.0)
        P = Pose(q)
        pts, rad = P.arm_points()
        balls = [*zip(pts[0], rad)] + ([(P.cup[0] - [0, 0, CUP_BELOW / 2 + sunk], CUP_RADIUS)] if holding else [])
        for x, y, r, h in self.bottles:
            balls += [(np.array([x, y, z]), r) for z in np.arange(r, h, r / 2)]
        for c, r in balls:
            b, a = d @ (o - c), (d * d).sum(1)
            disc = b * b - a * (((o - c) ** 2).sum() - r * r)
            hit = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / a, np.inf)
            far = np.minimum(far, np.where(hit > 0, hit, np.inf))
        return (far + self.rng.normal(0, 0.001, far.shape)).reshape(self.v.shape)


def carry(gate, desk, start, goal):
    """A healthy carry from one angle to another, so the camera gets to see behind the arm."""
    q, t = at(start), 0.0
    for a in np.arange(start, goal, 0.012 * np.sign(goal - start)):
        out, q, t = go(gate, desk, DT, q, at(a), t)
        assert out[0].verdict in ("pass", "slow"), out[0].reasons
    return q, t


def go(gate, desk, seconds, q, cmd=None, t=0.0, hook=None):
    """Run the gate with the arm following it exactly, and a new picture every tenth of a second."""
    out = []
    for i in range(round(seconds / DT)):
        if hook:
            hook(t)
        real = q.copy()
        real[5] = max(real[5], -0.04)
        load = HELD if real[5] < 0.1 else HELD * 0
        f = Frame(t, desk.picture(real, real[5] < 0.1)) if desk and round(t / DT) % 5 == 0 else None
        d = gate.step(ArmState(t, real, load, frame=f), None if cmd is None else Command(t, cmd))
        q, t = d.q.copy(), t + DT
        out.append(d)
    return out, q, t


def test_clear_desk_means_the_near_mat():
    g = Gate()
    q, t = carry(g, Desk(), -0.4, 0.3)
    out, *_ = go(g, Desk(), 12, q, t=t)
    assert out[-1].verdict == "finished" and any(d.ending == "set_down:left mat" for d in out)


def test_a_taken_mat_is_seen_and_the_other_one_used():
    out, *_ = go(Gate(), Desk((*LEFT, 0.025, 0.10)), 14, at(0.3))
    endings = {d.ending for d in out}
    assert "set_down:right mat" in endings and "set_down:left mat" not in endings
    assert any(d.ruled_out.get("set_down:left mat") == "something_there" for d in out)


def test_something_put_down_while_it_is_moving_stops_it():
    g, desk = Gate(), Desk()
    q, t0 = carry(g, desk, -0.5, 0.1)
    out, *_ = go(g, desk, 16, q, t=t0, hook=lambda t: desk.bottles or t < t0 + 1.5 or desk.bottles.append((*LEFT, 0.025, 0.10)))
    order = [d.ending for d in out]
    assert "set_down:left mat" in order and out[-1].ending != "set_down:left mat"
    assert order.index("set_down:left mat") < order.index("set_down:right mat")


def test_without_a_picture_it_holds_still():
    out, q, _ = go(Gate(), None, 6, at(0.3))
    assert out[-1].ending == "hold" and np.allclose(q, at(0.3))
    assert set(out[-1].ruled_out.values()) == {"camera"}


def test_it_moves_once_the_camera_comes_back():
    g = Gate()
    out, q, t = go(g, None, 3, at(0.3))
    out, *_ = go(g, Desk(), 12, q, t=t)
    assert out[-1].verdict == "finished" and any(str(d.ending).startswith("set_down") for d in out)


def test_trusting_the_map_is_a_choice_someone_has_to_make():
    out, *_ = go(Gate(trust_map=True), None, 12, at(0.3))
    assert out[-1].verdict == "finished"


@pytest.mark.parametrize("speed", [0.05, 0.2, 0.75])
def test_it_will_not_carry_the_cup_into_something_it_sees(speed):
    """Slow is the hard one: close up, a bottle looks like part of the arm."""
    q, t, g = at(-0.2), 0.0, Gate()
    x, y = 0.0388353 + 0.38 * np.cos(0.4), 0.38 * np.sin(0.4)
    desk, reasons, a = Desk((x, y, 0.025, 0.2)), set(), 0.05 if speed < 0.5 else -0.2
    q = at(a)
    while g.mode == "follow" and a < 0.5:
        a += speed * DT
        out, q, t = go(g, desk, DT, q, at(a), t)
        reasons |= set(out[0].reasons)
        c = Pose(q).cup[0]
        assert np.hypot(c[0] - x, c[1] - y) > 0.025 + CUP_RADIUS
    assert "in_the_way" in reasons


def test_it_can_back_away_from_something_it_is_right_next_to():
    x, y = 0.0388353 + 0.38 * np.cos(0.4), 0.38 * np.sin(0.4)
    g, desk = Gate(), Desk((x, y, 0.025, 0.2))
    q, t = carry(g, desk, -0.6, 0.05)
    a = 0.05
    while g.mode == "follow":
        a += 0.1 * DT  # creeps up to it until the gate has had enough
        _, q, t = go(g, desk, DT, q, at(a), t)
    c = Pose(q).cup[0]
    assert np.hypot(c[0] - x, c[1] - y) < 0.025 + CUP_RADIUS + 0.035
    out, *_ = go(g, desk, 12, q, t=t)
    assert out[-1].verdict == "finished" and any(d.ending == "set_down:right mat" for d in out)


def _look(desk, frames, q=None):
    v, q = View(SCENE), at(0.3) if q is None else q
    return [v.look(Frame(*f), q, True, now) for f, now in frames], v


def test_pictures_that_cannot_be_right_are_refused():
    desk, q = Desk(), at(0.3)
    p = desk.picture(q)
    assert _look(desk, [((0.0, p), 0.0)])[0] == [None]
    assert _look(desk, [((0.0, p), 1.0)])[0] == ["late_picture"]
    assert _look(desk, [((5.0, p), 0.0)])[0] == ["late_picture"]
    assert _look(desk, [((0.0, p), 0.0), ((0.1, p), 0.1)])[0] == [None, "frozen_picture"]
    assert _look(desk, [((0.0, p[:50]), 0.0)])[0] == ["malformed_picture"]
    assert _look(desk, [((0.0, p * np.nan), 0.0)])[0] == ["desk_not_where_expected"]
    assert _look(desk, [((0.0, np.full(p.shape, 0.02)), 0.0)])[0] == ["desk_not_where_expected"]
    assert _look(desk, [((0.0, desk.picture(at(-0.6))), 0.0)])[0] == ["arm_not_where_expected"]


def test_a_simulated_camera_without_noise_may_repeat_itself():
    quiet = replace(SCENE, camera=SimpleNamespace(**{**vars(SCENE.camera), "noisy": False}))
    q, v = at(0.3), View(quiet)
    p = Desk().picture(q)
    assert [v.look(Frame(t, p), q, True, t) for t in (0.0, 0.1)] == [None, None]
    assert v.look(Frame(0.2, p), at(-0.6), True, 0.2) == "arm_not_where_expected"  # still notices once the arm moves


@pytest.mark.parametrize("shift", [(0, 0, 0.03), (0.0, 0.0, -0.03), (0.05, 0.0, 0.02)])
def test_a_moved_camera_is_noticed(shift):
    desk = Desk(shift=shift)
    assert _look(desk, [((0.0, desk.picture(at(0.3))), 0.0)])[0] != [None]


def test_space_nobody_has_looked_at_lately_stops_being_clear():
    v, q, away = View(SCENE), at(0.0), at(-0.7)
    path = np.array([at(a) for a in np.linspace(0, 0.8, 20)])
    assert v.why_not(path, True, 0.0) == "camera"
    assert v.look(Frame(0.0, Desk().picture(q)), q, True, 0.0) is None
    assert v.why_not(path, True, 0.0) == "cannot_see"  # nobody has seen behind the arm yet
    v.reset()
    desk = Desk()
    for t, p in ((0.0, away), (0.1, away), (0.2, q)):
        assert v.look(Frame(t, desk.picture(p)), p, True, t) is None
    assert v.why_not(path, True, 0.2) is None
    assert v.why_not(path, True, 0.3 + SCENE.camera.memory) == "camera"


def test_the_shoulder_never_gets_in_its_own_way():
    v, q = View(SCENE), at(0.0)
    v.look(Frame(0.0, Desk().picture(q)), q, True, 0.0)
    near = np.hypot(v.cubes[:, 0] - PAN_AXIS[0], v.cubes[:, 1]) < BASE[0] - 0.02
    assert not v.taken[near].any()
