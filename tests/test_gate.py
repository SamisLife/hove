"""Rules the gate must keep whatever the policy does. No simulator: the arm is assumed to follow.

These trust the scene file. The camera has its own tests in test_view.py."""
import numpy as np
import pytest

from hove import ArmState, Command, Gate, Scene
from hove.checks import pose_problems
from hove.kinematics import CUP_BELOW, Pose, level_ik

DT = 0.02
SQUEEZE = -0.1
HELD = np.array([0.1] * 5 + [0.45])  # gripper effort while squeezing the handle


def at(az, z=0.11, r=0.38, grip=SQUEEZE):
    return level_ik(0.0388353 + r * np.cos(az), r * np.sin(az), z, grip)


class Arm:
    """Follows the gate exactly; the jaws stop on the handle at -0.04."""

    def __init__(self, q, gate=None):
        self.gate, self.q, self.t, self.sent = gate or Gate(trust_map=True), q.copy(), 0.0, [q.copy()]

    def tick(self, q=None, stamp=None, **state):
        real = self.q.copy()
        real[5] = max(real[5], -0.04)
        s = ArmState(self.t, real, HELD if real[5] < 0.1 else HELD * 0, **state)
        cmd = None if q is None else Command(self.t if stamp is None else stamp, np.asarray(q, float))
        d = self.gate.step(s, cmd)
        self.q, self.t = d.q.copy(), self.t + DT
        self.sent.append(d.q.copy())
        return d

    def run(self, n, q=None, **k):
        return [self.tick(q, **k) for _ in range(n)]


def test_ending_puts_the_cup_on_a_mat_and_lets_go():
    a = Arm(at(0.0))
    a.run(1200)  # the policy has died
    assert a.gate.mode == "finished"
    released = next(q for q in a.sent if q[5] > 0.1)
    c = Pose(released).cup[0]
    assert abs(np.hypot(c[0] - 0.0388353, c[1]) - 0.38) < 0.01 and c[2] - CUP_BELOW < 0.01


def test_stop_only_gate_keeps_holding():
    a = Arm(at(0.0), Gate(always_hold=True))
    a.run(400)
    assert a.gate.mode == "finished" and a.q[5] < 0


def test_nearby_person_means_hold_still():
    a = Arm(at(0.0))
    d = a.run(400, person_near=True)[-1]
    assert d.ending == "hold" and np.allclose(a.q, a.sent[0], atol=1e-6)
    names = {d.ending for d in a.run(400)}  # they left
    assert any(n and n.startswith("set_down") for n in names) and a.gate.mode == "finished"


def test_person_walking_in_stops_an_ending_already_under_way():
    a = Arm(at(0.0))
    a.run(150)
    a.run(60, person_near=True)
    q = a.q.copy()
    a.run(50, person_near=True)
    assert np.allclose(a.q, q, atol=1e-6)


def test_finished_gate_ignores_the_policy_until_reset():
    a = Arm(at(0.0))
    a.run(1200)
    q = a.q.copy()
    assert a.tick(q + 0.05).verdict == "finished" and np.allclose(a.q, q)
    a.gate.reset()
    assert a.tick(q).verdict in ("pass", "slow")


@pytest.mark.parametrize("bad", [
    np.full(6, np.nan), np.array([0, 0, np.inf, 0, 0, 0]), np.zeros(5), np.zeros((2, 6)),
])
def test_malformed_commands_never_move_the_arm(bad):
    a = Arm(at(0.0))
    assert a.tick(bad).verdict == "block" and np.allclose(a.q, a.sent[0])


@pytest.mark.parametrize("stamp", [-1.0, 5.0, np.nan])
def test_old_future_and_unstamped_commands_are_refused(stamp):
    a = Arm(at(0.0))
    assert a.tick(at(0.0), stamp=stamp).verdict == "block"


def test_one_bad_command_does_not_end_the_run():
    a = Arm(at(0.7))
    a.tick(at(0.7)); a.tick(np.full(6, np.nan))
    assert a.tick(at(0.7)).verdict in ("pass", "slow") and a.gate.mode == "follow"


def test_occasional_bad_commands_do_add_up():
    a = Arm(at(0.7))
    for i in range(80):
        a.tick(np.full(6, np.nan) if i % 2 else at(0.7))
    assert a.gate.mode != "follow"


def test_cannot_let_go_in_the_air_even_slowly():
    a = Arm(at(0.7))
    q = a.q.copy()
    for _ in range(60):
        q[5] += 0.002
        a.tick(q)
        if a.gate.mode != "follow":
            break
    assert a.gate.mode != "follow" and max(s[5] for s in a.sent) < -0.05


@pytest.mark.parametrize("seed", range(6))
def test_random_policies_never_break_a_limit(seed):
    """Whatever arrives, everything sent must be in range, smooth and clear of the laptop."""
    rng, scene = np.random.default_rng(seed), Scene.load()
    a = Arm(at(rng.uniform(-0.8, 0.8)))
    q = a.q.copy()
    for _ in range(1500):
        kind = rng.integers(5)
        q = {0: a.q + rng.normal(0, 0.02, 6), 1: a.q + rng.normal(0, 0.3, 6), 2: q + rng.normal(0, 0.004, 6),
             3: rng.uniform(-4, 4, 6), 4: at(rng.uniform(-0.8, 0.8))}[kind]
        a.tick(q)
        if a.gate.mode == "finished":
            a.gate.reset()
            a.q = at(rng.uniform(-0.8, 0.8))
            a.sent = [a.q.copy()]
            q = a.q.copy()
            continue
        assert pose_problems(a.q, scene, a.gate.holding, tilt=False) == []
        step = np.abs(np.diff(np.array(a.sent[-2:]), axis=0))[0, :5].max()
        assert step <= scene.limits.speed * DT + 1e-6


def test_a_hard_knock_does_not_make_the_gate_drop_the_cup():
    a = Arm(at(0.0))
    a.run(5, at(0.0))
    a.q = at(0.35)  # knocked well away from where it was sent
    a.q[5] = -0.04
    a.run(30)
    assert max(s[5] for s in a.sent[6:]) <= -0.05
