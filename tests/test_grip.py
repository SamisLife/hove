"""A broken gripper sensor must not make the gate think the hand is empty. No simulator."""
import numpy as np
import pytest

from hove import ArmState, Command, Frame, Gate, Scene
from hove.grip import Grip
from hove.kinematics import CUP_BELOW, Pose
from tests.test_gate import DT, HELD, at
from tests.test_view import Desk

RULES = Scene.load().grip
JAWS = -0.04  # where the handle stops them


def feel(grip, seconds, angle, load, asked, seen=False):
    for _ in range(round(seconds / DT)):
        out = grip.update(angle, load, asked, seen)
    return out


@pytest.mark.parametrize("angle, load, asked, seen", [
    (JAWS, 0.45, -0.1, False),  # everything works, the camera cannot see the cup
    (JAWS, 0.0, -0.1, None),  # no load reading
    (0.6, 0.0, -0.1, None),  # reads wide open although it was told to close
    (-0.1, 0.0, -0.1, True),  # repeats what it was told, but the camera sees a cup
])
def test_one_clue_is_enough(angle, load, asked, seen):
    assert feel(Grip(RULES, DT), 0.4, angle, load, asked, seen)


def test_an_empty_hand_that_closes_is_empty():
    g = Grip(RULES, DT)
    for a in np.arange(0.6, -0.17, -0.05):  # closing: the motor works and the jaws lag behind
        g.update(a, 0.45, a - 0.2, False)
    assert not feel(g, 0.5, -0.17, 0.0, -0.17)


def test_opening_the_hand_empties_it():
    g = Grip(RULES, DT)
    feel(g, 0.3, JAWS, 0.45, -0.1)
    assert not feel(g, DT, 0.6, 0.45, 0.6, seen=True)  # the cup is still right there, on the mat


def test_not_being_able_to_see_is_not_seeing_an_empty_hand():
    g = Grip(RULES, DT)
    feel(g, 0.3, -0.1, 0.0, -0.1, True)
    assert feel(g, 2.0, -0.1, 0.0, -0.1, None) and not feel(g, 0.5, -0.1, 0.0, -0.1, False)


BROKEN = {
    "zero": lambda angle, sent: (angle, 0.0),
    "open": lambda angle, sent: (0.6, 0.0),
    "repeats": lambda angle, sent: (sent, 0.0),
}


def run(gate, broken, seconds, cmd=None, knock=False):
    """A healthy carry, then `cmd` is sent. Returns every target. "zero" is broken from the start, the others after 0.5 s."""
    desk, q, sent = Desk(), at(0.3), []
    for i in range(round(seconds / DT)):
        t = i * DT
        real = q.copy()
        real[5] = max(real[5], JAWS)
        if knock and i == 60:
            real[0] += 0.35
        read, load = real.copy(), (HELD if real[5] < 0.1 else HELD * 0).copy()
        if t >= 0.5 or broken == "zero":
            read[5], load[5] = BROKEN[broken](real[5], q[5])
        frame = None
        if gate.view and i % 5 == 0:
            frame = Frame(t, desk.picture(real, real[5] < 0.1))
        want = at(0.3) if t < 0.8 else cmd(sent[-1]) if cmd else None
        d = gate.step(ArmState(t, read, load, frame=frame), None if want is None else Command(t, want))
        q = d.q.copy()
        sent.append(q)
    return np.array(sent)


def in_the_air(q):
    return Pose(q).cup[0, 2] - CUP_BELOW > 0.012


@pytest.mark.parametrize("trust_map", [False, True])  # with and without a camera
@pytest.mark.parametrize("broken", BROKEN)
def test_a_broken_sensor_does_not_let_the_policy_drop_or_tip_the_cup(broken, trust_map):
    def let_go(last):
        q = last.copy(); q[5] = 0.6; return q

    def tip(last):
        q = last.copy(); q[4] += 0.006; return q

    for cmd in (let_go, tip):
        sent = run(Gate(trust_map=trust_map), broken, 4, cmd)
        up = np.array([in_the_air(q) for q in sent])
        assert sent[up, 5].max() < JAWS - 0.01
        assert Pose(sent).cup_tilt.max() < 0.25


@pytest.mark.parametrize("broken", BROKEN)
def test_a_knock_with_a_broken_sensor_does_not_open_the_hand(broken):
    sent = run(Gate(), broken, 1.5, lambda last: at(0.3), knock=True)
    assert sent[:, 5].max() < JAWS - 0.01
