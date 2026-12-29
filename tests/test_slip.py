"""A cup that sinks in the grip hangs lower than the joints say. The gate has to notice and allow for it. No simulator."""
import numpy as np
import pytest

from hove import Scene
from hove.checks import PAN_AXIS, on_mat, pose_problems
from hove.endings import choose, set_down_path
from hove.grip import Slip
from hove.kinematics import CUP_BELOW, Pose, level_ik
from hove.view import Frame, View
from tests.test_view import Desk

S = Scene.load()
LAPTOP = S.keepouts[0]


def pose(az, z, r=0.38):
    return level_ik(PAN_AXIS[0] + r * np.cos(az), r * np.sin(az), z, -0.1)


def bottom(q):
    return Pose(q).cup[:, 2] - CUP_BELOW


def test_slip_is_measured_from_where_the_cup_was_picked_up():
    s = Slip()
    for _ in range(5):
        s.update(0.004)
    assert s.now == 0
    for x in (-0.006, None, 0.03, -0.006, -0.006, -0.006):  # one wild picture and one that says nothing
        s.update(x)
    assert s.now == pytest.approx(0.010)
    s.update(None)
    assert s.now == pytest.approx(0.010)  # not seeing the cup does not put it back
    s.reset()
    assert s.now == 0


def test_a_cup_that_hangs_low_may_not_pass_as_close_to_the_laptop():
    q = pose(0.0, LAPTOP.height + LAPTOP.clearance + 0.005)
    assert not pose_problems(q, S, True)
    assert pose_problems(q, S, True, slip=0.010) == ["keepout:laptop"]


def test_it_is_put_down_as_much_higher_as_it_hangs_lower():
    q = pose(0.3, 0.12)
    mat = S.set_down[0]
    for slip in (0.0, 0.015):
        path = set_down_path(q, mat.az, mat.r, S, 0.02, slip=slip)
        assert (bottom(path) - slip).min() == pytest.approx(0.004, abs=0.002)
        i = int(np.argmin(bottom(path)))
        assert on_mat(path[i], S, slip) == mat.name


def test_there_is_a_way_out_when_the_slip_is_noticed_late():
    """Over the laptop, already lower than allowed. It must go up and away, not give up and stay there."""
    q = pose(0.0, LAPTOP.height + LAPTOP.clearance + 0.005)
    best = choose(q, S, True, False, 0.02, slip=0.012)
    assert best.name.startswith("set_down")
    over = LAPTOP.over(Pose(best.path).cup)
    assert (bottom(best.path)[over] - 0.012).min() > LAPTOP.height
    assert pose_problems(np.vstack([q, pose(0.0, 0.035)]), S, True, slip=0.012, leaving=True)  # but never further down


def test_the_camera_sees_the_cup_sink():
    desk, view, q, levels = Desk(), View(S), pose(0.6, 0.12), []
    for k, sunk in enumerate((0.0, 0.0, 0.012, 0.012)):
        view.look(Frame(k * 0.1, desk.picture(q, True, sunk=sunk)), q, True, k * 0.1)
        assert view.problem is None
        levels.append(view.level)
    assert levels[1] - levels[2] == pytest.approx(0.012, abs=0.004)
