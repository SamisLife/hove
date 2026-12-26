import mujoco
import numpy as np
import pytest

from hove import kinematics as k
from sim.world import ARM_XML


@pytest.fixture(scope="module")
def arm():
    m = mujoco.MjModel.from_xml_path(str(ARM_XML))
    return m, mujoco.MjData(m)


def test_forward_kinematics_matches_mujoco(arm):
    m, d = arm
    rng = np.random.default_rng(0)
    qs = rng.uniform(k.Q_MIN, k.Q_MAX, (200, 6))
    P = k.Pose(qs)
    for i, q in enumerate(qs):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        g = m.body("gripper").id
        assert np.allclose(P.hand[i], d.xpos[g], atol=1e-5)
        assert np.allclose(P.R[i], d.xmat[g].reshape(3, 3), atol=1e-4)


def test_level_ik_reaches_target_with_cup_upright():
    hits = 0
    for x in np.linspace(0.15, 0.4, 6):
        for y in np.linspace(-0.25, 0.25, 7):
            for z in (0.0, 0.08, 0.15):
                q = k.level_ik(x, y, z, 0.0)
                if q is None:
                    continue
                hits += 1
                P = k.Pose(q)
                want = np.array([x, y, z + k.CUP_BELOW])
                assert np.allclose(P.cup[0], want, atol=2e-3), (x, y, z, P.cup[0])
                assert P.cup_tilt[0] < np.radians(0.5)
    assert hits > 40
