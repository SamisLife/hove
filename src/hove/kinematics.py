"""SO-101 kinematics in plain numpy, vectorised over a batch of poses.

The gate must run on the arm's computer without a simulator installed, so it carries its
own copy of the geometry. `tests/test_kinematics.py` checks it against MuJoCo.

Joint order everywhere: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll,
gripper. Radians. These are the names and units Cyberwave's SO-101 twin and driver use.
"""
from __future__ import annotations

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
Q_MIN = np.array([-1.91986, -1.74533, -1.69, -1.65806, -2.74385, -0.17453])
Q_MAX = np.array([1.91986, 1.74533, 1.69, 1.65806, 2.84121, 1.74533])

# Fixed transforms (pos, quat wxyz) from each joint's parent, from so101_new_calib.xml.
_CHAIN = (
    ((0.0388353, 0.0, 0.0624), (0.0, 0.0, -1.0, 0.0)),
    ((-0.0303992, -0.0182778, -0.0542), (0.5, -0.5, -0.5, -0.5)),
    ((-0.11257, -0.028, 0.0), (0.70710678, 0.0, 0.0, 0.70710678)),
    ((-0.1349, 0.0052, 0.0), (0.70710678, 0.0, 0.0, -0.70710678)),
    ((0.0, -0.0611, 0.0181), (0.0172091, -0.0172091, 0.706897, 0.706897)),
)

# In the gripper frame: the approach direction is -z and the jaws close along x.
GRASP = np.array([0.0, 0.0, -0.092])  # midpoint between the pads
CUP_OFFSET = 0.048  # grasp point to cup centre, along the approach direction
CUP_BELOW = 0.034  # cup bottom below the grasp point
CUP_RADIUS = 0.032
CUP_TOP = 0.014  # top of the handle above the grasp point

# With the cup gripped upright, this wrist_roll makes the jaws close horizontally.
ROLL_LEVEL = np.pi / 2 + 0.0486795


def _rot(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


_FIXED = tuple((np.array(p), _rot(q)) for p, q in _CHAIN)


class Pose:
    """Forward kinematics for a batch of joint vectors, shape (n, 6)."""

    def __init__(self, q: np.ndarray):
        q = np.atleast_2d(np.asarray(q, float))
        n = len(q)
        p = np.zeros((n, 3))
        R = np.broadcast_to(np.eye(3), (n, 3, 3))
        self.origins = [p]
        for i, (dp, dR) in enumerate(_FIXED):
            p = p + R @ dp
            c, s, o, e = np.cos(q[:, i]), np.sin(q[:, i]), np.zeros(n), np.ones(n)
            Rz = np.stack([c, -s, o, s, c, o, o, o, e], axis=1).reshape(n, 3, 3)
            R = R @ dR @ Rz
            self.origins.append(p)
        self.R = R
        self.hand = p
        self.approach = -R[:, :, 2]
        self.grasp = p + R @ GRASP
        # Gripped at ROLL_LEVEL, the cup's up axis is the gripper's -y axis.
        self.cup_up = -R[:, :, 1]
        self.cup = self.grasp + CUP_OFFSET * self.approach

    @property
    def cup_tilt(self) -> np.ndarray:
        return np.arccos(np.clip(self.cup_up[:, 2], -1, 1))

    def arm_points(self) -> tuple[np.ndarray, np.ndarray]:
        """Spheres covering the moving links. Returns (n, k, 3) centres and (k,) radii."""
        _, _, lift, elbow, wrist, hand = self.origins
        segs = ((lift, elbow, 0.035, 4), (elbow, wrist, 0.032, 4), (wrist, hand, 0.032, 3),
                (hand, self.grasp, 0.030, 4))
        pts, rad = [], []
        for a, b, r, k in segs:
            for t in np.linspace(0, 1, k):
                pts.append(a + t * (b - a))
                rad.append(r)
        return np.stack(pts, axis=1), np.array(rad)


def level_ik(x: float, y: float, z: float, grip: float) -> np.ndarray | None:
    """Joint angles that hold the cup upright with its bottom centre at (x, y, z).

    With the cup level the shoulder, elbow and wrist angles sum to zero, so the arm is a
    two-link problem in a vertical plane. Returns None when the point is out of reach.
    """
    from math import acos, atan2, hypot

    dx, dy = x - 0.0388353, y
    pan = -atan2(dy, dx)
    # Planar geometry, measured once from the forward kinematics.
    r_goal, z_goal = hypot(dx, dy) - _TOOL_R, z + CUP_BELOW - _TOOL_Z
    a, b = r_goal - _S[0], z_goal - _S[1]
    d = hypot(a, b)
    if d > _L1 + _L2 or d < abs(_L1 - _L2):
        return None
    ang = atan2(b, a)
    c1 = (_L1**2 + d * d - _L2**2) / (2 * _L1 * d)
    c2 = (_L1**2 + _L2**2 - d * d) / (2 * _L1 * _L2)
    up = ang + acos(max(-1, min(1, c1)))  # elbow-up solution
    knee = np.pi - acos(max(-1, min(1, c2)))
    lift = _A1 - up
    elbow = (_A2 - (up - knee)) - lift
    q = np.array([pan, lift, elbow, -(lift + elbow), ROLL_LEVEL, grip])
    if np.any(q[:5] < Q_MIN[:5] + 0.02) or np.any(q[:5] > Q_MAX[:5] - 0.02):
        return None
    return q


def _measure() -> None:
    global _S, _L1, _L2, _A1, _A2, _TOOL_R, _TOOL_Z
    P = Pose(np.array([[0, 0, 0, 0, ROLL_LEVEL, 0]]))
    lift, elbow, wrist = (P.origins[i][0] for i in (2, 3, 4))
    pan_x = 0.0388353
    _S = (lift[0] - pan_x, lift[2])
    u, f = elbow - lift, wrist - elbow
    _L1, _L2 = float(np.hypot(u[0], u[2])), float(np.hypot(f[0], f[2]))
    _A1, _A2 = float(np.arctan2(u[2], u[0])), float(np.arctan2(f[2], f[0]))
    tool = P.cup[0] - wrist
    _TOOL_R, _TOOL_Z = float(tool[0]), float(tool[2])


_measure()
