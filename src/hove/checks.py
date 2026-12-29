"""Is a pose, or a whole path of poses, inside the limits? Returns the reasons it is not."""
from __future__ import annotations

import numpy as np

from .kinematics import CUP_BELOW, CUP_RADIUS, CUP_TOP, Q_MAX, Q_MIN, Pose
from .scene import Scene

PAN_AXIS = np.array([0.0388353, 0.0])
G = np.array([0.0, 0.0, 9.81])


def pose_problems(q: np.ndarray, scene: Scene, holding: bool, tilt: bool = True, slip: float = 0.0, leaving: bool = False) -> list[str]:
    """Geometry checks on a batch of joint vectors. An empty list means every pose is fine.

    `slip` is how far the cup has sunk in the grip. It is noticed bit by bit, so the cup can turn out to be
    lower than allowed already. `leaving` accepts that for the first pose, as long as the rest go no lower.
    """
    q = np.atleast_2d(q)
    L, W = scene.limits, scene.workspace
    out = []
    if np.any(q[:, :5] < Q_MIN[:5] + L.margin) or np.any(q[:, :5] > Q_MAX[:5] - L.margin):
        out.append("joint_limit")
    if np.any(q[:, 5] < Q_MIN[5] - 1e-6) or np.any(q[:, 5] > Q_MAX[5] + 1e-6):
        out.append("joint_limit")
    P = Pose(q)
    pts, rad = P.arm_points()
    reach = np.hypot(P.grasp[:, 0] - PAN_AXIS[0], P.grasp[:, 1])
    if np.any(reach > W.r_max) or np.any(reach < W.r_min) or np.any(P.grasp[:, 2] > W.z_max):
        out.append("workspace")
    # The wrist and hand may come close to the desk; the jaws are thin, so the last
    # sphere is judged by the grasp point itself.
    low = pts[:, :-1, 2] - rad[:-1] * 0.8
    if np.any(low[:, 4:] < W.desk_clearance) or np.any(P.grasp[:, 2] < 0.014 + W.desk_clearance):
        out.append("desk")
    bottom = P.cup[:, 2] - CUP_BELOW
    if holding and np.any(bottom < -0.006):  # without the slip: a mat stops a cup that hangs low, and does no harm
        out.append("desk")
    bottom = bottom - slip
    start = bottom[0] - 0.003 if leaving and slip else np.inf
    for a in scene.keepouts:
        top = a.height + a.clearance
        hit = np.any(a.over(pts, 0.01) & (pts[..., 2] - rad * 0.8 < top))
        if holding:
            hit |= np.any(a.over(P.cup, CUP_RADIUS) & (bottom < min(top, max(start, a.height + 0.002))))
        if hit:
            out.append(f"keepout:{a.name}")
    if holding and tilt and np.any(P.cup_tilt > L.tilt):
        out.append("tilt")
    return list(dict.fromkeys(out))


def slosh(q0: np.ndarray, q1: np.ndarray, q2: np.ndarray, dt: float) -> float:
    """Angle between the cup and the water's surface over three consecutive commands."""
    P = Pose(np.stack([q0, q1, q2]))
    up = (P.cup[2] - 2 * P.cup[1] + P.cup[0]) / dt**2 + G
    return float(np.arccos(np.clip(P.cup_up[1] @ up / np.linalg.norm(up), -1, 1)))


def on_mat(q: np.ndarray, scene: Scene, slip: float = 0.0) -> str | None:
    """The set-down mat the cup is standing on or just above, if any."""
    P = Pose(q)
    c = P.cup[0]
    if c[2] - CUP_BELOW - slip > 0.012:
        return None
    az, r = np.arctan2(c[1], c[0] - PAN_AXIS[0]), np.hypot(c[0] - PAN_AXIS[0], c[1])
    for m in scene.set_down:
        if abs(az - m.az) <= m.az_tol and abs(r - m.r) <= m.r_tol:
            return m.name
    return None


__all__ = ["pose_problems", "slosh", "on_mat", "CUP_TOP"]
