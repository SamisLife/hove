"""Ways to end a motion, and how the gate chooses between them.

Stopping is one candidate among several. Every candidate is a complete path checked
against the same limits as any other motion, and the one with the least expected harm
wins. A stopped arm is scored for the time it would sit there holding a full cup.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .checks import PAN_AXIS, pose_problems
from .kinematics import CUP_BELOW, Pose, level_ik
from .scene import Scene


# Share of the carrying limits an ending may use. Faster means less time holding the cup.
PACE = 1.0


@dataclass
class Ending:
    name: str
    path: np.ndarray  # (n, 6), one row per control step
    harm: float
    considered: dict[str, float] = field(default_factory=dict)
    ruled_out: dict[str, str] = field(default_factory=dict)
    lets_go: int = 0  # the row of `path` where the jaws open


def choose(q: np.ndarray, scene: Scene, holding: bool, person_near: bool, dt: float, why_not=None, slip: float = 0.0) -> Ending:
    """The least harmful way to finish from joint vector `q`, with the arm at rest.

    `why_not(path)` says why a path cannot be vouched for, or None if the camera saw that it is clear.
    """
    out = {}
    options = [_score("hold", q[None], scene, holding, person_near, dt)]
    if holding:
        for m in scene.set_down:
            path = set_down_path(q, m.az, m.r, scene, dt, slip=slip)
            if path is None or _path_problems(path, scene, slip):
                out[f"set_down:{m.name}"] = "out_of_reach"
            elif why := why_not and why_not(path[: _releasing(path)]):
                out[f"set_down:{m.name}"] = why
            else:
                options.append(_score(f"set_down:{m.name}", path, scene, holding, person_near, dt))
    best = min(options, key=lambda e: e.harm)
    best.considered = {e.name: round(e.harm, 1) for e in options}
    best.ruled_out = out
    return best


def way_out(q: np.ndarray, scene: Scene, dt: float, slip: float = 0.0) -> bool:
    """Is there somewhere to put the cup down from here? Coarse, so it can run every tick."""
    for m in scene.set_down:
        path = set_down_path(q, m.az, m.r, scene, dt, coarse=True, slip=slip)
        if path is not None and not _path_problems(path, scene, slip):
            return True
    return False


def _path_problems(path: np.ndarray, scene: Scene, slip: float) -> list[str]:
    # The start may already be slightly tilted; the path's job is to level it.
    return pose_problems(path[: _releasing(path)], scene, True, tilt=False, slip=slip, leaving=True)


def _releasing(path: np.ndarray) -> int:
    opening = np.nonzero(path[:, 5] > path[0, 5] + 0.05)[0]
    return int(opening[0]) if len(opening) else len(path)


def _score(name, path, scene, holding, person_near, dt) -> Ending:
    h = scene.harm
    if not holding:
        return Ending(name, path, 0.0, lets_go=len(path))
    P = Pose(path)
    over = np.zeros(len(path), bool)
    for a in scene.no_spill:
        over |= a.over(P.cup, 0.03)
    rate = np.where(over, h.holding_over_no_spill, h.holding)
    n = _releasing(path)
    harm = float(rate[:n].sum() * dt)
    if n == len(path):  # never lets go: someone has to come and take the cup
        harm += float(rate[-1] * h.wait)
    if person_near and len(path) > 1:
        harm += h.moving_near_person * len(path) * dt
    return Ending(name, path, harm, lets_go=n)


def set_down_path(q, az, r, scene: Scene, dt: float, coarse: bool = False, slip: float = 0.0) -> np.ndarray | None:
    """Level the cup, rise if needed, swing round to a mat, lower, let go, back away.

    A cup that has sunk in the grip by `slip` is carried and put down that much higher.
    """
    c = Pose(q).cup[0]
    az0 = np.arctan2(c[1], c[0] - PAN_AXIS[0])
    r0 = np.hypot(c[0] - PAN_AXIS[0], c[1])
    z0 = c[2] - CUP_BELOW
    grip = q[5]

    def at(a, rr, z, g=grip):
        return level_ik(PAN_AXIS[0] + rr * np.cos(a), rr * np.sin(a), z, g)

    top = max([a.height + a.clearance for a in scene.keepouts], default=0.0) + 0.02 + slip
    zc = max(z0, top)
    r0c = float(np.clip(r0, 0.29, 0.46))
    n = 4 if coarse else 12
    keys = [q, at(az0, r0c, z0), at(az0, r0c, zc)]
    keys += [at(a, rr, zc) for a, rr in zip(np.linspace(az0, az, n + 1)[1:], np.linspace(r0c, r, n + 1)[1:])]
    keys += [at(az, r, 0.03 + slip), at(az, r, 0.004 + slip)]
    if any(k is None for k in keys):
        return None
    if coarse:
        return np.array(keys)
    v, acc = scene.limits.carry_speed * PACE, scene.limits.carry_accel * PACE
    parts = [_trace(keys[:2], v, acc, dt), _trace(keys[1:3], v, acc, dt), _trace(keys[2 : 3 + n], v, acc, dt),
             _trace(keys[2 + n :], v * 0.8, acc, dt)]
    down = keys[-1]
    opened, away = at(az, r, 0.004 + slip, 0.6), at(az, r - 0.035, 0.004 + slip, 0.6)
    if opened is None or away is None:
        return None
    parts += [_trace([down, opened], 1.2, 6.0, dt), _trace([opened, away], 0.8, 4.0, dt)]
    return np.vstack(parts)


def _trace(keys, v: float, acc: float, dt: float) -> np.ndarray:
    """Follow key poses with a smooth start and stop, within a joint speed and acceleration."""
    keys = np.array(keys)
    seg = np.max(np.abs(np.diff(keys, axis=0)), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    D = s[-1]
    if D < 1e-6:
        return keys[:1]
    T = max(1.875 * D / v, np.sqrt(5.78 * D / acc))  # minimum-jerk peak speed and acceleration
    u = np.linspace(0, 1, max(2, int(np.ceil(T / dt)) + 1))[1:]
    d = D * (10 * u**3 - 15 * u**4 + 6 * u**5)
    return np.stack([np.interp(d, s, keys[:, j]) for j in range(keys.shape[1])], axis=1)
