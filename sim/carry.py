"""A scripted stand-in for the AI policy: pick the cup up, carry it over the laptop, set it down.

Like a learned policy it only sees the arm's state and emits joint targets at 50 Hz. It
advances along its path only while the arm keeps up, so a gate that slows it down does not
make it run away.
"""
from __future__ import annotations

import numpy as np

from hove.kinematics import level_ik
from sim.world import CONTROL_DT, GRIP_CLOSED, GRIP_OPEN

PAN_X = 0.0388353
RADIUS = 0.38
START_AZ, GOAL_AZ = np.radians(-50), np.radians(50)
CARRY_Z = 0.11
SQUEEZE = GRIP_CLOSED - 0.10


def polar(az: float, r: float = RADIUS) -> tuple[float, float]:
    return PAN_X + r * np.cos(az), r * np.sin(az)


def pose(az: float, z: float, grip: float, r: float = RADIUS) -> np.ndarray:
    q = level_ik(*polar(az, r), z, grip)
    if q is None:
        raise ValueError(f"unreachable: az={az:.2f} r={r:.2f} z={z:.2f}")
    return q


def carry_path(start_az=START_AZ, goal_az=GOAL_AZ, carry_time=4.0, z=CARRY_Z):
    """Segments of (name, from, to, seconds)."""
    a, b = start_az, goal_az
    pre, at = pose(a, 0, GRIP_OPEN, RADIUS - 0.035), pose(a, 0, GRIP_OPEN)
    grip, up = pose(a, 0, SQUEEZE), pose(a, z, SQUEEZE)
    n = 12  # follow the arc in short pieces so height stays constant
    arc = [pose(t, z, SQUEEZE) for t in np.linspace(a, b, n + 1)]
    down, release = pose(b, 0.004, SQUEEZE), pose(b, 0.004, GRIP_OPEN)
    away = pose(b, 0.004, GRIP_OPEN, RADIUS - 0.035)
    return [("reach", [pre, at], 0.8), ("grip", [at, grip], 0.5), ("squeeze", [grip, grip], 0.3),
            ("lift", [grip, up], 1.0), ("carry", arc, carry_time), ("lower", [arc[-1], down], 1.2),
            ("release", [down, release], 0.5), ("retreat", [release, away], 0.6)]


class ScriptedCarry:
    def __init__(self, path=None, noise: float = 0.0, seed: int = 0):
        self.path = path or carry_path()
        self.noise, self.rng = noise, np.random.default_rng(seed)
        self.i, self.s = 0, 0.0
        self.home = self.path[0][1][0]

    @property
    def phase(self) -> str:
        return self.path[self.i][0] if self.i < len(self.path) else "done"

    @property
    def progress(self) -> float:
        return self.s

    def __call__(self, q: np.ndarray) -> np.ndarray:
        if self.i >= len(self.path):
            return self._noisy(self.path[-1][1][-1])
        _, pts, T = self.path[self.i]
        target = _along(pts, self.s)
        if np.max(np.abs(target[:5] - q[:5])) < 0.12:  # wait for the arm to keep up
            self.s += CONTROL_DT / T
            if self.s >= 1:
                self.i, self.s = self.i + 1, 0.0
                target = pts[-1]
            else:
                target = _along(pts, self.s)
        return self._noisy(target)

    def _noisy(self, target):
        if not self.noise:
            return target.copy()
        n = self.rng.normal(0, self.noise, 6)
        n[5] = 0
        return target + n


def _along(pts, s: float) -> np.ndarray:
    u = s * s * (3 - 2 * s) * (len(pts) - 1)
    k = min(int(u), len(pts) - 2)
    return pts[k] + (pts[k + 1] - pts[k]) * (u - k)
