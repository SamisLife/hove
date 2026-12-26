"""A simulated depth camera on a stand facing the arm. It can also go wrong, for the tests.

Like `sim/world.py`, this side knows nothing about the gate. Where the camera really is lives here;
where the gate thinks it is lives in `desk.yaml`.
"""
from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

POS, LOOK_AT, FOV = np.array([0.95, 0.0, 0.85]), np.array([0.30, 0.0, 0.05]), 55.0
W, H = 160, 120
EVERY, LATENCY = 0.1, 0.06  # seconds between pictures, and until one arrives
GLASS = 4  # shapes in this group are invisible to the camera, as clear glass often is to a real one

BROKEN = ("covered", "frozen", "slow", "nudged", "off")


def axes(pos: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Columns are the camera's right, up and backward directions."""
    back = (pos - at) / np.linalg.norm(pos - at)
    right = np.cross([0, 0, 1.0], back)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(back, right), back], axis=1)


class DepthCamera:
    def __init__(self, world, seed: int = 0):
        self.w, self.rng = world, np.random.default_rng([seed, 77])
        self.r = mujoco.Renderer(world.model, H, W)
        self.r.enable_depth_rendering()
        self.see = mujoco.MjvOption()
        self.see.geomgroup[GLASS] = 0
        self.cam = world.model.camera("depth").id
        self.home = world.model.cam_pos[self.cam].copy(), world.model.cam_quat[self.cam].copy()
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng([seed, 77])
        self.queue, self.next, self.broken, self.last = deque(), -np.inf, None, None
        self.w.model.cam_pos[self.cam], self.w.model.cam_quat[self.cam] = self.home

    def nudge(self, degrees: float = 4.0, metres: float = 0.02) -> None:
        """Someone knocks the stand. The gate is not told."""
        turn, move = self.rng.normal(size=3), self.rng.normal(size=3)
        q, out = np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, turn / np.linalg.norm(turn), np.radians(degrees))
        mujoco.mju_mulQuat(out, q, self.home[1])
        self.w.model.cam_quat[self.cam] = out
        self.w.model.cam_pos[self.cam] = self.home[0] + metres * move / np.linalg.norm(move)

    def fail(self, how: str) -> None:
        self.broken = how
        if how == "nudged":
            self.nudge()

    def _picture(self) -> np.ndarray:
        self.r.update_scene(self.w.data, camera="depth", scene_option=self.see)
        d = self.r.render().astype(np.float32)
        d += self.rng.normal(0, 1, d.shape).astype(np.float32) * (0.001 + 0.002 * d**2)  # a few millimetres at a metre
        d[self.rng.random(d.shape) < 0.005] = 0  # no reading
        return d

    def __call__(self) -> tuple[float, np.ndarray] | None:
        """The newest picture to have arrived since the last call, as (time taken, depth in metres)."""
        t = self.w.t
        if t >= self.next - 1e-9:
            self.next = t + EVERY
            if self.broken == "covered":
                d = np.full((H, W), 0.02, np.float32) + self.rng.normal(0, 1e-3, (H, W)).astype(np.float32)
            elif self.broken == "frozen" and self.last is not None:
                d = self.last  # the same picture again, with a new time on it
            else:
                d = self._picture()
            self.last = d
            if self.broken != "off":
                self.queue.append((t + (1.0 if self.broken == "slow" else LATENCY), t, d))
        out = None
        while self.queue and self.queue[0][0] <= t + 1e-9:
            out = self.queue.popleft()[1:]
        return out
