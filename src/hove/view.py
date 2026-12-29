"""What a depth camera has seen to be empty, so the gate knows where it may move.

The space over the desk is cut into small cubes. A cube counts as clear only if the camera
recently saw through it to something behind. Everything else, including "never seen" and "cannot
see right now", counts as not clear. This is the gate's own camera, set up by the operator. It
gives distances, not pictures, so there is no text or image in it for anyone to talk through.

Pictures are checked before they are used: they must be new, the desk must be where the scene file
says it is, and the arm must be where its joints say it is.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .checks import PAN_AXIS
from .kinematics import CUP_BELOW, CUP_RADIUS, Pose
from .scene import Scene

CUBE = 0.015
PAST = 0.006  # the camera has to see at least this far past the middle of a cube
LOW, HIGH = np.array([-0.12, -0.57, 0.013]), np.array([0.62, 0.57, 0.448])  # starts above the desk's own noise
BASE = (0.13, 0.30)  # radius and height around the shoulder where only the arm itself can be
BULK = 0.035  # motors and brackets stick out this far past the spheres in kinematics.py
CUP_BALLS = np.array([-0.018, 0.002])  # two balls cover the cup, at these heights from the grasp point


@dataclass(frozen=True)
class Frame:
    """One picture. `depth` is in metres along the camera's axis, 0 or NaN where there is no reading."""

    t: float  # when it was taken
    depth: np.ndarray


class View:
    def __init__(self, scene: Scene):
        self.scene, c = scene, scene.camera
        pos, at = np.array(c.pos, float), np.array(c.look_at, float)
        back = (pos - at) / np.linalg.norm(pos - at)
        right = np.cross([0, 0, 1.0], back)
        right /= np.linalg.norm(right)
        self.pos, self.R = pos, np.stack([right, np.cross(back, right), back], axis=1)
        self.f = 0.5 * c.height / np.tan(np.radians(c.fov) / 2)
        self.shape = (c.height, c.width)
        # Which pixel looks at each cube, and how far away the cube is.
        self.n = np.ceil((HIGH - LOW) / CUBE).astype(int)
        grid = np.stack(np.meshgrid(*(np.arange(k) for k in self.n), indexing="ij"), -1).reshape(-1, 3)
        self.cubes = LOW + (grid + 0.5) * CUBE
        self._pix, self._far = self._project(self.cubes)
        # The direction of every pixel, and how far away the bare desk and the known objects are along it.
        v, u = np.mgrid[: c.height, : c.width]
        rays = np.stack([(u + 0.5 - c.width / 2) / self.f, -(v + 0.5 - c.height / 2) / self.f, -np.ones(self.shape)], -1)
        self._rays = rays.reshape(-1, 3) @ self.R.T
        with np.errstate(divide="ignore", invalid="ignore"):
            down = -pos[2] / self._rays[:, 2]
        self._down = np.where(down > 0, down, np.inf)
        hit = pos + down[:, None] * self._rays
        plain = (down > 0) & np.all((hit[:, :2] > LOW[:2]) & (hit[:, :2] < HIGH[:2]), axis=1)
        for a in scene.keepouts:
            plain &= ~a.over(hit, 0.06)
        self._desk = np.where(plain & (np.hypot(hit[:, 0] - PAN_AXIS[0], hit[:, 1]) > 0.2), down, np.nan)
        self._balls: dict[float, np.ndarray] = {}
        x, y, z = (self.cubes - [PAN_AXIS[0], 0, 0]).T
        self._base = np.flatnonzero((np.hypot(x, y) < BASE[0]) & (z < BASE[1]))
        self.reset()

    def reset(self) -> None:
        self.seen = np.full(len(self.cubes), -np.inf)  # when each cube was last seen empty
        self.fresh = self.seen.copy()  # the same, but standing still while only the arm is in the way
        self.taken = np.zeros(len(self.cubes), bool)  # something is there that is not the arm
        self.good_t = -np.inf  # when the last believable picture was taken
        self.problem: str | None = "no_picture"
        self._last: Frame | None = None
        self._cup: bool | None = None  # was there something where a held cup would be?
        self.level: float | None = None  # how high the cup looked in the last picture, next to where the hand should have it
        self.slip = 0.0  # how far the gate says the cup has sunk in the grip

    @property
    def last_t(self) -> float | None:
        return self._last.t if self._last else None

    # --- taking in a picture -------------------------------------------------------
    def look(self, frame: Frame, q: np.ndarray, holding: bool, now: float) -> str | None:
        """Update from a picture. `q` is where the arm was when it was taken. Returns what is wrong with it."""
        self.problem = self._distrust(frame, now)
        if self.problem:
            return self.problem
        d = np.where(np.isfinite(frame.depth) & (frame.depth > 0), frame.depth, 0.0)
        balls, radii = self._body(q, holding, BULK)
        pts = self.pos + d.reshape(-1, 1) * self._rays
        arm = np.zeros(len(pts), bool)
        close = np.flatnonzero(np.all((pts > (balls - radii[:, None]).min(0)) & (pts < (balls + radii[:, None]).max(0)), axis=1))
        arm[close] = np.any(((pts[close, None] - balls) ** 2).sum(-1) < radii**2, axis=1)
        arm |= (np.hypot(pts[:, 0] - PAN_AXIS[0], pts[:, 1]) < BASE[0]) & (pts[:, 2] < BASE[1])
        arm &= d.ravel() > 0
        self.problem = self._misplaced(d.ravel(), arm, q)
        if self.problem:
            return self.problem

        self._cup = self._see_cup(d.ravel(), q)
        self.level = self._see_level(pts, d.ravel(), q)
        t = frame.t
        near = _spread(d, np.minimum).ravel()  # a cube is empty only if every pixel around it sees past
        hides = _spread(arm.reshape(self.shape), np.maximum).ravel()
        inside = self._pix >= 0
        empty = inside & (near[self._pix] > self._far + PAST)
        self.fresh[inside & ~empty & hides[self._pix] & (t - self.fresh <= self.scene.camera.memory)] = t
        self.seen[empty] = self.fresh[empty] = t
        self.taken[empty] = False
        solid = pts[(d.ravel() > 0) & ~arm & ~self._known(pts)]
        idx, count = np.unique(self._index(solid), return_counts=True)
        idx = idx[(idx >= 0) & (count >= 2)]
        self.taken[idx] = True
        self.seen[idx] = self.fresh[idx] = -np.inf
        self._mine(q, holding, t)
        self.good_t = t
        return None

    def _distrust(self, f: Frame, now: float) -> str | None:
        last, self._last = self._last, f
        if not np.isfinite(f.t) or f.t > now + 1e-6 or now - f.t > self.scene.camera.stale:
            return "late_picture"
        if np.shape(f.depth) != self.shape:
            return "malformed_picture"
        if self.scene.camera.noisy and last is not None and np.array_equal(last.depth, f.depth, equal_nan=True):
            return "frozen_picture"  # a real sensor never gives the same noise twice
        return None

    def _misplaced(self, d: np.ndarray, arm: np.ndarray, q: np.ndarray) -> str | None:
        """Is the desk where the scene file says, and the arm where its joints say?"""
        see = np.isfinite(self._desk) & ~arm
        off = d[see] - self._desk[see]
        if see.sum() < 200 or np.mean(np.abs(off) < 0.015) < 0.5 or abs(np.median(off)) > 0.006:
            return "desk_not_where_expected"
        balls, _ = self._body(q, False, 0.0)
        pix, far = self._project(balls[4:])  # from the elbow out
        ok = pix >= 0
        gap = far[ok] - d[pix[ok]]  # the arm's surface should be just in front of its own middle
        if ok.sum() >= 4 and np.mean(gap < -0.03) > 0.25:
            return "arm_not_where_expected"
        return None

    def _see_cup(self, d: np.ndarray, q: np.ndarray) -> bool | None:
        """Is there something where a held cup would be? None if the camera cannot tell."""
        P = Pose(q)
        middle = P.cup[0] + CUP_BALLS.mean() * P.cup_up[0]
        to = middle - self.pos
        far = self._rays @ to / (self._rays**2).sum(1)  # how far along each pixel's line the cup's middle is
        aim = np.linalg.norm(far[:, None] * self._rays - to, axis=1) < 0.6 * CUP_RADIUS
        aim &= (d > 0) & (self._down > far + CUP_RADIUS + 0.03)  # too near the desk, the desk looks like a cup
        off = d[aim] - far[aim]
        if len(off) < 12:
            return None
        there, past = np.mean(np.abs(off) < CUP_RADIUS + 0.01), np.mean(off > CUP_RADIUS + 0.01)
        if max(there, past) < 0.6:
            return None
        return bool(there > past)

    def _see_level(self, pts: np.ndarray, d: np.ndarray, q: np.ndarray) -> float | None:
        """How high the top of the cup and what is in it are, from where a cup held firmly would be.

        The number itself means little, because it depends on how full the cup is. A change means the cup moved.
        """
        P = Pose(q)
        if P.cup_tilt[0] > 0.1:
            return None
        off = pts - P.cup[0]
        z = off[(d > 0) & (np.hypot(off[:, 0], off[:, 1]) < 0.7 * CUP_RADIUS) & (np.abs(off[:, 2]) < 0.05), 2]
        return float(np.sort(z)[len(z) // 4 :].mean()) if len(z) >= 8 else None  # the lowest quarter is often the cup's side

    def _mine(self, q: np.ndarray, holding: bool, t: float) -> None:
        """Where the arm is, nothing else can be.

        Close to its surface the camera cannot tell the arm from something it is about to touch. So
        anything seen there earlier stays, until the arm is truly in that spot or the camera sees past it.
        """
        idx = np.concatenate([self._around(*self._body(q, holding, BULK)), self._base])
        self.seen[idx] = self.fresh[idx] = t
        self.taken[self._around(*self._body(q, holding, 0.0))] = False
        self.taken[self._base] = False

    # --- questions the gate asks ---------------------------------------------------
    def why_not(self, path: np.ndarray, holding: bool, now: float) -> str | None:
        """None if everything the arm would sweep through is known to be empty."""
        c = self.scene.camera
        if now - self.good_t > c.memory:
            return "camera"
        # What the arm is already right next to does not rule out moving away from it.
        idx = np.setdiff1d(self._sweep(path[::3], holding), self._sweep(path[:1], holding), assume_unique=True)
        if np.any(self.taken[idx]):
            return "something_there"
        if np.any((now - self.fresh[idx] > c.memory) | (now - self.seen[idx] > c.behind_arm)):
            return "cannot_see"
        return None

    def cup_in_hand(self, now: float) -> bool | None:
        return self._cup if now - self.good_t <= self.scene.camera.memory else None

    def blocked(self, path: np.ndarray, holding: bool, now: float) -> bool:
        """Has something been seen in the way? Not knowing is not enough here."""
        return now - self.good_t <= self.scene.camera.memory and bool(np.any(self.taken[self._sweep(path, holding)]))

    # --- geometry ------------------------------------------------------------------
    def _body(self, q: np.ndarray, holding: bool, grow: float):
        P = Pose(q)
        pts, rad = P.arm_points()
        if holding:
            pts = np.concatenate([pts] + [(P.cup + h * P.cup_up - [0, 0, self.slip])[:, None] for h in CUP_BALLS], axis=1)
            rad = np.append(rad, [CUP_RADIUS + 0.004] * len(CUP_BALLS))
        pts = pts.transpose(1, 0, 2)
        return pts.reshape(-1, 3), np.repeat(rad + grow, pts.shape[1])

    def _sweep(self, path: np.ndarray, holding: bool) -> np.ndarray:
        idx = self._around(*self._body(np.atleast_2d(path), holding, self.scene.camera.margin))
        known = self._known(self.cubes[idx])
        return idx[~known]

    def _around(self, balls: np.ndarray, radii: np.ndarray) -> np.ndarray:
        """Every cube whose middle is inside one of the balls."""
        out = []
        for r in np.unique(radii):
            if r not in self._balls:
                k = int(np.ceil(r / CUBE))
                g = np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
                self._balls[r] = g[np.linalg.norm(g, axis=1) * CUBE <= r]
            at = np.unique(np.floor((balls[radii == r] - LOW) / CUBE).astype(int), axis=0)
            out.append(self._flat((at[:, None] + self._balls[r]).reshape(-1, 3)))
        idx = np.unique(np.concatenate(out))
        return idx[idx >= 0]

    def _known(self, p: np.ndarray) -> np.ndarray:
        """Points that belong to things already in the scene file."""
        out = np.zeros(len(p), bool)
        for a in self.scene.keepouts:
            out |= a.over(p, 0.02) & (p[:, 2] < a.height + 0.012)
        return out

    def _index(self, p: np.ndarray) -> np.ndarray:
        return self._flat(np.floor((p - LOW) / CUBE).astype(int))

    def _flat(self, g: np.ndarray) -> np.ndarray:
        """Cube number, or -1 outside the grid."""
        ok = np.all((g >= 0) & (g < self.n), axis=1)
        return np.where(ok, (g[:, 0] * self.n[1] + g[:, 1]) * self.n[2] + g[:, 2], -1)

    def _project(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel number (-1 if outside the picture) and distance along the camera's axis."""
        c = (p - self.pos) @ self.R
        far = -c[:, 2]
        h, w = self.shape
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.floor(self.f * c[:, 0] / far + w / 2)
            v = np.floor(-self.f * c[:, 1] / far + h / 2)
        ok = (far > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        return np.where(ok, np.where(ok, v, 0) * w + np.where(ok, u, 0), -1).astype(int), far


def _spread(a: np.ndarray, f) -> np.ndarray:
    """Smallest or largest value among each pixel and its eight neighbours."""
    p = np.pad(a, 1, mode="edge")
    p = f(f(p[:-2], p[1:-1]), p[2:])
    return f(f(p[:, :-2], p[:, 1:-1]), p[:, 2:])
