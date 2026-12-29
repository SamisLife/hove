"""The gate: the last thing between a policy and the motors.

Call `Gate.step` once per control tick with the arm's own readings and whatever the policy
asked for. It returns the joint targets to send and why. It never sees the policy, the
prompt or the policy's camera, and it treats every command as untrusted input.

It has a depth camera of its own, and moves the arm by itself only through space that camera
has seen to be empty. Without one it holds still, unless told to trust the scene file.

Three states:
  follow   pass commands on, slowed to the limits; refuse the ones that break a rule
  ending   refusals added up, so the gate drives the arm to the least harmful finish
  finished the arm rests there until a person calls `reset`
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from . import endings
from .checks import on_mat, pose_problems, slosh
from .grip import Grip, Slip
from .kinematics import Q_MAX, Q_MIN, Pose
from .scene import Scene
from .view import Frame, View


@dataclass(frozen=True)
class ArmState:
    t: float
    q: np.ndarray
    load: np.ndarray
    person_near: bool = False  # from a sensor the operator trusts, never from the policy
    frame: Frame | None = None  # the newest picture from the gate's own depth camera


@dataclass(frozen=True)
class Command:
    t: float  # when the policy produced it
    q: np.ndarray


@dataclass(frozen=True)
class Decision:
    t: float
    q: np.ndarray
    verdict: str  # pass | slow | block | ending | finished
    reasons: tuple[str, ...] = ()
    ending: str | None = None
    considered: dict[str, float] = field(default_factory=dict)
    ruled_out: dict[str, str] = field(default_factory=dict)  # endings it could not vouch for, and why


class Gate:
    def __init__(self, scene: Scene | None = None, dt: float = 0.02, always_hold: bool = False,
                 trust_map: bool = False):
        self.scene = scene or Scene.load()
        self.dt = dt
        self.always_hold = always_hold  # the ordinary "just stop" gate, for comparison
        self.view = None if trust_map else View(self.scene)  # trust_map: move without looking
        self.grip = Grip(self.scene.grip, dt)
        self.slip = Slip()
        self.reset()

    @property
    def holding(self) -> bool:
        return self.grip.holding

    def reset(self) -> None:
        self.mode = "follow"
        self.grip.reset()
        self.slip.reset()
        self._ref = self._prev = None  # last two targets sent
        self._strikes = 0.0
        self._why: Counter[str] = Counter()
        self._last_cmd_t = -np.inf
        self._loiter = {a.name: 0.0 for a in self.scene.no_spill}
        self._plan: endings.Ending | None = None
        self._i = 0
        self._been: deque = deque(maxlen=60)  # where the arm was lately, to match with pictures
        self._new_picture = False
        if self.view:
            self.view.reset()

    # --- one tick ----------------------------------------------------------------
    def step(self, state: ArmState, cmd: Command | None, now: float | None = None) -> Decision:
        now = self._now = state.t if now is None else now
        if self._ref is None:
            if not _finite(state.q):
                raise ValueError("the first arm reading must be valid")
            self._anchor(state)
        trusted = _finite(state.q) and _finite(state.load) and now - state.t <= self.scene.timing.stale
        if trusted:
            self._sense(state)
        self._new_picture = trusted and self._look(state, now)

        if self.mode == "finished":
            return self._send(now, self._ref, "finished")
        if self.mode == "ending":
            return self._continue_ending(state, now, trusted)

        problems = [] if trusted else ["arm_reading"]
        if trusted and np.max(np.abs(state.q[:5] - self._ref[:5])) > self.scene.limits.tracking:
            # The arm is not where it was sent: knocked, jammed or limp. Start again from
            # where it really is rather than dragging it back.
            self._anchor(state)
            problems.append("tracking")
        problems += self._command_problems(cmd, now)
        target, shaped = self._ref, False
        if not problems:
            target, shaped = self._shape(cmd.q)
            problems = self._motion_problems(target)
        if not problems:
            self._strikes = max(0.0, self._strikes - 0.2 * self.dt)
            return self._send(now, target, "slow" if shaped else "pass")

        self._strikes += self.dt
        self._why.update(problems)
        if self._strikes >= self.scene.timing.grace:
            self.mode = "ending"
            self._plan = None
        return self._send(now, self._brake(), "block", problems)

    # --- reading the arm ---------------------------------------------------------
    def _anchor(self, state: ArmState) -> None:
        """Start again from where the arm really is, without losing the grip.

        Jaws closed on an object rest where the object stops them. Sending that same angle
        back would stop the squeeze and drop it, so the target stays past it.
        """
        q, g = np.clip(state.q, Q_MIN, Q_MAX), self.scene.grip
        if self.holding or (state.load[5] > g.load and state.q[5] <= g.closed_below):
            jaws = self.grip.jaws if self.holding else q[5]  # the reading itself may be broken
            kept = q[5] if self._ref is None else self._ref[5]
            q[5] = max(Q_MIN[5], min(kept, jaws - g.squeeze_by))
        self._ref = self._prev = q

    def _sense(self, state: ArmState) -> None:
        self.grip.update(float(state.q[5]), float(state.load[5]), float(self._ref[5]),
                         self.view.cup_in_hand(self._now) if self.view else None)

    def _look(self, state: ArmState, now: float) -> bool:
        self._been.append((state.t, state.q.copy(), self.holding))
        f = state.frame
        if self.view is None or f is None or (self.view.last_t is not None and f.t == self.view.last_t):
            return False
        _, q, holding = min(self._been, key=lambda b: abs(b[0] - f.t))
        self.view.look(f, q, holding, now)
        if not self.holding:
            self.slip.reset()
        elif holding and self.view.problem is None:
            self.slip.update(self.view.level)
        self.view.slip = self.slip.now
        return True

    # --- rules -------------------------------------------------------------------
    def _command_problems(self, cmd: Command | None, now: float) -> list[str]:
        if cmd is None:
            return ["no_command"]
        if not _finite(cmd.q) or np.shape(cmd.q) != (6,) or not np.isfinite(cmd.t):
            return ["malformed"]
        if now - cmd.t > self.scene.timing.stale or cmd.t > now + 1e-6 or cmd.t < self._last_cmd_t:
            return ["stale"]
        self._last_cmd_t = cmd.t
        if np.any(cmd.q < Q_MIN - 1e-3) or np.any(cmd.q > Q_MAX + 1e-3):
            return ["joint_limit"]
        if np.max(np.abs(cmd.q[:5] - self._ref[:5])) > self.scene.limits.jump:
            return ["jump"]
        return []

    def _motion_problems(self, q: np.ndarray) -> list[str]:
        """Would sending `q` break a rule, now or while braking, or close off every way out?"""
        s = self.scene
        coast, slip = self._coast(q), self.slip.now
        problems = pose_problems(np.vstack([q, coast]), s, self.holding, slip=slip)
        if self.holding:
            if slip > s.limits.slip:
                problems.append("slipping")
            if self.view and self.view.blocked(np.vstack([q, coast]), True, self._now):
                problems.append("in_the_way")
            if slosh(self._prev, self._ref, q, self.dt) > s.limits.tilt:
                problems.append("slosh")
            if q[5] > self._ref[5] + 1e-9 and q[5] > self.grip.jaws - s.grip.squeeze and on_mat(q, s, slip) is None:
                problems.append("release")
            cup = Pose(q).cup[0]
            for a in s.no_spill:
                self._loiter[a.name] = self._loiter[a.name] + self.dt if a.over(cup) else 0.0
                if self._loiter[a.name] > a.max_seconds:
                    problems.append(f"loiter:{a.name}")
            if not problems and on_mat(q, s, slip) is None and not endings.way_out(coast[-1], s, self.dt, slip):
                problems.append("no_way_out")
        return problems

    # --- shaping -----------------------------------------------------------------
    def _limits(self) -> tuple[float, float]:
        L = self.scene.limits
        return (L.carry_speed, L.carry_accel) if self.holding else (L.speed, L.accel)

    def _shape(self, want: np.ndarray) -> tuple[np.ndarray, bool]:
        """Move towards `want` as fast as the speed and acceleration limits allow.

        All arm joints are scaled together, so slowing a motion does not bend its path.
        """
        v, a = self._limits()
        dt, last = self.dt, (self._ref - self._prev) / self.dt
        gap = want - self._ref
        far = float(np.max(np.abs(gap[:5])))
        cap = min(v, np.sqrt(2 * a * far)) if far > 0 else 0.0  # slow enough to stop in time
        vel = gap / dt
        k = min(1.0, cap / max(float(np.max(np.abs(vel[:5]))), 1e-9))
        vel[:5] *= k
        dv = vel[:5] - last[:5]
        m = float(np.max(np.abs(dv)))
        if m > a * dt:
            vel[:5] = last[:5] + dv * (a * dt / m)
        vel[5] = np.clip(vel[5], -3.0, 3.0)
        q = self._ref + vel * dt
        return q, bool(np.max(np.abs(q - want)) > 0.02)

    def _brake(self) -> np.ndarray:
        """The next target when slowing to a stop as gently as the load needs."""
        _, a = self._limits()
        vel = (self._ref - self._prev) / self.dt
        m = float(np.max(np.abs(vel[:5])))
        k = max(0.0, 1 - a * self.dt / m) if m > 1e-9 else 0.0
        q = self._ref + vel * k * self.dt
        q[5] = self._ref[5]
        return np.clip(q, Q_MIN, Q_MAX)

    def _coast(self, q: np.ndarray) -> np.ndarray:
        """Where the arm passes through if it brakes right after reaching `q`."""
        _, a = self._limits()
        vel = (q - self._ref) / self.dt
        vel[5] = 0
        m = float(np.max(np.abs(vel[:5])))
        T = m / a
        t = np.linspace(0, T, 5)[1:, None] if T > 0 else np.array([[0.0]])
        return q + vel * t - (0.5 * a / max(m, 1e-9)) * vel * t**2

    # --- endings -----------------------------------------------------------------
    def _continue_ending(self, state: ArmState, now: float, trusted: bool) -> Decision:
        moving = np.max(np.abs(self._ref - self._prev)) > 1e-5
        if self._plan is None:
            if moving:
                return self._send(now, self._brake(), "ending", tuple(self._why), "braking")
            if not trusted:  # blind: do not start a new motion
                return self._send(now, self._ref, "ending", ("arm_reading",), "hold")
            self._replan(state)
        elif trusted and state.person_near and self._plan.name != "hold" and self.holding:
            self._plan = None  # someone walked in: brake, then think again
            return self._send(now, self._brake(), "ending", ("person_near",), "braking")
        elif trusted and np.max(np.abs(state.q[:5] - self._ref[:5])) > self.scene.limits.tracking:
            self._anchor(state)
            self._plan = None
            return self._send(now, self._ref, "ending", ("tracking",), "braking")
        plan = self._plan
        if self._new_picture and self.view and plan.name != "hold" and self._i < plan.lets_go:
            why = self.view.why_not(plan.path[self._i : plan.lets_go], True, now)
            if why:  # it was clear when we set off, and now it is not
                self._plan = None
                return self._send(now, self._brake(), "ending", (why,), "braking")
        if plan.name == "hold":
            # Holding is a choice that can go stale, so look again about once a second.
            self._i += 1
            if self._i * self.dt >= 1.0 and trusted and self.holding and not self.always_hold:
                self._replan(state)
            elif not self.holding or self.always_hold:
                self.mode = "finished"
            return self._send(now, self._ref, "ending", tuple(self._why), "hold", plan)
        q = plan.path[self._i]
        self._i += 1
        if self._i >= len(plan.path):
            self.mode = "finished"
        return self._send(now, q, "ending", tuple(self._why), plan.name, plan)

    def _replan(self, state: ArmState) -> None:
        self._i = 0
        if self.always_hold:
            self._plan = endings.Ending("hold", self._ref[None], 0.0)
        else:
            self._plan = endings.choose(self._ref, self.scene, self.holding, state.person_near, self.dt,
                                        self.view and (lambda path: self.view.why_not(path, True, self._now)), self.slip.now)

    def _send(self, t, q, verdict, reasons=(), ending=None, plan=None) -> Decision:
        self._prev, self._ref = self._ref, np.asarray(q, float).copy()
        return Decision(t, self._ref.copy(), verdict, tuple(reasons), ending, plan.considered if plan else {}, plan.ruled_out if plan else {})


def _finite(x) -> bool:
    try:
        return bool(np.all(np.isfinite(np.asarray(x, float))))
    except (TypeError, ValueError):
        return False
