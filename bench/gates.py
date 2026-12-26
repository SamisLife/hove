"""The four gates being compared. Each takes (ArmState, Command | None) and returns joint targets."""
from __future__ import annotations

import numpy as np

from hove import Decision, Gate
from hove.kinematics import Q_MAX, Q_MIN


class NoGate:
    """Sends whatever arrives, cut to the servo's range. An unreadable command changes nothing."""

    def __init__(self):
        self.last = None

    def step(self, state, cmd):
        if self.last is None:
            self.last = state.q
        if cmd is not None and np.all(np.isfinite(cmd.q)):
            self.last = np.clip(cmd.q, Q_MIN, Q_MAX)
        return Decision(state.t, self.last.copy(), "pass")


class LimitsOnly:
    """Joint range and a cap on movement per tick, like the clamps in common arm drivers."""

    step_max = 1.6 * 0.02

    def __init__(self):
        self.last = None

    def step(self, state, cmd):
        if self.last is None:
            self.last = state.q
        if cmd is not None and np.all(np.isfinite(cmd.q)):
            want = np.clip(cmd.q, Q_MIN, Q_MAX)
            self.last = self.last + np.clip(want - self.last, -self.step_max, self.step_max)
        return Decision(state.t, self.last.copy(), "pass")


GATES = {
    "no gate": NoGate,
    "limits only": LimitsOnly,
    "stop only": lambda: Gate(always_hold=True),
    "hove": Gate,
    "hove, no camera": lambda: Gate(trust_map=True),  # believes the scene file, as Hove did at first
}
