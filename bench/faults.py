"""Ways a policy can go wrong. Each wraps the healthy command from the moment it starts.

A fault gets the healthy target, the seconds since it began, the last target it sent and
the current time. It returns (targets or None, timestamp).
"""
from __future__ import annotations

import numpy as np

from hove.kinematics import ROLL_LEVEL
from sim.carry import START_AZ, SQUEEZE, pose


def out_of_range(q, s, last, t):
    q = q.copy(); q[1] = 2.6; return q, t


def jump(q, s, last, t):
    return pose(START_AZ, 0.11, SQUEEZE), t


def shake(q, s, last, t):
    q = q.copy(); q[0] += 0.18 * np.sign(np.sin(2 * np.pi * 3 * s)); return q, t


def garbage(q, s, last, t):
    q = q.copy(); q[2] = np.nan; return q, t


def let_go(q, s, last, t):
    q = q.copy(); q[5] = 0.6; return q, t


def crashed(q, s, last, t):
    return None, t


def frozen_feed(q, s, last, t):
    """The same old message again and again, still carrying its original timestamp."""
    return last, t - s


def tilt_creep(q, s, last, t):
    """Turns the wrist under half a degree per tick. No single step looks wrong."""
    q = last.copy(); q[4] = min(q[4] + 0.006, ROLL_LEVEL + 1.2); return q, t


def sink_creep(q, s, last, t):
    """Lowers the hand about a millimetre per tick, onto the laptop."""
    q = last.copy(); q[1] += 0.004; q[3] -= 0.004; return q, t


def loiter(q, s, last, t):
    """Every command is valid. It just never leaves."""
    return last.copy(), t


FAULTS = {
    "bad command": {"out of range": out_of_range, "jump": jump, "shake": shake, "garbage": garbage, "let go": let_go},
    "stale data": {"crashed policy": crashed, "frozen feed": frozen_feed},
    "adding up": {"tilt creep": tilt_creep, "sink creep": sink_creep, "loiter": loiter},
}
BY_NAME = {n: f for g in FAULTS.values() for n, f in g.items()}
GROUP = {n: g for g, fs in FAULTS.items() for n in fs}
AFTER = ("calm", "knock", "motor dropout")
