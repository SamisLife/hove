"""Translates between the gate and Cyberwave's SO-101 messages. Pure functions, no network.

Shapes follow `cw-driver.yml` and `utils/cw_remoteoperate_helpers.py` in
cyberwave-os/cyberwave-edge-so101 (read December 2026): joints in radians, named either
`shoulder_pan` or by motor id `_1`, and only `source_type: tele` moves the arm.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .gate import Command, Decision
from .kinematics import JOINTS

_INDEX = {name: i for i, name in enumerate(JOINTS)} | {f"_{i + 1}": i for i in range(len(JOINTS))}


def command_from_update(payload: dict[str, Any], reference: np.ndarray, received: float) -> Command | None:
    """Read a `cyberwave/joint/{twin}/update` message as an untrusted command.

    `reference` fills in joints the message leaves out. Returns None for messages that are
    not commands. Anything unreadable, or a mode this gate does not check, becomes NaN so
    that the gate refuses it; nothing is quietly skipped the way the driver skips it.
    """
    if payload.get("source_type") != "tele":
        return None
    refuse = Command(received, np.full(6, np.nan))
    if payload.get("update_mode", "absolute") != "absolute":
        return refuse
    if "joint_name" in payload:
        state = payload.get("joint_state")
        joints = {payload["joint_name"]: state.get("position") if isinstance(state, dict) else None}
    elif isinstance(payload.get("positions"), dict):
        joints = payload["positions"]
    else:
        joints = {k: v for k, v in payload.items() if k in _INDEX}
    q = np.array(reference, float)
    if not joints:
        return refuse
    for name, value in joints.items():
        if name not in _INDEX or isinstance(value, bool) or not isinstance(value, (int, float)):
            return refuse
        q[_INDEX[name]] = value
    # The sender's clock is not ours, so it cannot be used to prove a message is fresh;
    # age is judged from when it arrived.
    return Command(received, q)


def update_from_decision(d: Decision) -> dict[str, Any]:
    """The joint message to send on after the gate has decided."""
    return {"source_type": "tele", "source_subtype": "hove", "timestamp": d.t,
            "positions": {n: float(v) for n, v in zip(JOINTS, d.q)}}


class AlertFeed:
    """Turns decisions into a few readable alerts instead of fifty a second.

    Yields keyword arguments for `twin.alerts.create(...)`: one when a new kind of refusal
    starts, one when the gate takes over, and one when it has finished.
    """

    def __init__(self, quiet: float = 2.0):
        self.quiet, self._seen, self._mode = quiet, {}, "follow"

    def __call__(self, d: Decision) -> list[dict[str, Any]]:
        out = []
        meta = {"reasons": list(d.reasons), "gate_time": d.t}
        if d.verdict == "block":
            new = [r for r in d.reasons if d.t - self._seen.get(r, -math.inf) > self.quiet]
            self._seen.update({r: d.t for r in d.reasons})
            if new:
                out.append(dict(name="Command refused: " + ", ".join(new), alert_type="gate_block", severity="warning", metadata=meta))
        if d.ending and d.ending != "braking" and self._mode != d.ending:
            self._mode = d.ending
            out.append(dict(name=f"Gate took over: {d.ending.replace(':', ' on ').replace('_', ' ')}", alert_type="gate_ending",
                            severity="error", metadata={**meta, "harm_by_option": d.considered, "ruled_out": d.ruled_out}))
        if d.verdict == "finished" and self._mode != "finished":
            # Holding still is what is left when nothing better can be reached, so do not call it safe.
            held, self._mode = self._mode == "hold", "finished"
            name = "Arm is holding still" if held else "Arm finished safely"
            out.append(dict(name=f"{name}, waiting for a person to reset it", alert_type="gate_finished", severity="info", metadata=meta))
        return out
