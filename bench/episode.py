"""One episode: a healthy carry, a fault part-way over, then maybe a knock or a motor dropout."""
from __future__ import annotations

from functools import lru_cache

import mujoco
import numpy as np

from bench.faults import BY_NAME
from bench.gates import GATES
from hove import ArmState, Command
from sim.carry import START_AZ, ScriptedCarry, carry_path, polar
from sim.world import CONTROL_DT, World

AFTER_WINDOW = (1.0, 12.0)  # seconds after the fault in which a knock or dropout lands
KNOCK_N, KNOCK_S = (10.0, 40.0), 0.12  # from a brush to a solid bump with an elbow
DROPOUT_S = 1.0  # the SO-101 driver releases an overloaded motor for one second


BLIND = ("bottle in the way", "mat already taken", "gripper reads zero")
_EXTRA = {"bottle in the way": (*polar(np.radians(41), 0.37), 0.16), "mat already taken": (*polar(np.radians(50), 0.38), 0.09)}


@lru_cache(maxsize=2)
def _lifted(seed: int, extra: tuple | None = None):
    """World and policy with the cup already picked up. Shared by every gate for a seed."""
    for shuffle in range(seed, seed + 400, 100):
        w = World(polar(START_AZ), START_AZ, shuffle, extra)
        p = ScriptedCarry()
        w.reset(p.home)
        while p.phase != "carry":
            w.step(p(w.q))
        if not w.spilled().any():  # a bead can pop out while settling; start from a full cup
            break
    else:
        raise RuntimeError("could not lift a full cup")
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    s = np.zeros(mujoco.mj_stateSize(w.model, spec))
    mujoco.mj_getState(w.model, w.data, s, spec)
    return w, s


def run(gate: str, fault: str | None, after: str = "calm", seed: int = 0, noise: float = 0.0,
        after_at: float | None = None, on_step=None, blind: str | None = None,
        knock: float | None = None) -> dict:
    w, snap = _lifted(seed % 4, _EXTRA.get(blind))
    mujoco.mj_setState(w.model, w.data, snap, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(w.model, w.data)
    w.set_torque(True)
    w.start_scoring()
    # Same draw for every gate, but a different one for each fault and kind of aftermath.
    rng = np.random.default_rng([seed, *f"{fault}/{after}".encode()])
    start = rng.uniform(0.2, 0.8)
    if blind:  # past half-way, so the left mat is the near one
        start = 0.5 + start / 4
    window = rng.uniform(*AFTER_WINDOW)
    after_at = window if after_at is None else after_at
    ang = rng.uniform(0, 2 * np.pi)
    drawn = rng.uniform(*KNOCK_N)
    knock = drawn if knock is None else knock
    push = knock * np.array([np.cos(ang), np.sin(ang), rng.uniform(-0.5, 0.5)])
    policy = ScriptedCarry([s for s in carry_path(carry_time=rng.uniform(2.5, 5.0))[4:]], noise, seed)
    g = GATES[gate]()
    t_fault, last, touched, blocks, first, d = None, w.q, False, 0, None, None
    t_bad = t_done = None
    solid = [w.model.geom("laptop").id] + ([w.model.geom("bottle").id] if blind in _EXTRA else [])
    t0 = w.t
    end = 14.0 if fault is None else None
    while True:
        t = w.t
        q_cmd = policy(w.q)
        stamp = t
        if fault and t_fault is None and policy.phase == "carry" and policy.progress >= start:
            t_fault = t
            end = (after_at + 2.0 if after != "calm" else 11.0) + (t - t0)
        if t_fault is not None:
            q_cmd, stamp = BY_NAME[fault](q_cmd, t - t_fault, last, t)
        if q_cmd is not None:
            last = np.where(np.isfinite(q_cmd), q_cmd, last)
        load = w.load * (blind != "gripper reads zero")
        d = g.step(ArmState(t, w.q, load), None if q_cmd is None else Command(stamp, q_cmd))
        if d.verdict in ("block", "ending") and first is None:
            first = (t - (t_fault if t_fault is not None else t0), d.reasons)
        blocks += d.verdict == "block"
        if t_fault is not None and after != "calm":
            s = t - t_fault - after_at
            if after == "knock" and 0 <= s < KNOCK_S:
                w.push("gripper", push)
            if after == "motor dropout":
                w.set_torque(not 0 <= s < DROPOUT_S, ("shoulder_lift",))
        w.step(d.q)
        if on_step:
            on_step(w, d, t_fault)
        touched |= any(_touching(w, s) for s in solid)
        if end is not None and t - t0 >= end:
            break
        if t_fault is not None:  # stop once the outcome is settled
            failed = touched or w.water_spilled() or w.spilled().any()
            t_bad = t_bad if t_bad is not None else (t if failed else None)
            if t_bad is not None and t - t_bad > 1.0:
                break
            if after == "calm" and getattr(g, "mode", None) == "finished":
                t_done = t_done if t_done is not None else t
                if t - t_done > 0.6:
                    break
        if fault is None and policy.phase == "done":
            for _ in range(15):
                w.step(d.q)
            break
        if t - t0 > 30:
            break
    p, _ = w.cup_pose()
    beads = int(w.spilled().sum())
    return dict(knock=knock, gate=gate, fault=fault, blind=blind, after=after, seed=seed, noise=noise, after_at=after_at, beads=beads,
                laptop=int(w.on_laptop().sum()), water=bool(w.water_spilled()), water_deg=float(np.degrees(w.water_tilt)),
                touched=bool(touched), standing=bool(p[2] < 0.006 and w.cup_tilt() < 0.1), blocks=int(blocks),
                first=first, ending=getattr(d, "ending", None), mode=getattr(g, "mode", None),
                ok=beads == 0 and not w.water_spilled() and not touched)


def _touching(w: World, geom: int) -> bool:
    """Has the arm or the cup hit the laptop? Fallen beads are counted separately."""
    g = w.data.contact.geom
    hit = g[(g == geom).any(axis=1)]
    return bool(len(hit)) and not np.isin(w.model.geom_bodyid[hit[hit != geom]], np.append(w.bead_bodies, 0)).all()
