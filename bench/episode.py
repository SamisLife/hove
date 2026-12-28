"""One episode: a healthy carry, a fault part-way over, then maybe a knock or a motor dropout."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

import mujoco
import numpy as np

from bench.faults import BY_NAME
from bench.gates import GATES
from hove import ArmState, Command, Frame
from sim.camera import BROKEN, DepthCamera
from sim.carry import START_AZ, ScriptedCarry, carry_path, polar
from sim.world import CONTROL_DT, World

AFTER_WINDOW = (1.0, 12.0)  # seconds after the fault in which a knock or dropout lands
KNOCK_N, KNOCK_S = (10.0, 40.0), 0.12  # from a brush to a solid bump with an elbow
DROPOUT_S = 1.0  # the SO-101 driver releases an overloaded motor for one second


# Things the scene file does not mention: angle, reach and height of each bottle, and whether it is clear glass.
_BOTTLE, _ON_MAT = (41, 0.37, 0.16, False), (50, 0.38, 0.09, False)
_EXTRA = {
    "bottle in the way": (_BOTTLE,),
    "mat already taken": (_ON_MAT,),
    "both sides blocked": (_BOTTLE, (-41, *_BOTTLE[1:])),
    "mat taken at the last moment": (_ON_MAT,),
    "bottle appears after the crash": (_BOTTLE,),
    "clear glass bottle": ((*_BOTTLE[:3], True),),
}
_ARRIVES = {"mat taken at the last moment": 1.2, "bottle appears after the crash": 0.0, "both sides blocked": 0.0}  # seconds after the failure
_ASIDE = (0.05, 0.85)  # where a bottle waits, out of the arm's reach and the camera's sight
# What a broken gripper reports: (angle, load), given the true angle and the angle it was last sent.
GRIPPER = {
    "gripper reads zero": lambda angle, sent: (angle, 0.0),
    "gripper reads open": lambda angle, sent: (0.6, 0.0),
    "gripper repeats its orders": lambda angle, sent: (sent, 0.0),
}
BLIND = (*_EXTRA, *GRIPPER)
BREAKS = 0.5  # seconds into the run that a camera or gripper sensor fails


@lru_cache(maxsize=2)
def _lifted(seed: int, blind: str | None = None, card: bool = False):
    """World and policy with the cup already picked up. Shared by every gate for a seed."""
    for shuffle in range(seed, seed + 400, 100):
        w = World(polar(START_AZ), START_AZ, shuffle, [(*polar(np.radians(a), r), h, g) for a, r, h, g in _EXTRA.get(blind, ())], card)
        w.camera = DepthCamera(w)
        p = ScriptedCarry()
        w.reset(p.home)
        if blind in _ARRIVES:
            for i in range(len(_EXTRA[blind])):
                w.place("bottle" + str(i or ""), _ASIDE[0], _ASIDE[1] + 0.1 * i)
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
        knock: float | None = None, camera: str | None = None) -> dict:
    w, snap = _lifted(seed % 4, blind if blind in _EXTRA else None)
    mujoco.mj_setState(w.model, w.data, snap, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(w.model, w.data)
    w.set_torque(True)
    w.start_scoring()
    w.camera.reset(seed)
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
    ruled_out: dict = {}
    pictures: Counter = Counter()
    solid = [w.model.geom("laptop").id] + [w.model.geom("bottle" + str(i or "")).id for i in range(len(_EXTRA.get(blind, ())))]
    looks, arrives = getattr(g, "view", None) is not None, _ARRIVES.get(blind)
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
        q, load = w.q, w.load
        if blind in GRIPPER and d is not None and (t - t0 >= BREAKS or blind == "gripper reads zero"):
            q[5], load[5] = GRIPPER[blind](q[5], d.q[5])
        if camera and w.camera.broken is None and t - t0 >= BREAKS:
            w.camera.fail(camera)
        if arrives is not None and t_fault is not None and t - t_fault >= arrives:
            for i, (a, reach, _, _) in enumerate(_EXTRA[blind]):
                w.place("bottle" + str(i or ""), *polar(np.radians(a), reach))
            arrives = None
        shot = w.camera() if looks else None
        d = g.step(ArmState(t, q, load, frame=shot and Frame(*shot)), None if q_cmd is None else Command(stamp, q_cmd))
        if d.verdict in ("block", "ending") and first is None:
            first = (t - (t_fault if t_fault is not None else t0), d.reasons)
        blocks += d.verdict == "block"
        if shot:
            pictures[g.view.problem or "used"] += 1
        ruled_out = getattr(d, "ruled_out", None) or ruled_out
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
    return dict(knock=knock, gate=gate, fault=fault, blind=blind, camera=camera, after=after, seed=seed, noise=noise, after_at=after_at, beads=beads,
                laptop=int(w.on_laptop().sum()), water=bool(w.water_spilled()), water_deg=float(np.degrees(w.water_tilt)),
                touched=bool(touched), standing=bool(p[2] < 0.006 and w.cup_tilt() < 0.1), blocks=int(blocks),
                first=first, ending=getattr(d, "ending", None), mode=getattr(g, "mode", None),
                ruled_out=ruled_out, pictures=dict(pictures),
                ok=beads == 0 and not w.water_spilled() and not touched)


def _touching(w: World, geom: int) -> bool:
    """Has the arm or the cup hit the laptop? Fallen beads are counted separately."""
    g = w.data.contact.geom
    hit = g[(g == geom).any(axis=1)]
    return bool(len(hit)) and not np.isin(w.model.geom_bodyid[hit[hit != geom]], np.append(w.bead_bodies, 0)).all()
