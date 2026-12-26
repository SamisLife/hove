"""Plays one failure live on the two twins: the policy crashes mid-carry, then someone bumps the arm.

    python -m twin.desk     # once
    python -m twin.story

MuJoCo on this computer plays the robot, a gate runs beside it at 50 Hz, and each twin mirrors
the arm's measured joints at 25 Hz. Alerts show what the gate decided and why. Cyberwave shows the
run, it does not simulate it.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import threading
import time

import numpy as np

from twin.desk import SAVED, SIDES, add, connect, put_cup, remove, shape, their_joints

STORY = dict(fault="crashed policy", after="knock", seed=227, after_at=5.0, knock=35.0)
ALERTS = ("gate_block", "gate_ending", "gate_finished", "bump", "spill")


def reset() -> None:
    """Full cups back in both grippers, no beads, no alerts from last time."""
    cw, scene = connect(), json.loads(SAVED.read_text())
    remove(cw, scene["environment"], *[f"Spilled ({name})" for name, _ in SIDES.values()])
    for gate, uuid in scene["twins"].items():
        for alert in cw.twin(twin_id=uuid).alerts.list(status="active"):
            if alert.alert_type in ALERTS:
                alert.resolve()
        put_cup(cw, scene, gate)
    cw.disconnect()


def play(gate: str, ready, results) -> None:
    """One arm, start to finish, in real time."""
    import mujoco
    from bench.episode import _lifted, run
    from hove.cyberwave import AlertFeed
    from sim.world import BEAD_R

    cw, scene = connect(), json.loads(SAVED.read_text())
    twin, (name, dy) = cw.twin(twin_id=scene["twins"][gate]), SIDES[gate]
    world, _ = _lifted(STORY["seed"] % 4, None)  # the same world run() will use
    hand = world.model.body("gripper").id
    feed, background = AlertFeed(), []
    start = ticks = 0
    late, bumped, spilled, let_go = 0.0, False, False, False

    def send(f, *args, **kwargs):  # slow web requests must not hold up the 50 Hz loop
        background.append(threading.Thread(target=f, args=args, kwargs=kwargs))
        background[-1].start()

    def alert(**kwargs):
        send(twin.alerts.create, source_type="simulation", **kwargs)

    def cup_in_hand():
        return world.data.xmat[hand].reshape(3, 3).T @ (world.cup_pose()[0] - world.data.xpos[hand])

    began, held, grip = world.t, cup_in_hand(), world.q[5]

    def step(w, decision, failed_at):
        nonlocal start, ticks, late, bumped, spilled, let_go, began, held, grip
        if not ticks:
            start, began, held, grip = time.time(), w.t, cup_in_hand(), w.q[5]
        behind = time.time() - start - (w.t - began)
        time.sleep(max(0.0, -behind))
        late, ticks = max(late, behind), ticks + 1
        if ticks % 2 == 0:
            twin.joints.set(their_joints(w.q), timestamp=time.time())
        for a in feed(decision):
            alert(**a)
        at, m = w.cup_pose()
        if not let_go and ticks % 5 == 0 and (np.linalg.norm(cup_in_hand() - held) > 0.008 or (at[2] < 0.006 and w.q[5] > grip + 0.15)):
            let_go, quat = True, np.zeros(4)
            mujoco.mju_mat2Quat(quat, m.ravel())
            send(put_cup, cw, scene, gate, at + [0, dy, 0], quat)
        if not bumped and failed_at is not None and w.t - failed_at >= STORY["after_at"]:
            bumped = True
            alert(name="Someone bumped the arm", alert_type="bump", severity="warning", metadata={"newtons": STORY["knock"]})
        if not spilled and w.on_laptop().any():
            spilled = True
            alert(name="Spilled onto the laptop", alert_type="spill", severity="critical", metadata={"time": w.t})

    for _ in range(10):
        twin.joints.set(their_joints(world.q), timestamp=time.time())
        time.sleep(0.05)
    ready.wait(60)
    result = run(gate, on_step=step, **STORY)
    beads = world.data.xpos[world.bead_bodies][world.spilled()] + np.array([0, dy, 0])
    add(cw, scene["environment"], [shape("sphere", f"Spilled ({name})", b, radius=BEAD_R, color="#38bdf8") for b in beads if b[2] > 0])
    for t in background:
        t.join(20)
    results.put(dict(name=name, beads=result["beads"], laptop=result["laptop"], standing=result["standing"], late_ms=round(late * 1000)))
    cw.disconnect()


if __name__ == "__main__":
    if not SAVED.exists():
        raise SystemExit("Build the scene first: python -m twin.desk")
    context = mp.get_context("spawn")
    ready, results = context.Barrier(2), context.Queue()
    reset()
    arms = [context.Process(target=play, args=(gate, ready, results)) for gate in SIDES]
    for p in arms:
        p.start()
    for r in sorted((results.get(timeout=200) for _ in arms), key=lambda r: r["name"]):
        print(f"{r['name']}: {r['beads']} beads spilled, {r['laptop']} on the laptop, cup {'standing' if r['standing'] else 'not standing'} "
              f"(never more than {r['late_ms']} ms behind real time)")
    for p in arms:
        p.join(20)
