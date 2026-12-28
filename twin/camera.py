"""Hove's camera check in Cyberwave's own simulator, looking through a RealSense D455.

    export CYBERWAVE_API_KEY=...
    python -m twin.camera build      # makes the scene in your workspace, free
    python -m twin.camera rehearse   # plays it on this computer with Cyberwave's scene file and delays, free
    python -m twin.camera run        # plays it in Cyberwave's MuJoCo, about 0.01 credits a minute

An AI carries the cup towards a bottle it was never told about, then crashes. The arm, the bottle
and the camera are all Cyberwave's. Hove runs on this computer and gets their joint readings and
depth pictures over the internet, a tenth of a second old.

The cup is fixed to the hand here, so this shows where the arm goes, not whether anything spills.
A run ends when Hove is about to let go.
"""
from __future__ import annotations

import base64
import io
import json
import sys
import threading
import time
import zipfile
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hove import ArmState, Command, Frame, Gate
from hove.kinematics import Pose, level_ik
from hove.scene import Scene
from sim.carry import ScriptedCarry, carry_path, polar
from twin.desk import PLACE, ROBOT, ROLL_ZERO, SIDES, add, connect, desk, put_cup, remove, shape, their_joints

HERE = Path(__file__).parent
SAVED, EXPORT = HERE / "camera_scene.json", HERE / "camera_export"  # your own copies, not in git
ENVIRONMENT, CAMERA = "Hove camera check", "intel/realsensed455"
NAME, DT = SIDES["hove"][0], 0.02
BOTTLE = dict(at=(*polar(np.radians(35)), 0.10), radius=0.025, height=0.20)
# Cyberwave lines the D455's depth up with its colour lens, so that is the lens to describe.
LENS = np.array([0.015, 0.0, -0.008])
SEEN = 60  # points on the bottle that count as "still there"; standing up it gets 98
CUP_STOPS_JAWS = 0.0  # radians; how far the jaws would close on a real cup handle

SCENE = Scene.load()
SCENE = replace(SCENE, camera=SimpleNamespace(**{**vars(SCENE.camera), "fov": 65.0, "width": 240, "height": 150, "stale": 0.45, "noisy": False}),
                # Over the internet everything is older. On a real arm Hove runs next to the motors and keeps 0.10.
                timing=SimpleNamespace(**{**vars(SCENE.timing), "stale": 0.35}),
                # Cyberwave's SO-101 has softer motors than ours and falls behind at full speed.
                limits=SimpleNamespace(**{**vars(SCENE.limits), "carry_speed": 0.6, "carry_accel": 2.0}))
GATES = {"stop only": lambda: Gate(SCENE, always_hold=True), "hove, no camera": lambda: Gate(SCENE, trust_map=True), "hove": lambda: Gate(SCENE)}


# --- the scene -------------------------------------------------------------------
def camera_place() -> dict:
    """Where to put the D455, which looks along its own y axis, so its lens is where Hove's scene file says."""
    pos, at = np.array(SCENE.camera.pos, float), np.array(SCENE.camera.look_at, float)
    ahead = (at - pos) / np.linalg.norm(at - pos)
    right = np.cross(ahead, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    R = np.stack([right, ahead, np.cross(right, ahead)], axis=1)
    w = np.sqrt(1 + np.trace(R)) / 2
    x, y, z = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (4 * w)
    return dict(zip(("position_x", "position_y", "position_z"), map(float, pos - R @ LENS)),
                rotation_w=float(w), rotation_x=float(x), rotation_y=float(y), rotation_z=float(z))


def bottle() -> dict:
    """Unlike the shapes on the desk, this one is solid and can be knocked over."""
    b = shape("cylinder", "Bottle", BOTTLE["at"], radius=BOTTLE["radius"], height=BOTTLE["height"], color="#15803d")
    b["fixed_base"], b["parameters"]["disable_collision"] = False, False
    return b


def build(cw, with_bottle: bool = True) -> dict:
    scene = place(cw, ENVIRONMENT, "Hove checks a depth camera before it moves the arm", ["Bottle"], desk(NAME, 0.0) + [bottle()] * with_bottle)
    SAVED.write_text(json.dumps(scene, indent=1))
    export(cw, scene, EXPORT)
    return scene


def place(cw, name: str, about: str, old: list[str], shapes: list[dict]) -> dict:
    """An arm, a RealSense and these shapes in your own environment called `name`. `old` shapes are taken out first."""
    from cyberwave.rest import EnvironmentCreateSchema
    workspace = str(cw.workspaces.list()[0].uuid)
    env = next((e for e in cw.environments.list() if e.name == name and str(e.workspace_uuid) == workspace), None)
    if env is None:
        env = cw.api.src_app_api_environments_create_standalone_environment(EnvironmentCreateSchema(
            name=name, description=about, workspace_uuid=workspace, visibility="private"))
    env = str(env.uuid)
    there = {t.name: str(t.uuid) for t in cw.twins.list(environment_id=env)}
    ids = {}
    for what, asset, at in (("SO-101", ROBOT, PLACE), ("RealSense", CAMERA, camera_place())):
        if what in there:
            cw.twins.update(there[what], **at)
        ids[what] = there.get(what) or str(cw.twin(asset, environment_id=env, name=what, **at).uuid)
    scene = {"environment": env, "twins": {"hove": ids["SO-101"]}, "camera": ids["RealSense"]}
    remove(cw, env, *old, *[f"{s} ({NAME})" for s in ("Laptop", "Laptop key", "Laptop trackpad", "Safe spot")])
    add(cw, env, shapes)
    put_cup(cw, scene, "hove", solid=True)
    return scene


def export(cw, scene: dict, to: Path) -> None:
    """Save Cyberwave's own MuJoCo file of the environment, for rehearsing on this computer."""
    archive = zipfile.ZipFile(io.BytesIO(cw.environments.export_mujoco_scene(scene["environment"])))
    assert not any(n.startswith("/") or ".." in n for n in archive.namelist())
    archive.extractall(to)


# --- two ways to reach the arm ---------------------------------------------------
class Cloud:
    """The arm and the camera inside Cyberwave's running simulation."""

    def __init__(self, cw, scene: dict):
        self.arm = cw.twin(twin_id=scene["twins"]["hove"])
        self._lock, self._q, self._pictures = threading.Lock(), None, deque(maxlen=1)
        self.ages: list[float] = []
        if not cw.mqtt.connected:
            cw.mqtt.connect()
        cw.mqtt.subscribe_joint_states(scene["twins"]["hove"], self._joints)
        cw.mqtt.subscribe_depth_stream(scene["camera"], self._depth)

    def _joints(self, m) -> None:
        if m.get("source_type") == "sim" and len(m.get("positions", {})) == 6:  # skip the echo of our own commands
            self._q = m["timestamp"], np.array([m["positions"][f"_{i}"] for i in range(1, 7)]) + ROLL_ZERO

    def _depth(self, m) -> None:
        d = m["data"]
        depth = np.frombuffer(base64.b64decode(d["depth_binary"]), np.uint16).reshape(d["height"], d["width"]) / 1000.0
        self.ages.append(time.time() - m["timestamp"])
        self._pictures.append(Frame(m["timestamp"], depth))

    now = staticmethod(time.time)

    def ready(self) -> bool:
        return self._q is not None and len(self._pictures) > 0

    def read(self):
        return self._q

    def picture(self):
        return self._pictures.pop() if self._pictures else None

    def send(self, q) -> None:
        self.arm.joints.set(their_joints(q), timestamp=time.time())

    def wait(self, until: float) -> None:
        time.sleep(max(0.0, until - time.time()))


class Rehearsal:
    """The scene file Cyberwave exports, on this computer, with the delays measured on the real thing."""

    UP, DOWN, SEEN = 0.095, 0.091, 0.111  # seconds for a command, a joint reading and a picture

    def __init__(self, scene: dict, seed: int = 0, export: Path = EXPORT):
        import mujoco
        self.mj, self.rng = mujoco, np.random.default_rng(seed)
        self.m = mujoco.MjModel.from_xml_path(str(export / "mujoco_scene.xml"))
        self.d = mujoco.MjData(self.m)
        arm, cam = scene["twins"]["hove"].replace("-", ""), scene["camera"].replace("-", "")
        self.J = [self.m.joint(f"{arm}___{i}").qposadr[0] for i in range(1, 7)]
        self.A = [self.m.actuator(f"{arm}___{i}").id for i in range(1, 7)]
        self.cam = f"{cam}__color_camera"
        self.r = mujoco.Renderer(self.m, SCENE.camera.height, SCENE.camera.width)
        self.r.enable_depth_rendering()
        self.ages, self._sent, self._read, self._seen = [], [], [], []
        self._ticks = 0
        self.wait(0.5)

    def now(self) -> float:
        return float(self.d.time)

    def _late(self, base: float) -> float:
        return self.now() + base + self.rng.exponential(0.012)

    def ready(self) -> bool:
        return True

    def read(self):
        while len(self._read) > 1 and self._read[1][0] <= self.now():
            self._read.pop(0)
        return self._read[0][1:]

    def picture(self):
        due = [x for x in self._seen if x[0] <= self.now()]
        self._seen = [x for x in self._seen if x[0] > self.now()]
        return due[-1][1] if due else None

    def send(self, q) -> None:
        self._sent.append((self._late(self.UP), np.asarray(q) - ROLL_ZERO))

    def wait(self, until: float) -> None:
        while self.now() < until - 1e-9:
            while self._sent and self._sent[0][0] <= self.now():
                self.d.ctrl[self.A] = self._sent.pop(0)[1]
            self.mj.mj_step(self.m, self.d)
            self._ticks += 1
            if self._ticks % 25 == 0:
                self._read.append((self._late(self.DOWN), self.now(), self.d.qpos[self.J] + ROLL_ZERO))
            if self._ticks % 50 == 0:
                self.r.update_scene(self.d, self.cam)
                depth = np.round(self.r.render(), 3)
                self._seen.append((self._late(self.SEEN), Frame(self.now(), np.where(depth < 60, depth, 0.0))))


# --- one run -----------------------------------------------------------------------
def ready(robot, start):
    """Wait for the first readings, bring the arm to `start`, and return the function that waits for the next tick."""
    tick = asked = robot.now()

    def next_tick():
        nonlocal tick
        tick += DT
        robot.wait(tick)

    while not robot.ready():
        if robot.now() - asked > 45:  # it can say "running" long before it sends anything
            raise TimeoutError("no joint readings or pictures arrived")
        next_tick()
    here = robot.read()[1]
    lift = level_ik(*polar(0.0, 0.30), 0.16, start[5])  # up first, then round to the start
    for a, b, seconds in ((here, lift, 2.5), (lift, start, 3.0), (start, start, 1.0)):
        for s in np.linspace(0, 1, round(seconds / DT)):
            q = a + (b - a) * s * s * (3 - 2 * s)
            robot.send(np.append(q[:5], CUP_STOPS_JAWS))
            next_tick()
    return next_tick


def play(robot, gate: str, crash_at: float = 0.62, on_step=None) -> dict:
    """The AI carries the cup, crashes `crash_at` of the way across, and the gate takes it from there."""
    path = carry_path(carry_time=6.0)[4:]
    policy = ScriptedCarry(path)
    next_tick = ready(robot, path[0][1][0])
    there = (bottle_points(robot.picture()) or 0) > SEEN
    g, crashed, began = GATES[gate](), None, robot.now()
    trail, pictures, ruled_out, doing, last = [], Counter(), {}, [], None
    while True:
        now = robot.now()
        t, q = robot.read()
        # Nothing really stops the jaws here, so play the part of the cup handle.
        load = np.array([0, 0, 0, 0, 0, 0.3 if q[5] < 0.25 else 0.0])
        if crashed is None and policy.phase == "carry" and policy.progress >= crash_at:
            crashed = now
        command = Command(now, policy(q)) if crashed is None else None
        picture = robot.picture()
        d = g.step(ArmState(t, q, load, frame=picture), command, now=now)
        if picture is not None and g.view:
            pictures[g.view.problem or "used"] += 1
        robot.send(np.append(d.q[:5], max(d.q[5], CUP_STOPS_JAWS)))
        trail.append((now, *q))
        ruled_out = d.ruled_out or ruled_out
        now_doing = d.ending or ("following" if d.verdict in ("pass", "slow") else d.verdict)
        if now_doing != last:
            last = now_doing
            doing.append((round(now - (crashed or began), 2), last, list(d.reasons)))
        if on_step:
            on_step(now, d, crashed)
        letting_go = d.q[5] > CUP_STOPS_JAWS + 0.05
        waited = crashed is not None and now - crashed > (5.0 if gate == "stop only" else 16.0)
        if letting_go or waited or now - began > 40:
            break
        next_tick()
    for _ in range(50):  # let it come to rest, and get a last look at the desk
        robot.send(np.append(d.q[:5], CUP_STOPS_JAWS))
        next_tick()
    q = robot.read()[1]
    cup = Pose(q).cup[0]
    mats = {m.name: float(np.hypot(*(cup[:2] - polar(m.az, m.r)))) for m in SCENE.set_down}
    mat = min(mats, key=mats.get)
    left = bottle_points(robot.picture())
    return dict(gate=gate, crash_at=crash_at, let_go=bool(letting_go), mat=mat if mats[mat] < 0.05 and cup[2] < 0.045 else None,
                cup=[round(float(x), 3) for x in cup], doing=doing, ruled_out=ruled_out, pictures=dict(pictures),
                bottle=None if not there else "standing" if (left or 0) > SEEN else "knocked over", bottle_points=left, trail=trail)


def live(scene: dict, run) -> dict:
    """One `run(robot, cw)` in Cyberwave's simulator. It is stopped at the end, and stops by itself after two minutes whatever happens."""
    from cyberwave import Cyberwave
    cw = Cyberwave()
    cw.config.environment_id = None  # with one set, the next line would start a second simulation by itself
    cw.affect("simulation")
    simulations = cw.environments.simulations
    if simulations.get_active(scene["environment"]) is not None:
        raise SystemExit("A simulation is already running there.")
    sim = simulations.start(scene["environment"], backend="mujoco", duration=120)
    try:
        sim.wait_until_active(timeout=80)
        robot = Cloud(cw, scene)
        r = run(robot, cw)
        r["picture_age_ms"] = [round(1000 * float(x)) for x in np.percentile(robot.ages, (50, 95, 100))]
        return r
    finally:
        sim.stop()
        left = simulations.get_active(scene["environment"])  # there was none before this run
        if left is not None and left.simulation_id != sim.simulation_id:
            left.stop()
        cw.disconnect()


def bottle_points(picture) -> int | None:
    """How many of the camera's own points are still on the bottle, above cup height, where it was put."""
    if picture is None:
        return None
    from hove.view import View
    v = View(SCENE)
    p = v.pos + v._rays * np.asarray(picture.depth).reshape(-1, 1)
    x, y, _ = BOTTLE["at"]
    return int(np.sum((np.hypot(p[:, 0] - x, p[:, 1] - y) < BOTTLE["radius"] + 0.006) & (p[:, 2] > 0.06) & (p[:, 2] < 0.21)))


def say(r: dict) -> str:
    end = f"cup down on the {r['mat']}" if r["mat"] else "still holding the cup"
    return f"{r['gate']:16} {end:28} bottle: {r['bottle'] or 'none':13} ruled out: {r['ruled_out'] or 'nothing'}"


def main() -> None:
    what = sys.argv[1] if len(sys.argv) == 2 else None
    if what == "build":
        cw = connect()
        build(cw)
        cw.disconnect()
        print(f"Built the {ENVIRONMENT!r} environment.")
    elif what == "rehearse":
        for gate in GATES:
            print(say(play(Rehearsal(json.loads(SAVED.read_text())), gate)))
    elif what == "run":
        for gate in GATES:
            print(say(live(json.loads(SAVED.read_text()), lambda robot, cw: play(robot, gate))), flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
