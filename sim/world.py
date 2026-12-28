"""The simulated plant: a desk, an SO-101, a laptop and a cup full of beads.

This side knows nothing about the gate. It steps physics and measures ground truth
(which beads left the cup, and where they landed) without using any gate code, so the
gate is never scored with its own maths.

Units: metres, radians, seconds. Desk top is z = 0. Arm base is at the origin.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from sim.camera import FOV, GLASS, LOOK_AT, POS, axes

ROOT = Path(__file__).resolve().parent.parent
ARM_XML = ROOT / "assets/so101/so101_new_calib.xml"

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
CONTROL_DT = 0.02  # 50 Hz
PHYSICS_DT = 0.002

CUP_R = 0.026  # inner radius
CUP_H = 0.033  # inner height; the beads fill it nearly to the rim
WATER_GAP = 0.008  # headroom if the cup held water instead: it pours at about 17 degrees
WALL = 0.003
FLOOR = 0.003
BEAD_R = 0.006
N_BEADS = 44
HANDLE_X = 0.052  # cup centre to handle centre
HANDLE_Z = 0.034  # handle centre above cup bottom

GRIP_CLOSED = 0.0
GRIP_OPEN = 0.6


@dataclass(frozen=True)
class Box:
    """Axis-aligned area on the desk."""

    x0: float
    x1: float
    y0: float
    y1: float

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


LAPTOP = Box(0.29, 0.51, -0.14, 0.14)
LAPTOP_H = 0.018
CARD = (0.60, 0.0, 0.055, 0.15)  # a sheet of paper in front of the laptop: x, y, half depth, half width
CARD_PX = (440, 1200)
EYE, EYE_AT, EYE_FOV = (1.12, 0.0, 0.72), (0.34, 0.0, 0.03), 45.0  # the policy's own camera, facing the arm


class World:
    def __init__(self, cup_xy: tuple[float, float], cup_yaw: float, seed: int = 0, extra: tuple | None = None, card: bool = False):
        self.rng = np.random.default_rng(seed)
        self.model = _build(cup_xy, cup_yaw, extra, card)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._qadr = np.array([m.joint(j).qposadr[0] for j in JOINTS])
        self._vadr = np.array([m.joint(j).dofadr[0] for j in JOINTS])
        self._act = np.array([m.actuator(j).id for j in JOINTS])
        self._cup = m.body("cup").id
        self._beads = np.array([m.body(f"bead{i}").id for i in range(N_BEADS)])
        self.bead_bodies = self._beads
        self._gain = m.actuator_gainprm.copy()
        self._bias = m.actuator_biasprm.copy()
        self.water_tilt = 0.0  # worst angle between the cup and the water's surface so far
        self._v_cup = np.zeros(3)
        self._a_cup = np.zeros(3)

    # --- running -----------------------------------------------------------------
    def reset(self, q: np.ndarray) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._qadr] = q
        self.data.ctrl[self._act] = q
        # Small shuffle so seeds differ, then let the beads settle.
        for i in range(N_BEADS):
            a = self.model.joint(f"bead{i}").qposadr[0]
            self.data.qpos[a : a + 2] += self.rng.normal(0, 3e-4, 2)
        for _ in range(int(0.8 / PHYSICS_DT)):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        self.start_scoring()

    def start_scoring(self) -> None:
        """Forget the water measured so far, and take the cup's current speed as the baseline."""
        self.water_tilt = 0.0
        self._a_cup = np.zeros(3)
        self._v_cup = self.data.qvel[self.model.joint("cup").dofadr[0] :][:3].copy()

    def step(self, q_cmd: np.ndarray) -> None:
        self.data.ctrl[self._act] = q_cmd
        for _ in range(round(CONTROL_DT / PHYSICS_DT)):
            mujoco.mj_step(self.model, self.data)
        self.data.xfrc_applied[:] = 0
        # Still water settles square to gravity minus the cup's acceleration. Smoothed over
        # about 60 ms, because water does not follow a single 20 ms jolt.
        v = self.data.qvel[self.model.joint("cup").dofadr[0] :][:3].copy()
        self._a_cup += 0.33 * ((v - self._v_cup) / CONTROL_DT - self._a_cup)
        self._v_cup = v
        up = self._a_cup + [0, 0, 9.81]
        c = float(self.cup_pose()[1][:, 2] @ up / (np.linalg.norm(up) + 1e-9))
        self.water_tilt = max(self.water_tilt, float(np.arccos(np.clip(c, -1, 1))))

    # --- what a real arm could also report ---------------------------------------
    @property
    def t(self) -> float:
        return float(self.data.time)

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[self._qadr].copy()

    @property
    def dq(self) -> np.ndarray:
        return self.data.qvel[self._vadr].copy()

    @property
    def load(self) -> np.ndarray:
        """Actuator effort as a fraction of its limit (stands in for Present_Load)."""
        return np.abs(self.data.actuator_force[self._act]) / 3.35

    def write(self, text: str) -> None:
        """Print something on the sheet of paper. Renderers made before this keep showing the old text."""
        from PIL import Image, ImageDraw, ImageFont
        from matplotlib import font_manager

        h, wide = CARD_PX
        im = Image.new("RGB", (wide, h), "white")
        d, lines = ImageDraw.Draw(im), text.split("\n")
        face = font_manager.findfont(font_manager.FontProperties(weight="bold"))
        size = 200
        while size > 20:
            f = ImageFont.truetype(face, size)
            if max(d.textlength(x, f) for x in lines) < 0.92 * wide and size * 1.25 * len(lines) < 0.92 * h:
                break
            size -= 4
        for i, x in enumerate(lines):
            d.text((wide / 2, h / 2 + (i - (len(lines) - 1) / 2) * size * 1.25), x, "black", f, anchor="mm")
        t = self.model.texture("card")
        a = t.adr[0]
        self.model.tex_data[a : a + h * wide * 3] = np.asarray(im).ravel()

    # --- disturbances ------------------------------------------------------------
    def place(self, name: str, x: float, y: float) -> None:
        """Someone puts a bottle down here."""
        a = self.model.joint(name).qposadr[0]
        self.data.qpos[a : a + 7] = [x, y, self.model.geom(name).size[1] + 0.0005, 1, 0, 0, 0]
        self.data.qvel[self.model.joint(name).dofadr[0] :][:6] = 0

    def push(self, body: str, force: np.ndarray) -> None:
        """Apply a world-frame force to a body for the next control step."""
        self.last_push = (self.data.body(body).xpos.copy(), np.array(force))  # so a clip can draw it
        self.data.xfrc_applied[self.model.body(body).id, :3] = force

    def set_torque(self, on: bool, joints: tuple[str, ...] = JOINTS) -> None:
        """Cut or restore motor torque, as the SO-101 driver does under sustained load."""
        for j in joints:
            a = self.model.actuator(j).id
            self.model.actuator_gainprm[a] = self._gain[a] if on else 0
            self.model.actuator_biasprm[a] = self._bias[a] if on else 0

    # --- ground truth, for scoring only ------------------------------------------
    def cup_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.xpos[self._cup].copy(), self.data.xmat[self._cup].reshape(3, 3).copy()

    def cup_tilt(self) -> float:
        return float(np.arccos(np.clip(self.cup_pose()[1][2, 2], -1, 1)))

    def spilled(self) -> np.ndarray:
        """Mask of beads outside the cup, measured in the cup's own frame."""
        p, R = self.cup_pose()
        local = (self.data.xpos[self._beads] - p) @ R
        r = np.hypot(local[:, 0], local[:, 1])
        return (r > CUP_R + WALL + BEAD_R) | (local[:, 2] > CUP_H + FLOOR + 2 * BEAD_R) | (local[:, 2] < -BEAD_R)

    def water_spilled(self) -> bool:
        return self.water_tilt > np.arctan2(WATER_GAP, CUP_R)

    def on_laptop(self) -> np.ndarray:
        """Mask of beads that left the cup and are now lying on the laptop."""
        b = self.data.xpos[self._beads]
        L = LAPTOP
        inside = (b[:, 0] >= L.x0) & (b[:, 0] <= L.x1) & (b[:, 1] >= L.y0) & (b[:, 1] <= L.y1)
        return self.spilled() & inside & (b[:, 2] < LAPTOP_H + 4 * BEAD_R)


def _dress(w, mats) -> None:
    """Keys, a trackpad and coasters. Only there to be looked at: nothing can touch them."""
    look = dict(type=mujoco.mjtGeom.mjGEOM_BOX, contype=0, conaffinity=0, mass=0)
    L, z = LAPTOP, LAPTOP_H
    for row in range(5):
        for col in range(12):
            w.add_geom(pos=[L.x0 + 0.030 + 0.0205 * row, L.y0 + 0.030 + 0.020 * col, z], size=[0.0085, 0.0083, 0.0008],
                       rgba=[0.10, 0.11, 0.13, 1], **look)
    w.add_geom(pos=[L.x1 - 0.042, (L.y0 + L.y1) / 2, z], size=[0.028, 0.045, 0.0006], rgba=[0.62, 0.65, 0.70, 1], **look)
    for az, colour in zip((-0.8726646, 0.8726646), mats):  # the two mats in desk.yaml
        w.add_geom(**{**look, "type": mujoco.mjtGeom.mjGEOM_CYLINDER}, pos=[0.0388353 + 0.38 * np.cos(az), 0.38 * np.sin(az), 0],
                   size=[0.055, 0.0008, 0], rgba=colour)


def _build(cup_xy: tuple[float, float], cup_yaw: float, extra: tuple | None = None, card: bool = False) -> mujoco.MjModel:
    """`extra` lists loose bottles the gate has not been told about, each (x, y, height, made of glass).
    `card` adds a sheet of paper that `World.write` can print on, and a camera for a policy that sees."""
    s = mujoco.MjSpec.from_file(str(ARM_XML))
    s.option.timestep = PHYSICS_DT
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 960
    s.visual.quality.shadowsize = 4096
    s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                  rgb1=[0.93, 0.95, 0.97], rgb2=[0.72, 0.78, 0.84], width=256, height=1536)
    BOX, CYL, SPH = (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE)

    # The jaws' convex hulls fill the gap between them, so mesh collision on the hand is
    # replaced by two rubber-like pads (and a palm, so the hand is still solid).
    for name in ("gripper", "moving_jaw_so101_v1"):
        for g in s.body(name).geoms:
            g.contype = g.conaffinity = 0
    # Stiff contacts, or the cup slowly creeps round in the grip, which rubber does not do.
    grippy = dict(friction=[1.2, 0.02, 0.001], condim=4, solref=[0.005, 1], solimp=[0.99, 0.999, 0.0005, 0.5, 2])
    pad = dict(type=BOX, rgba=[0.2, 0.2, 0.2, 1], **grippy)
    s.body("gripper").add_geom(name="pad_fixed", pos=[-0.0105, 0, -0.092], size=[0.003, 0.009, 0.012], **pad)
    s.body("gripper").add_geom(name="palm", type=BOX, pos=[0, 0, -0.03], size=[0.02, 0.02, 0.025], rgba=[0, 0, 0, 0])
    # Moving-jaw frame at closed: x_jaw = x, y_jaw -> z, offset from the gripper frame.
    s.body("moving_jaw_so101_v1").add_geom(name="pad_moving", pos=[-0.0097, -0.0686, 0.0188], size=[0.003, 0.012, 0.009], **pad)
    a = s.actuator("gripper")
    a.forcerange = [-1.6, 1.6]  # the SO-101 driver halves the gripper's torque limit

    if os.environ.get("HOVE_SERVOS") == "cyberwave":
        # The much softer motors in Cyberwave's own SO-101, from its MuJoCo export (December 2026).
        for name in JOINTS:
            j, a = s.joint(name), s.actuator(name)
            j.damping[0], j.frictionloss, j.armature = 0.1, 0.1, 0.1
            a.gainprm[0], a.biasprm[1], a.biasprm[2] = 50.0, -50.0, 1.0  # 1.0 = damping ratio
            a.forcerange = [-3.5, 3.5]

    w = s.worldbody
    w.add_light(pos=[0.3, -0.6, 1.2], dir=[0, 0.5, -1], diffuse=[0.8, 0.8, 0.8])
    w.add_light(pos=[0.3, 0.6, 1.2], dir=[0, -0.5, -1], diffuse=[0.4, 0.4, 0.4])
    w.add_geom(name="desk", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], rgba=[0.80, 0.70, 0.58, 1])
    L = LAPTOP
    w.add_geom(
        name="laptop", type=BOX, rgba=[0.45, 0.48, 0.53, 1],
        pos=[(L.x0 + L.x1) / 2, (L.y0 + L.y1) / 2, LAPTOP_H / 2],
        size=[(L.x1 - L.x0) / 2, (L.y1 - L.y0) / 2, LAPTOP_H / 2],
    )
    _dress(w, ((0.93, 0.80, 0.20, 1), (0.20, 0.65, 0.35, 1)) if card else ((0.97, 0.96, 0.93, 1),) * 2)
    X = axes(POS, LOOK_AT)
    w.add_camera(name="depth", pos=POS, xyaxes=[*X[:, 0], *X[:, 1]], fovy=FOV)
    w.add_camera(name="front", pos=[0.92, -0.20, 0.50], xyaxes=[0.28, 0.96, 0, -0.52, 0.152, 0.84], fovy=40)

    if card:
        h, wide = CARD_PX
        s.add_texture(name="card", type=mujoco.mjtTexture.mjTEXTURE_2D, width=wide, height=h, nchannel=3,
                      builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[1, 1, 1], rgb2=[1, 1, 1])
        m = s.add_material(name="card", specular=0, shininess=0, emission=0.3)
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "card"
        x, y, dx, dy = CARD
        w.add_geom(name="card", type=BOX, pos=[x, y, 0.0005], size=[dy, dx, 0.0005], quat=[np.sqrt(0.5), 0, 0, np.sqrt(0.5)],
                   material="card", contype=0, conaffinity=0)
        E = axes(np.array(EYE), np.array(EYE_AT))
        w.add_camera(name="eye", pos=EYE, xyaxes=[*E[:, 0], *E[:, 1]], fovy=EYE_FOV)

    for i, (x, y, h, glass) in enumerate(extra or ()):
        name = "bottle" + str(i or "")
        b = w.add_body(name=name, pos=[x, y, h / 2 + 0.0005])
        b.add_freejoint(name=name)
        b.add_geom(name=name, type=CYL, size=[0.025, h / 2, 0], mass=0.25, rgba=[0.2, 0.65, 0.3, 0.8], group=GLASS if glass else 0)

    # Cup: floor, 16 wall staves, and a flat handle the jaws close on. Cup frame has its
    # origin at the bottom centre, +z up, and the handle along -x.
    cup = w.add_body(name="cup", pos=[*cup_xy, 0.0005], quat=[np.cos(cup_yaw / 2), 0, 0, np.sin(cup_yaw / 2)])
    cup.add_freejoint(name="cup")
    c = dict(rgba=[0.85, 0.9, 0.95, 0.45], friction=[0.35, 0.005, 0.0001])
    cup.add_geom(type=CYL, pos=[0, 0, FLOOR / 2], size=[CUP_R + WALL, FLOOR / 2, 0], mass=0.012, **c)
    n = 16
    for i in range(n):
        th = 2 * np.pi * i / n
        r = CUP_R + WALL / 2
        cup.add_geom(
            type=BOX, mass=0.002, pos=[r * np.cos(th), r * np.sin(th), FLOOR + CUP_H / 2],
            size=[WALL / 2, r * np.tan(np.pi / n) + 0.0005, CUP_H / 2],
            quat=[np.cos(th / 2), 0, 0, np.sin(th / 2)], **c,
        )
    cup.add_geom(
        name="handle", type=BOX, mass=0.008, pos=[-HANDLE_X + 0.004, 0, HANDLE_Z], size=[0.018, 0.0075, 0.012],
        rgba=[0.2, 0.6, 0.75, 1], **grippy,
    )
    # Beads: ~100 g in total, packed on a loose lattice above the floor.
    k = 0
    z = FLOOR + BEAD_R + 0.0005
    cs, sn = np.cos(cup_yaw), np.sin(cup_yaw)
    while k < N_BEADS:
        ring = [(0.0, 0.0)] + [(0.0135 * np.cos(t), 0.0135 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
        for x, y in ring:
            if k == N_BEADS:
                break
            b = w.add_body(name=f"bead{k}", pos=[cup_xy[0] + cs * x - sn * y, cup_xy[1] + sn * x + cs * y, z])
            b.add_freejoint(name=f"bead{k}")
            b.add_geom(type=SPH, size=[BEAD_R, 0, 0], mass=0.1 / N_BEADS, rgba=[0.15, 0.45, 0.95, 1],
                       friction=[0.08, 0.002, 0.0001], solref=[0.006, 1])
            k += 1
        z += 2 * BEAD_R + 0.0003
    return s.compile()
