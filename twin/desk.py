"""Builds the "Hove desk" scene in Cyberwave: two SO-101s side by side, each with a laptop and a cup.

    export CYBERWAVE_API_KEY=...
    python -m twin.desk

It makes one private environment in your own workspace and reuses it after that. Everything here
runs in Playground mode, which is free and moves no motor.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hove.kinematics import CUP_BELOW, CUP_OFFSET, level_ik
from sim.carry import polar

SAVED = Path(__file__).with_name("scene.json")  # the ids of your own environment and twins, not in git
ENVIRONMENT, ROBOT = "Hove desk", "the-robot-studio/so101"
SIDES = {"stop only": ("Just stopping", -0.45), "hove": ("With Hove", 0.45)}  # gate: name, metres to the side

# Cyberwave's SO-101 has the same shape as ours to 0.002 mm, but its base is turned a quarter and sits
# 32.5 mm lower. Placed like this, a point in the environment is the same point in Hove's frame.
PLACE = dict(position_x=0.0158, position_y=-0.0208, position_z=-0.0325,
             rotation_w=0.70710678, rotation_x=0.0, rotation_y=0.0, rotation_z=0.70710678)
ROLL_ZERO = np.array([0, 0, 0, 0, 0.0486795, 0])  # its wrist roll reads zero 2.79 degrees away from ours

CUP_H, CUP_R = 0.045, 0.032
UPRIGHT = (1.0, 0.0, 0.0, 0.0)
# Where the cup sits in the gripper's own frame, whose -y axis points up.
IN_HAND = dict(position=dict(x=0.0, y=CUP_BELOW - CUP_H / 2, z=-0.092 - CUP_OFFSET),
               rotation=dict(w=0.70710678, x=0.70710678, y=0.0, z=0.0))
SHAPES = ("Laptop", "Laptop key", "Laptop trackpad", "Safe spot", "Cup", "Spilled")


def connect():
    from cyberwave import Cyberwave
    cw = Cyberwave()  # reads CYBERWAVE_API_KEY
    cw.affect("playground")
    return cw


def their_joints(q) -> dict[str, float]:
    """Our joint angles as Cyberwave's twin wants them."""
    return {f"_{i + 1}": float(v) for i, v in enumerate(np.asarray(q) - ROLL_ZERO)}


def shape(kind: str, name: str, at, quat=UPRIGHT, **parameters) -> dict:
    """One thing to draw. These are only for looking at, the physics runs in `sim/`."""
    return dict(template_key=f"cyberwave/{kind}", name=name, fixed_base=True, parameters=dict(disable_collision=True, **parameters),
                position=dict(zip("xyz", map(float, at))), rotation=dict(zip("wxyz", map(float, quat))))


def add(cw, environment: str, shapes: list[dict]) -> None:
    from cyberwave.rest import EnvironmentProceduralPrimitiveBulkCreateSchema as Many
    if shapes:
        cw.api.src_app_api_environments_create_environment_procedural_primitives_bulk(
            environment, Many.from_dict({"procedural_primitives": shapes}))


def remove(cw, environment: str, *names: str) -> None:
    """Remove the shapes with exactly these names, and nothing else."""
    from cyberwave.rest import EnvironmentProceduralPrimitiveBulkDeleteSchema as Gone
    ids = [x["id"] for x in cw.environments.get(environment).settings.get("procedural_primitives", []) if x["name"] in names]
    if ids:
        cw.api.src_app_api_environments_delete_environment_procedural_primitives_bulk(environment, Gone.from_dict({"ids": ids}))


def put_cup(cw, scene: dict, gate: str, at=None, quat=UPRIGHT, solid=False) -> None:
    """Draw the cup in the gripper, or standing with its base at `at`. A solid cup can knock things over."""
    from cyberwave.rest import EnvironmentProceduralPrimitiveCreateSchema as One
    environment, name = scene["environment"], f"Cup ({SIDES[gate][0]})"
    remove(cw, environment, name)
    if at is None:
        cup = shape("cylinder", name, (0, 0, 0), radius=CUP_R, height=CUP_H, color="#2563eb")
        cup["parameters"]["disable_collision"] = not solid
        cup |= dict(attach_to=dict(type="twin_link", twin_uuid=scene["twins"][gate], link="gripper"), attach_offset=IN_HAND)
    else:
        w, x, y, z = quat
        up = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        cup = shape("cylinder", name, np.asarray(at) + up * CUP_H / 2, quat, radius=CUP_R, height=CUP_H, color="#2563eb")
    cw.api.src_app_api_environments_create_environment_procedural_primitive(environment, One.from_dict(cup))


def desk(name: str, dy: float) -> list[dict]:
    """A laptop, and a green spot on each side of it where a cup may be put down."""
    out = [shape("box", f"Laptop ({name})", (0.40, dy, 0.009), width=0.22, depth=0.28, height=0.018, color="#cbd5e1"),
           shape("box", f"Laptop trackpad ({name})", (0.46, dy, 0.019), width=0.055, depth=0.09, height=0.002, color="#94a3b8")]
    out += [shape("box", f"Laptop key ({name})", (0.325 + 0.023 * r, dy - 0.108 + 0.027 * k, 0.0195), width=0.018, depth=0.022, height=0.003, color="#1e293b")
            for r in range(4) for k in range(9)]
    for degrees in (-50, 50):
        x, y = polar(np.radians(degrees))
        out.append(shape("cylinder", f"Safe spot ({name})", (x, y + dy, 0.0015), radius=0.055, height=0.003, color="#22c55e"))
    return out


def build(cw) -> dict:
    from cyberwave.rest import EnvironmentCreateSchema
    workspace = str(cw.workspaces.list()[0].uuid)
    # The list also holds other people's public environments, so the workspace has to match too.
    env = next((e for e in cw.environments.list() if e.name == ENVIRONMENT and str(e.workspace_uuid) == workspace), None)
    if env is None:
        env = cw.api.src_app_api_environments_create_standalone_environment(EnvironmentCreateSchema(
            name=ENVIRONMENT, description="Hove, a safety gate for robot arms", workspace_uuid=workspace, visibility="private"))
    scene = {"environment": str(env.uuid), "twins": {}}
    there = {t.name: str(t.uuid) for t in cw.twins.list(environment_id=scene["environment"])}
    remove(cw, scene["environment"], *[f"{s} ({name})" for s in SHAPES for name, _ in SIDES.values()])
    for gate, (name, dy) in SIDES.items():
        place = {**PLACE, "position_y": PLACE["position_y"] + dy}
        if name in there:
            cw.twins.update(there[name], **place)
            scene["twins"][gate] = there[name]
        else:
            scene["twins"][gate] = str(cw.twin(ROBOT, environment_id=scene["environment"], name=name, **place).uuid)
        add(cw, scene["environment"], desk(name, dy))
        put_cup(cw, scene, gate)
        cw.twin(twin_id=scene["twins"][gate]).joints.set(their_joints(level_ik(*polar(0.0), 0.11, 0.0)))
    SAVED.write_text(json.dumps(scene, indent=1))
    return scene


if __name__ == "__main__":
    cw = connect()
    build(cw)
    print(f"Built the {ENVIRONMENT!r} environment. Open it in Cyberwave and choose Playground Mode.")
    cw.disconnect()
