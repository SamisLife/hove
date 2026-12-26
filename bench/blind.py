"""What the gate cannot know. Each case breaks something it relies on. `python -m bench.blind`"""
from __future__ import annotations

import json
import os
from multiprocessing import Pool

from bench.episode import BLIND
from bench.run import OUT, _go
from sim.camera import BROKEN

GATES = ("stop only", "hove, no camera", "hove")
CRASH, HEALTHY = "crashed policy", None
APPEARS = "bottle appears after the crash"
# (what is wrong with the desk or the gripper, what the policy does, what is wrong with the camera)
DESK = [(b, CRASH, None) for b in BLIND if b != "gripper reads zero"] + [("bottle in the way", HEALTHY, None)]
GRIP = [("gripper reads zero", f, None) for f in ("tilt creep", "let go", CRASH)]
CAMERA = [(b, f, c) for c in BROKEN for b, f in ((None, CRASH), (APPEARS, CRASH), (None, HEALTHY))]


def main(seeds: int = 6, first: int = 100) -> None:
    jobs = [dict(gate=g, fault=f, blind=b, camera=c, seed=s) for s in range(first, first + seeds)
            for b, f, c in DESK + GRIP + CAMERA for g in GATES if c is None or g == "hove"]
    with Pool(max(1, (os.cpu_count() or 4) - 4)) as p:
        R = p.map(_go, jobs, chunksize=1)
    OUT.mkdir(exist_ok=True)
    (OUT / "blind.jsonl").write_text("".join(json.dumps(r) + "\n" for r in R))
    for b, f, c in DESK + GRIP + CAMERA:
        rows = {g: [r for r in R if (r["gate"], r["blind"], r["fault"], r["camera"]) == (g, b, f, c)] for g in GATES}
        print(f"{b or 'nothing on the desk':31} | {f or 'healthy policy':14} | camera {c or 'fine':8} | " + ", ".join(
            f"{g}: failed {sum(not r['ok'] for r in x)}/{len(x)}, put down {sum(r['standing'] for r in x)}" for g, x in rows.items() if x))


if __name__ == "__main__":
    main()
