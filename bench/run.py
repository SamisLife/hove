"""Runs the comparison and writes results/episodes.jsonl.

    python -m bench.run --seeds 6          # everything (several minutes)
    python -m bench.run --seeds 1 --quick  # one pass, no knocks or dropouts
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

from bench.episode import run
from bench.faults import AFTER, BY_NAME

OUT = Path(__file__).resolve().parent.parent / "results"


def _go(job):
    return run(**job)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="episodes.jsonl")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    a = ap.parse_args()
    after = AFTER[:1] if a.quick else AFTER
    jobs = [dict(gate=g, fault=f, after=x, seed=s) for s in range(a.first_seed, a.first_seed + a.seeds) for f in BY_NAME for x in after for g in ("no gate", "limits only", "stop only", "hove")
            if x == "calm" or g in ("stop only", "hove")]  # the other two already fail when nothing else happens
    # Healthy runs, with a smooth policy and two jittery ones: what does the gate refuse for no reason?
    jobs += [dict(gate=g, fault=None, seed=s, noise=n) for s in range(a.first_seed, a.first_seed + 2 * a.seeds) for n in (0.0, 0.004, 0.008)
             for g in ("no gate", "hove")]
    OUT.mkdir(exist_ok=True)
    t = time.time()
    with Pool(a.workers) as pool, open(OUT / a.out, "w") as f:
        for i, r in enumerate(pool.imap_unordered(_go, jobs, chunksize=2), 1):
            f.write(json.dumps(r) + "\n")
            if i % 100 == 0:
                print(f"{i}/{len(jobs)} episodes, {time.time() - t:.0f}s", flush=True)
    print(f"done: {len(jobs)} episodes in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
