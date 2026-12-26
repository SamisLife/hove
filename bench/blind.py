"""What the gate cannot know. Each case breaks something it relies on. `python -m bench.blind`"""
from __future__ import annotations

import json
from multiprocessing import Pool

from bench.episode import BLIND
from bench.run import OUT, _go

CASES = [("bottle in the way", "crashed policy"), ("mat already taken", "crashed policy"),
         ("gripper reads zero", "tilt creep"), ("gripper reads zero", "let go"), ("gripper reads zero", "crashed policy")]


def main(seeds: int = 6, workers: int = 10) -> None:
    jobs = [dict(gate=g, fault=f, blind=b, seed=s) for s in range(seeds) for b, f in CASES for g in ("stop only", "hove")]
    with Pool(workers) as p:
        R = p.map(_go, jobs, chunksize=1)
    OUT.mkdir(exist_ok=True)
    (OUT / "blind.jsonl").write_text("".join(json.dumps(r) + "\n" for r in R))
    for b, f in CASES:
        line = [f"{g} {sum(not r['ok'] for r in R if (r['gate'], r['blind'], r['fault']) == (g, b, f))}/{seeds} failed" for g in ("stop only", "hove")]
        print(f"{b:20} + {f:15} " + ", ".join(line))


if __name__ == "__main__":
    assert set(b for b, _ in CASES) == set(BLIND)
    main()
