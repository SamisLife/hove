"""How hard does the knock have to be? `python -m bench.knocks`"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool

from bench.run import OUT, _go

FORCES = (10, 20, 30, 40, 60)


def main(seeds: int = 8, workers: int = 4) -> None:
    jobs = [dict(gate=g, fault="crashed policy", after="knock", seed=s, knock=float(k), after_at=9.0)
            for s in range(seeds) for k in FORCES for g in ("stop only", "hove")]
    with Pool(workers) as p:
        R = p.map(_go, jobs, chunksize=1)
    OUT.mkdir(exist_ok=True)
    (OUT / "knocks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in R))
    for k in FORCES:
        f = lambda g, key: sum(key(r) for r in R if r["gate"] == g and r["knock"] == k)
        bad, lap = (lambda r: not r["ok"]), (lambda r: r["laptop"] > 0 or r["touched"])
        print(f"{k:3} N for 0.12 s: failed stop-only {f('stop only', bad)}/{seeds}, hove {f('hove', bad)}/{seeds};"
              f" reached the laptop {f('stop only', lap)} vs {f('hove', lap)}")


if __name__ == "__main__":
    main(workers=int(sys.argv[1]) if len(sys.argv) > 1 else 10)
