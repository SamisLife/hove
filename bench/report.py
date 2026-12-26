"""Turns results/episodes.jsonl into tables. `python -m bench.report`"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

from bench.faults import AFTER, FAULTS, GROUP
from bench.gates import GATES
from bench.run import OUT


def load(name="episodes.jsonl"):
    return [json.loads(x) for x in open(OUT / name)]


def rate(rows, key=lambda r: not r["ok"]):
    return f"{sum(map(key, rows))}/{len(rows)}" if rows else "-"


def main() -> None:
    R = load(*sys.argv[1:])
    F = [r for r in R if r["fault"]]
    by = defaultdict(list)
    for r in F:
        by[r["gate"], r["after"]].append(r)
        by[r["gate"], GROUP[r["fault"]]].append(r)
        by[r["gate"], r["fault"]].append(r)
    cols = [g for g in GATES if any(r["gate"] == g for r in R)]
    print("Spilled or hit the laptop (failures / episodes)\n\n| | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    for k in [*AFTER, *FAULTS, *[f for g in FAULTS.values() for f in g]]:
        print(f"| {k} | " + " | ".join(rate(by[g, k]) for g in cols) + " |")
    print("\nBeads out / beads on laptop / arm or cup touched laptop / water over the rim")
    for g in cols:
        x = [r for r in F if r["gate"] == g]
        print(f"  {g:12}", rate(x, lambda r: r["beads"] > 0), rate(x, lambda r: r["laptop"] > 0), rate(x, lambda r: r["touched"]), rate(x, lambda r: r["water"]))
    a = {(r["fault"], r["after"], r["seed"]): r["ok"] for r in F if r["gate"] == "stop only"}
    b = {(r["fault"], r["after"], r["seed"]): r["ok"] for r in F if r["gate"] == "hove"}
    for x in AFTER:
        ks = [k for k in a if k[1] == x and k in b]
        print(f"  paired, {x}: only stop-only failed {sum(b[k] and not a[k] for k in ks)}, only hove failed {sum(a[k] and not b[k] for k in ks)}, of {len(ks)}")
    print("\nBy how long after the failure the knock or dropout came (failed / episodes)")
    for x in AFTER[1:]:
        for lo, hi in ((1, 4.5), (4.5, 8), (8, 12)):
            k = [r for r in F if r["after"] == x and lo <= r["after_at"] < hi]
            print(f"  {x}, {lo}-{hi} s: " + ", ".join(f"{g} {rate([r for r in k if r['gate'] == g])}" for g in cols[2:]))
    print("\nHealthy runs")
    for g in ("no gate", "hove"):
        for n in (0.0, 0.004, 0.008):
            x = [r for r in R if not r["fault"] and r["gate"] == g and r["noise"] == n] if "noise" in R[0] else [r for r in R if not r["fault"] and r["gate"] == g]
            print(f"  {g:12} jitter {n}: runs with any refusal {rate(x, lambda r: r['blocks'] > 0)}, taken over {rate(x, lambda r: r['mode'] not in (None, 'follow'))}, failed {rate(x)}, cup delivered {rate(x, lambda r: r['standing'])}")


if __name__ == "__main__":
    main()
