"""Draws the results chart in the README from the saved episode records.

    python -m bench.chart
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROWS = [("calm", "Nothing else happens"), ("knock", "Someone knocks the arm"), ("motor dropout", "A motor drops out for 1 s")]
GATES = [("stop only", "Just stopping", "#f47230"), ("hove", "Hove", "#257de0")]
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"


def main() -> None:
    R = [json.loads(x) for x in open("results/episodes.jsonl")]
    fig, ax = plt.subplots(figsize=(8.6, 3.5), dpi=200)
    for i, (after, _) in enumerate(ROWS):
        for j, (gate, _, colour) in enumerate(GATES):
            k = [r for r in R if r["gate"] == gate and r["after"] == after and r["fault"]]
            bad = sum(not r["ok"] for r in k)
            assert len(k) == 60
            y = i + (j - 0.5) * 0.34
            ax.barh(y, bad, height=0.31, color=colour)
            ax.text(bad + 0.8, y, str(bad), va="center", color=INK, fontsize=11)
    ax.set_yticks(range(len(ROWS)), [r[1] for r in ROWS], fontsize=11, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 64)
    ax.set_xticks([0, 20, 40, 60])
    ax.tick_params(length=0, labelcolor=SOFT)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Runs that ended in a spill or a hit laptop, out of 60", color=SOFT, fontsize=10)
    fig.legend(handles=[Patch(color=c, label=n) for _, n, c in GATES], loc="upper left", bbox_to_anchor=(0.01, 0.90),
               ncols=2, frameon=False, fontsize=10.5, handlelength=0.9, handleheight=0.9)
    fig.text(0.02, 0.93, "What happens after the policy fails", fontsize=13, weight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    out = Path("docs/images/results.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")


if __name__ == "__main__":
    main()
