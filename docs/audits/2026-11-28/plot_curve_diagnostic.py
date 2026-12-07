"""Plot the archived validation CSV directly, with no filtering or interpolation of missing evaluations."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

OUT = Path(__file__).resolve().parent
with (OUT.parents[2] / "results" / "corl_learning_curves.csv").open(
        encoding="utf-8-sig", newline="") as f:
    raw = list(csv.DictReader(f))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.4,
                     "axes.labelcolor": "#273644", "xtick.color": "#465665",
                     "ytick.color": "#465665", "savefig.facecolor": "white"})
fig, axes = plt.subplots(2, 3, figsize=(14.4, 7.4))
fig.subplots_adjust(left=.072, right=.986, top=.77, bottom=.16, hspace=.21, wspace=.24)

algs = [("TD3_BC", "TD3+BC", "#12618c", "o"), ("CQL", "CQL", "#ab5208", "s")]
seeds = [(0, "Seed 0", "#007f74", "o", "-"),
         (1, "Seed 1", "#8655a1", "^", "--"), (2, "Seed 2", "#a4353c", "s", "-.")]

def data(algo, seed=None, start=0, metric="Weighted4321_OOB_pct"):
    g = [r for r in raw if r["algo"] == algo and
         (seed is None or int(r["train_seed"]) == seed)]
    steps = sorted({int(r["step"]) for r in g if int(r["step"]) >= start})
    ys = []
    for t in steps:
        vs = [float(r[metric]) for r in g if int(r["step"]) == t]
        assert len(vs) == (3 if seed is None else 1)
        ys.append(mean(vs))
    return [t / 1000 for t in steps], ys

for row, metric in enumerate(("Weighted4321_OOB_pct", "Obs_Return")):
    for col, ax in enumerate(axes[row]):
        if col < 2:
            start = 5000 if col == 1 else 0
            for algo, _, color, mark in algs:
                x, y = data(algo, start=start, metric=metric)
                ax.plot(x, y, color=color, lw=1.75, marker=mark, ms=3.6, zorder=3)
        else:
            for seed, _, color, mark, ls in seeds:
                x, y = data("BCQ", seed=seed, metric=metric)
                ax.plot(x, y, color=color, lw=1.45, ls=ls, marker=mark, ms=3.3, zorder=3)
        ax.axvline(10, c="#6f7f8b", ls=(0, (3, 3)), lw=.9)
        ax.set_xlim((3, 82) if col == 1 else (-1.8, 82))
        ax.set_xticks(([5, 10, 20, 40, 60, 80] if col == 1 else [0, 10, 20, 40, 60, 80]))
        if row == 0:
            ax.set_ylim((-3, 103) if col != 1 else (0, 25))
            ax.tick_params(labelbottom=False)
        else:
            ax.set_ylim((362, 505) if col == 1 else (-1800, 600))
            ax.set_xlabel("Gradient updates (thousands)")
        ax.grid(axis="y", c="#d9e1e6", alpha=.8, lw=.7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bac6ce")
        ax.tick_params(length=3)

axes[0, 0].set_ylabel("True pH out of band (%)")
axes[1, 0].set_ylabel("Observable return per 48 h")
for ax, title in zip(axes[0], ("Entire run", "Detail from 5k updates", "BCQ, individual training runs")):
    ax.set_title(title, fontsize=11, loc="left", weight="bold", pad=8, color="#243846")
fig.text(.072, .945, "Closed-loop performance does not settle at a common update count",
         fontsize=17, weight="bold", color="#192e40")
fig.text(.072, .906, "Validation on S1–S4, environment seeds 2001–2003.  "
         "The dotted vertical line marks 10k updates.", fontsize=10.4, color="#415568")
def handle(name, color, mark, ls="-"):
    return mlines.Line2D([], [], color=color, marker=mark, markersize=4,
                         linestyle=ls, linewidth=1.7, label=name)
fig.legend(handles=[handle(label + "  (3-seed mean)", c, m) for _, label, c, m in algs],
           loc="lower left", bbox_to_anchor=(.067, .836), ncol=2, frameon=False, fontsize=9)
fig.legend(handles=[handle(label, c, m, ls) for _, label, c, m, ls in seeds],
           loc="lower left", bbox_to_anchor=(.722, .836), ncol=3,
           frameon=False, fontsize=9, columnspacing=1.1)
fig.text(.072, .052, "Dots are recorded checkpoints. Lines connect adjacent evaluations; no smoothing.  "
         "OOB weights: S1/S2/S3/S4 = .2/.3/.4/.1. Return weights: .25 each.",
         fontsize=9.1, color="#415568")
fig.savefig(OUT / "curve_diagnostic.png", dpi=150)
plt.close(fig)
