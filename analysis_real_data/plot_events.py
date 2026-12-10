"""Zoomed views of typical poor-control events in the real leaching dataset (1-min sampling assumed)."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"E:/postgraduate/data/浸出数据.xlsx")
OUT = Path(__file__).resolve().parent
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK2, GRID = "#52514e", "#e6e5e1"

df = pd.read_excel(SRC)
df.columns = ["pH", "Fsup", "Fa1", "Fa2", "Fmix", "M1", "M2", "M3", "Fa", "M"]
df["t"] = np.arange(len(df)) / 60.0

EVENTS = [
    ("A  酸上清猛增 + 同时加酸 → 过酸到 2.3", 9, 19),
    ("B  3# 槽加焙砂（1# 减料转 3#）→ 欠酸到 3.7", 3, 11),
    ("C  停料/复产：停料后酸上清仍在进 → 2.1", 19, 33),
    ("D  酸上清 +100 m³/h，废酸只小幅下调 → 过酸 5.6 h", 93, 105),
]


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=7)


fig, axs = plt.subplots(3, len(EVENTS), figsize=(17, 8.5), sharex="col")
for j, (title, a, b) in enumerate(EVENTS):
    d = df[(df.t >= a) & (df.t <= b)]
    ax = axs[0, j]
    ax.axhspan(3.0, 3.5, color="#d8e8f8", alpha=0.6, lw=0)
    ax.plot(d.t, d.pH, color=C1, lw=1.4)
    ax.set_ylim(2.0, 3.8)
    ax.set_title(title, loc="left", fontsize=9)
    if j == 0:
        ax.set_ylabel("pH", fontsize=9)

    ax = axs[1, j]
    ax.plot(d.t, d.Fa, color=C1, lw=1.3, label="废酸总量 Fa")
    ax.plot(d.t, d.Fsup / 3.0, color=C2, lw=1.3, label="酸上清 Fsup ÷ 3")
    if j == 0:
        ax.set_ylabel("m³/h", fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc="upper left")

    ax = axs[2, j]
    ax.plot(d.t, d.M1 + d.M2, color=C1, lw=1.3, label="1#+2# 焙砂")
    ax.plot(d.t, d.M3, color=C3, lw=1.3, label="3# 焙砂")
    ax.set_xlabel("时间 / h", fontsize=8)
    if j == 0:
        ax.set_ylabel("t/h", fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc="center left")

for ax in axs.flat:
    style(ax)
fig.tight_layout()
fig.savefig(OUT / "fig2_typical_events.png", dpi=110)
