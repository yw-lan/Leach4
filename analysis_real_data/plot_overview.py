"""Overview of the real plant leaching dataset (浸出数据.xlsx): pH vs acid / calcine / liquor flows.

Assumes 1-min sampling (inferred from pH autocorrelation); x-axis in hours.
"""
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

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK2, GRID = "#52514e", "#e6e5e1"


def load(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = ["pH", "Fsup", "Fa1", "Fa2", "Fmix", "M1", "M2", "M3", "Fa", "M"]
    df["t_h"] = np.arange(len(df)) / 60.0
    return df


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(INK2)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def main():
    df = load(SRC)
    t = df.t_h
    fig, axs = plt.subplots(5, 1, figsize=(15, 13), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1, 1, 1]})

    ax = axs[0]
    ax.axhspan(3.0, 3.5, color="#d8e8f8", alpha=0.6, lw=0)
    ax.plot(t, df.pH, color=C1, lw=1.0)
    ax.set_ylabel("出口 pH", fontsize=9)
    ax.set_title("pH（蓝带 = 目标范围 3.0–3.5）", loc="left", fontsize=10)

    ax = axs[1]
    ax.plot(t, df.Fa1, color=C1, lw=1.0, label="1#废液 Fa1")
    ax.plot(t, df.Fa2, color=C2, lw=1.0, label="2#废液 Fa2")
    ax.set_ylabel("m³/h", fontsize=9)
    ax.set_title("废酸（控制量）", loc="left", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)

    ax = axs[2]
    ax.plot(t, df.M1, color=C1, lw=1.0, label="1#焙砂 M1")
    ax.plot(t, df.M2, color=C2, lw=1.0, label="2#焙砂 M2")
    ax.plot(t, df.M3, color=C3, lw=1.0, label="3#焙砂 M3")
    ax.set_ylabel("t/h", fontsize=9)
    ax.set_title("焙砂加料（扰动）", loc="left", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=3)

    ax = axs[3]
    ax.plot(t, df.Fsup, color=C1, lw=1.0, label="酸上清 Fsup")
    ax.plot(t, df.Fmix, color=C2, lw=1.0, label="混合液 Fmix")
    ax.set_ylabel("m³/h", fontsize=9)
    ax.set_title("液相进料（扰动）", loc="left", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)

    ax = axs[4]
    ratio = np.where(df.M > 5, df.Fa / df.M.clip(lower=1e-3), np.nan)
    ax.plot(t, ratio, color=C1, lw=1.0)
    ax.set_ylabel("m³/t", fontsize=9)
    ax.set_title("酸矿比 = 废酸总量 / 焙砂总量（焙砂 < 5 t/h 时不画）", loc="left", fontsize=10)
    ax.set_xlabel("时间 / h（按 1 min 采样推算）", fontsize=9)

    for ax in axs:
        style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_overview.png", dpi=110)


if __name__ == "__main__":
    main()
