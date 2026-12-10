"""Plot verified checkpoint summaries; panels use separate training budgets."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

p = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.65), sharey=True)
colors = {"BC": "#5d6b7d", "IQL": "#087e72", "TD3_BC": "#cb6b17"}
refcolors = {"Behavior_Pool": "#8a4a62", "GoodSpatialFF_5m": "#606254"}
for ax, path, title in zip(axes, [p, p/"long_iql"], ["8,000 步预算：三种算法", "24,000 步预算：重新训练 IQL"]):
    with (path/"summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["policy"] in refcolors:
            ax.axhline(float(r["oob_pct"]), color=refcolors[r["policy"]],
                       ls="--" if r["policy"]=="Behavior_Pool" else ":", lw=1.5)
    for algo, color in colors.items():
        sub = sorted((r for r in rows if r["policy"]==algo),key=lambda r:int(r["step"]))
        if not sub:
            continue
        x = [int(r["step"])/1000 for r in sub]
        ax.fill_between(x, [float(r["seed_min"]) for r in sub],
                        [float(r["seed_max"]) for r in sub], color=color, alpha=.12, lw=0)
        ax.plot(x, [float(r["oob_pct"]) for r in sub], marker="o", lw=2.2, color=color)
        ax.set_xticks(x)
    ax.set(title=title, xlabel="梯度更新次数（千步）", ylim=(0,103))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#ddd", lw=.7)
axes[0].set_ylabel("真实出口 pH 越界时间（%，越低越好）")
handles = [Line2D([],[],marker="o",color=c,label=k.replace("_","+")) for k,c in colors.items()]
handles += [Line2D([],[],ls=sty,color=refcolors[k],label=lbl) for k,sty,lbl in [
    ("Behavior_Pool","--","混合行为策略"),("GoodSpatialFF_5m",":","强空间前馈")]]
fig.legend(handles=handles,loc="upper center",ncol=5,frameon=False)
fig.text(.5,.018,"每个点先对相同的 4 条验证轨迹取均值，再对 3 个训练种子取均值；阴影为训练种子范围。",ha="center",fontsize=9)
fig.tight_layout(rect=(0,.065,1,.90))
fig.savefig(p/"validation_curves.png",dpi=160,facecolor="white")
