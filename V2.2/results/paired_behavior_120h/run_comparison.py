"""Same-disturbance comparisons of fixed V2.2 crew roles, five-minute decisions."""

import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from baseline_controllers import ShiftSpecV22, instantiate_v22_role_controller
from config import make_v22_2d_config
from multi_rate_env import MultiRateLeachEnv, evaluate_5min_episode_metrics

# Representative fixed values at the centers of the collection role's ranges.
# No scheduler, cross-shift retuning, or injected AR(1) action exploration.
SPECS = (
    ShiftSpecV22("poor_step_lag", 58.0, 1.0, 0.0, (40, 56), 2.94, 3.56, 5.0),
    ShiftSpecV22("medium_static_ff", 52.0, 1.0, 0.0),
    ShiftSpecV22("good_spatial_ff", 48.0, 1.0, -2.95),
)
CTRL_SEED = 73051
EXO = ("regime_id", "m1_true_th", "m2_true_th", "m3_true_th", "fsup_true_m3h",
       "fmix_true_m3h", "cf_true_gl", "beta_sol_true", "csup_true_gl", "cmix_true_gl",
       "temp_true_c", "mins_since_hidden_switch",
       "theta_fast_true", "mult_slow_true", "f_unmeas_true_m3h", "fe3_sup_true_gl")
TRACE = ("pH3_true", "pH3_meas", "fa1_cmd_m3h", "fa2_cmd_m3h", "s_zno_1_gl")
KPIS = ("OOB_pct", "OAR_below30_pct", "UAR_above35_pct", "RMSE_325",
        "Mean_step_dFa_cmd", "Mean_Fa_cmd_m3h", "Sludge1_pct", "Max_Sludge1_gl",
        "R1_OOB_pct", "R2_OOB_pct", "R3_OOB_pct", "R4a_OOB_pct", "R4b_OOB_pct")


def roll(task):
    seed, spec = task
    cfg = make_v22_2d_config()
    env = MultiRateLeachEnv(cfg)
    obs, info = env.reset(seed=seed)
    plant = env.base_env.plant
    init = (plant.state.copy(), obs["flat"].copy(), np.asarray(info["fa2d_cmd0"]).copy())
    assert len(info["pre_cut_diagnostics"]) == 240
    ctrl = instantiate_v22_role_controller(spec, cfg)
    ctrl.reset(seed=CTRL_SEED)
    minute = info["obs_1min"]
    ctrl.bumpless_init(info["fa2d_cmd0"], minute, info["warmup_obs_1min_seq"],
                       dt_min_ref=env.decision_minutes)
    travel, ret = [], 0.0
    for _ in range(env.episode_steps):
        _, reward, term, trunc, info = env.step(ctrl.decide(minute, dt_min=env.decision_minutes))
        ret += reward
        travel.append(info["cmd_delta_m3h"])
        for raw in info["obs_1min_seq"]:
            ctrl.observe_minute(raw)
        minute = info["obs_1min"]
    diag = env.get_diagnostics()
    assert len(diag) == 7200 and len(travel) == 1440 and trunc and not term
    applied = np.array([[r[k] for k in EXO] for r in diag])
    gen = env.base_env.exo_gen
    series = [gen._sample_at(k) for k in range(gen.total_min)]
    planned = np.array([[getattr(s, c.name) for c in fields(s)] for s in series])
    pc = cfg.plant
    kpi = evaluate_5min_episode_metrics(diag, ret, travel, fa_min_m3h=pc.fa_min_m3h,
                                          fa_max_m3h=pc.fa_max_m3h, fa1_bounds_m3h=pc.fa1_bounds_m3h,
                                          fa2_bounds_m3h=pc.fa2_bounds_m3h)
    trace = np.array([[r[k] for k in TRACE] for r in diag])
    assert np.isfinite(trace).all() and np.isfinite(applied).all()
    return seed, spec.role, init, applied, planned, trace, {k: kpi[k] for k in KPIS}


def plot(seed, anchor, outputs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Patch
    font_file = Path("C:/Windows/Fonts/msyh.ttc")
    font = FontProperties(fname=font_file) if font_file.is_file() else FontProperties(family="sans-serif")
    name = {"poor_step_lag": "弱 · 滞后人工", "medium_static_ff": "中 · 静态前馈",
            "good_spatial_ff": "强 · 空间快调"}
    role_color = dict(zip(name, ("#c6463d", "#3b69bc", "#12806b")))
    reg_names = {1: "R1 常规", 2: "R2 低负荷", 3: "R3 高负荷", 4: "R4a 切槽", 5: "R4b 停泵"}
    reg_colors = {1: "#e5e7ec", 2: "#aaddf0", 3: "#cdc1fa", 4: "#f8d370", 5: "#f4abb0"}
    time = np.arange(1, len(anchor) + 1) / 60
    reg = anchor[:, 0].astype(int)
    active_regimes = sorted(map(int, np.unique(reg)))
    edges = np.r_[0, np.flatnonzero(reg[1:] != reg[:-1]) + 1, len(reg)]
    fig, ax = plt.subplots(figsize=(13.6, 4.9), dpi=155)
    for beg, end in zip(edges[:-1], edges[1:]):
        ax.axvspan(beg/60, end/60, facecolor=reg_colors[reg[beg]], ec="none", alpha=.28, zorder=0)
    ax.axhspan(3.0, 3.5, facecolor="#829d91", alpha=.11, ec="none")
    ax.axhline(3.25, color="#556466", ls=":", lw=.8)
    for y in (3.0, 3.5):
        ax.axhline(y, color="#556466", ls="--", lw=.8)
    for _, role, _, _, _, trace, row in outputs:
        ax.plot(time, trace[:, 0], color=role_color[role], lw=1.08, alpha=.90,
                label=f"{name[role]}  {row['OOB_pct']:.1f}% 越界")
    subtitle = " · 仅 R1 / R2 / R3" if active_regimes == [1, 2, 3] else ""
    ax.set_title(f"V2.2 三种控制策略：同一份 120 h 扰动（种子 {seed}）{subtitle}",
                 fontproperties=font, fontsize=16, pad=39, loc="left")
    ax.set_xlabel("接管后时间（h，共同预运行的 4 h 不计）", fontproperties=font, fontsize=10)
    ax.set_ylabel("3 号槽真实出口 pH", fontproperties=font, fontsize=11)
    ax.set(xlim=(0,120), xticks=np.arange(0,121,8))
    ax.spines[["top","right"]].set_visible(False)
    lg = ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0,1.015), frameon=False, prop=font,
                   borderaxespad=0, labelspacing=.1, handlelength=1.7)
    ax.add_artist(lg)
    ax.legend(handles=[Patch(facecolor=reg_colors[r], alpha=.55, label=reg_names[r]) for r in active_regimes],
              loc="upper center", bbox_to_anchor=(.5,-.21), ncol=len(active_regimes), frameon=False, prop=font)
    ax.grid(axis="y", alpha=.14, zorder=0)
    fig.subplots_adjust(left=.072,right=.984,bottom=.24,top=.79)
    fig.savefig(HERE / f"paired_pH_seed{seed}.png", facecolor="white")
    plt.close(fig)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Run and plot one environment seed")
    args = parser.parse_args()
    if args.seed is None:
        manifest = json.loads((ROOT/"seed_manifest.json").read_text(encoding="utf-8"))
        seeds = manifest["val_4_seeds"]
        illustration, = [d["seed"] for d in manifest["week_details"]["val_4"] if d["archetype"]=="all_regime"]
        metrics_name = "paired_metrics.csv"
    else:
        seeds = [args.seed]
        illustration = args.seed
        metrics_name = f"paired_metrics_seed{args.seed}.csv"
    tasks = [(v, spec) for v in seeds for spec in SPECS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        outputs = list(pool.map(roll, tasks))
    rows = []
    for seed in seeds:
        group = [r for r in outputs if r[0] == seed]
        assert len(group) == 3
        _, _, init, applied, planned, _, _ = group[0]
        for v, role, u, x, z, _, stats in group:
            assert all(np.array_equal(a,b) for a,b in zip(init,u))
            assert np.array_equal(applied,x) and np.array_equal(planned,z)
            assert np.isfinite(stats["OOB_pct"])
            rows.append(dict(env_seed=v, role=role, **stats))
        print(seed, "7200 identical applied disturbance rows, identical reset;",
              [(r[1], round(r[-1]["OOB_pct"], 3)) for r in group], flush=True)
        if seed == illustration:
            cols = [f"{r[1]}__{f}" for r in group for f in TRACE]
            values = np.column_stack([np.arange(1,7201)/60, applied, *(r[5] for r in group)])
            np.savetxt(HERE/f"paired_trace_seed{seed}.csv", values, delimiter=",", comments="",
                       header=",".join(["time_h", *EXO, *cols]), fmt="%.8g")
            plot(seed, applied, group)
    with (HERE/metrics_name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, ["env_seed","role",*KPIS])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
