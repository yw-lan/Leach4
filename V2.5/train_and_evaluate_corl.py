"""Main training & asynchronous pure-NumPy closed-loop evaluation pipeline (V3.1).

Features:
    - Hardware guardrails: locks `OMP_NUM_THREADS=4` / `torch.set_num_threads(4)`, checks Windows
      available RAM, and runs pure-NumPy `ProcessPoolExecutor` workers (`closed_loop_eval.py`) that
      NEVER import `torch`.
    - `--parallel-seeds {1,3}`: `3` executes all 3 independent seeds `(0, 1, 2)` simultaneously inside
      a SINGLE GPU process via `torch.baddbmm` (~2.8x faster than sequential, <1.5 GB RAM, <600 MB VRAM).
    - Non-blocking asynchronous evaluation: every `eval_every` steps, exports ~300 KB `.npz` NumPy
      weights and submits 12-episode (`2001-2003 x S1-S4`) tasks to the background worker pool without
      stalling the GPU loop.
    - Checkpointing & `--resume`: full optimizer/network/RNG state every 50k steps + per-seed `final.pt`.
    - One-shot final test table on held-out test seeds `2004-2010 x S1-S4` (28 episodes/model) + `fig8-fig10`.
"""
from __future__ import annotations

import os

# Child workers inherit OPENBLAS_NUM_THREADS=1 so 20-core Windows CPUs don't reserve 640MB/worker!
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
from concurrent.futures import Future, ProcessPoolExecutor
import ctypes
import multiprocessing as mp
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

from closed_loop_eval import (
    CURVE_EVAL_SEEDS,
    FINAL_TEST_SEEDS,
    eval_baseline_worker,
    eval_numpy_policy_episode_worker,
    summarize_episode_records,
)
from config import (
    FINAL_OOD_TEST_SEEDS,
    LeachBenchmarkConfig,
    V2_EVAL_CHECKPOINTS,
    make_v2_config,
)
from corl_algorithms import ALGO_ORDER, V2_ALGO_ORDER, build_trainer
from corl_algorithms.numpy_inference import NumpyOfflinePolicy
from offline_interface import (
    SCENARIO_NAMES,
    StateNormalizer,
    TorchReplayBuffer,
    load_offline_dataset,
    slice_dataset_obs_lags,
)

V2_30K_EVAL_CHECKPOINTS: tuple[int, ...] = (
    0, 250, 500, 1000, 2000, 3500, 5000, 7500, 10000, 12500, 15000, 17500, 20000, 22500, 25000, 27500, 30000,
)

# NOTE: `import torch` is intentionally deferred into `run_corl_pipeline()` so that
# `spawn` worker processes re-importing `__main__` NEVER load PyTorch into memory!


def get_available_ram_gb() -> float:
    if os.name != "nt":
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        kb = float(line.split()[1])
                        return kb / (1024.0 ** 2)
        except OSError:
            pass
        return 16.0

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return float(m.ullAvailPhys) / (1024.0 ** 3)


def _submit_policy_eval_jobs(
    pool: ProcessPoolExecutor | None,
    npz_path: Path,
    cfg: LeachBenchmarkConfig,
    eval_seeds: tuple[int, ...],
    train_seed: int,
    *,
    return_trace_for_seed: int | None = None,
    eval_scenarios: tuple[str, ...] = SCENARIO_NAMES,
) -> list[Future | dict[str, Any]]:
    jobs = []
    for scen in eval_scenarios:
        for es in eval_seeds:
            want_tr = return_trace_for_seed is not None and int(es) == int(return_trace_for_seed)
            payload = (str(npz_path), cfg, scen, int(es), int(train_seed), want_tr)
            if pool is None:
                jobs.append(eval_numpy_policy_episode_worker(payload))
            else:
                jobs.append(pool.submit(eval_numpy_policy_episode_worker, payload))
    return jobs


def _resolve_jobs(jobs: list[Future | dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for j in jobs:
        out.append(j.result() if isinstance(j, Future) else j)
    return out


def plot_learning_curves(
    df_curves: pd.DataFrame,
    baseline_curve_ref: dict[str, float],
    fig_path: Path,
    *,
    baseline_ret_ref: dict[str, float] | None = None,
    dataset_size: int = 115_200,
    batch_size: int = 256,
    duration_hours: int = 48,
    single_generator: bool = False,
    obs_lags: int | None = None,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "WenQuanYi Zen Hei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    algo_colors = {
        "LINEAR_BC": "#bcbd22",
        "BC": "#7f7f7f",
        "BCQ": "#9467bd",
        "LINEAR_TD3_BC": "#17becf",
        "TD3_BC": "#1f77b4",
        "OFFLINE_SAC": "#e377c2",
        "CQL_MILD": "#ffbb78",
        "CQL": "#ff7f0e",
        "CQL_FIXED": "#8c564b",
        "IQL": "#d62728",
    }
    steps_per_epoch = max(1.0, float(dataset_size) / float(batch_size))

    fig, axs = plt.subplots(1, 2, figsize=(15.0, 6.0))
    order_all = (*V2_ALGO_ORDER, "OFFLINE_SAC", "CQL_MILD", "CQL_FIXED")
    present_set = set(df_curves["algo"])
    present_algos = [a for a in order_all if a in present_set] + [a for a in sorted(present_set) if a not in order_all]
    oob_ylab = "验证集真实越界率 OOB (%)" if single_generator else "4:3:2:1 加权真实越界率 OOB (%)"
    ret_ylab = f"{int(duration_hours)}h 累计可观测回报 Obs_Return"
    for col_idx, (metric, ylabel, title) in enumerate(
        [
            ("Weighted4321_OOB_pct", oob_ylab, "A. 离线训练过程闭环 pH 越界率收敛曲线 (越低越好)"),
            ("Obs_Return", ret_ylab, "B. 离线训练过程验证集可观测回报曲线 (零泄漏选模依据)"),
        ]
    ):
        ax = axs[col_idx]
        for algo in present_algos:
            sub = df_curves[df_curves["algo"] == algo]
            if sub.empty:
                continue
            if (sub["step"] > 0).sum() >= 2:
                sub = sub[sub["step"] > 0]
            grp = sub.groupby("step")[metric]
            steps_k = grp.mean().index.to_numpy() / 1000.0
            mean_v = grp.mean().to_numpy()
            std_v = grp.std(ddof=0).fillna(0.0).to_numpy()
            col = algo_colors.get(algo, "k")
            lbl = algo.replace("LINEAR_", "Linear-").replace("_", "+")
            ls = "--" if algo.startswith("LINEAR_") else "-"
            ax.plot(steps_k, mean_v, lw=2.0, ls=ls, color=col, label=f"{lbl}")
            ax.fill_between(steps_k, mean_v - std_v, mean_v + std_v, color=col, alpha=0.14)

        ref_dict = baseline_curve_ref if metric == "Weighted4321_OOB_pct" else (baseline_ret_ref or {})
        if ref_dict:
            if "Manual_5m" in ref_dict:
                ax.axhline(ref_dict["Manual_5m"], color="#555555", ls=":", lw=1.2, label="Manual (5m)")
            if "IndustrialPID_5m" in ref_dict:
                ax.axhline(ref_dict["IndustrialPID_5m"], color="#aec7e8", ls="--", lw=1.2, label="IndPID (5m)")
            if "FeedforwardPID_5m" in ref_dict:
                ff_lbl = "StaticFF+PID (5m)" if duration_hours >= 100 else "FF+PID (5m)"
                ax.axhline(ref_dict["FeedforwardPID_5m"], color="#2ca02c", ls="-.", lw=1.5, label=ff_lbl)
            if "OracleFFPID_5m" in ref_dict:
                ax.axhline(ref_dict["OracleFFPID_5m"], color="#111111", ls=":", lw=1.3, label="Oracle 2D 上界" if duration_hours >= 100 else "Oracle 下界")

        ax.set_xlabel("梯度更新步数 Gradient Steps (×10³)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="best", fontsize=8.0, ncol=2)
        ax.grid(alpha=0.25)

        sec_ax = ax.secondary_xaxis(
            "top",
            functions=(lambda k_st: (k_st * 1000.0) / steps_per_epoch, lambda ep: (ep * steps_per_epoch) / 1000.0),
        )
        sec_ax.set_xlabel("训练轮数 Training Epochs", fontsize=9.0)

    lag_tag = f" | 窗口 L={obs_lags}" if obs_lags is not None else ""
    if single_generator:
        sup_txt = f"五大离线强化学习基线在验证集 (Seeds 2001–2003 × {int(duration_hours)}h{lag_tag}) 上的收敛轨迹"
    else:
        sc_tag = "S3–S4" if ("S1_OOB_pct" in df_curves.columns and df_curves["S1_OOB_pct"].isna().all()) else "S1–S4"
        sup_txt = f"离线强化学习与线性基线在验证集 (Seeds 2001–2003 × {sc_tag}{lag_tag}) 上的前密后疏收敛轨迹"
    fig.suptitle(sup_txt, fontsize=12.6, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)


def plot_final_test_summary(
    df_final_seed_means: pd.DataFrame,
    baseline_test_map: dict[str, dict[str, float]],
    fig_path: Path,
    *,
    single_generator: bool = False,
    obs_lags: int | None = None,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "WenQuanYi Zen Hei",
        "WenQuanYi Micro Hei",
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axs = plt.subplots(1, 2, figsize=(16.0, 5.9), gridspec_kw={"width_ratios": [1.22, 1.33]})

    # Panel A: Weighted 4:3:2:1 OOB comparison across Baselines + Offline RL algos
    ax0 = axs[0]
    labels, means, stds, colors = [], [], [], []
    base_specs = [
        ("Manual_5m", "Manual\n(5m)", "#7f7f7f"),
        ("IndustrialPID_5m", "IndPID\n(5m)", "#aec7e8"),
        ("FeedforwardPID_5m", "StaticFF+PID\n(5m)" if single_generator else "FF+PID\n(5m)", "#2ca02c"),
        ("FeedforwardPID_1m", "FF+PID\n(1m原生)", "#98df8a"),
    ]
    for b_key, b_lbl, b_col in base_specs:
        if b_key in baseline_test_map:
            labels.append(b_lbl)
            means.append(baseline_test_map[b_key]["Weighted4321_OOB_pct"])
            stds.append(0.0)
            colors.append(b_col)

    algo_cols = {
        "LINEAR_BC": "#bcbd22",
        "BC": "#8c564b",
        "BCQ": "#9467bd",
        "LINEAR_TD3_BC": "#17becf",
        "TD3_BC": "#1f77b4",
        "OFFLINE_SAC": "#e377c2",
        "CQL_MILD": "#ffbb78",
        "CQL": "#ff7f0e",
        "CQL_FIXED": "#7f7f7f",
        "IQL": "#d62728",
    }
    order_all = (*V2_ALGO_ORDER, "OFFLINE_SAC", "CQL_MILD", "CQL_FIXED")
    present_set = set(df_final_seed_means["algo"])
    present_algos = [a for a in order_all if a in present_set] + [a for a in sorted(present_set) if a not in order_all]
    for algo in present_algos:
        sub = df_final_seed_means[df_final_seed_means["algo"] == algo]
        if sub.empty:
            continue
        short_lbl = (
            algo.replace("LINEAR_TD3_BC", "Lin\nTD3+BC")
            .replace("LINEAR_BC", "Lin\nBC")
            .replace("OFFLINE_SAC", "Offline\nSAC")
            .replace("CQL_MILD", "CQL\nMild")
            .replace("CQL_FIXED", "CQL\nFixed")
            .replace("_", "+")
        )
        labels.append(short_lbl)
        means.append(float(sub["Weighted4321_OOB_pct"].mean()))
        stds.append(float(sub["Weighted4321_OOB_pct"].std(ddof=0)))
        colors.append(algo_cols.get(algo, "#333333"))

    x = np.arange(len(labels))
    bars = ax0.bar(x, means, yerr=stds, capsize=3, width=0.60, color=colors, alpha=0.88, edgecolor="k", lw=0.55)
    for b_item, m_val, s_val in zip(bars, means, stds):
        ax0.text(b_item.get_x() + b_item.get_width() / 2.0, m_val + s_val + 0.85, f"{m_val:.1f}%", ha="center", fontsize=7.6, fontweight="bold")
    if "OracleFFPID_5m" in baseline_test_map:
        o_val = baseline_test_map["OracleFFPID_5m"]["Weighted4321_OOB_pct"]
        o_lbl = f"Oracle 2D 上界 ({o_val:.2f}%)" if single_generator else f"Oracle 下界 ({o_val:.2f}%)"
        ax0.axhline(o_val, color="#111111", ls=":", lw=1.35, label=o_lbl)
        ax0.legend(loc="upper right", fontsize=8.2)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=7.8)
    ax0.set_ylabel("盲测集真实越界率 OOB (%)" if single_generator else "测试集 4:3:2:1 加权越界率 OOB (%)")
    ax0.set_ylim(0.0, max(means) + 8.5)
    lag_s = f", L={obs_lags}" if obs_lags is not None else ""
    ax0.set_title(
        f"A. 独立盲测集 (Seeds 2004–2010{lag_s}) 闭环越界率总榜 (零泄漏选模)"
        if single_generator
        else "A. 独立终测集 (2004–2010) 加权越界率总榜 (零泄漏选模)",
        fontweight="bold",
    )
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: Breakdown by 2D Mechanistic Regimes (when single_generator) OR S1-S5 Scenarios
    ax1 = axs[1]
    if single_generator:
        active_sc = [
            ("All_OOB_pct", "全周总越界\nAll OOB%"),
            ("IsoShift_OOB_pct", "3#矿等总量切槽\nIsoShift OOB%"),
            ("OAR_below30_pct", "过酸越界\nOAR (<3.0)"),
            ("UAR_above35_pct", "欠酸越界\nUAR (>3.5)"),
        ]
        b_title = "B. 独立盲测集总体 vs 3#焙砂等总量切槽段及过/欠酸分解对比"
    else:
        all_sc_specs = [
            ("S1_OOB_pct", "S1 平稳名义"),
            ("S2_OOB_pct", "S2 换罐阶跃"),
            ("S3_OOB_pct", "S3 多源换批"),
            ("S4_OOB_pct", "S4 复合冲击"),
            ("S5_OOB_pct", "S5 分布外OOD"),
        ]
        active_sc = [
            (k, lbl)
            for k, lbl in all_sc_specs
            if (k in df_final_seed_means.columns and not df_final_seed_means[k].isna().all())
        ]
        b_title = "B. 独立终测集 S1–S4 同分布与 S5 分布外控制对比"
    xs = np.arange(len(active_sc))
    compare_items: list[tuple[str, list[float], str]] = []
    if "Manual_5m" in baseline_test_map:
        compare_items.append(("Manual (5m)", [baseline_test_map["Manual_5m"].get(k, float("nan")) for k, _ in active_sc], "#7f7f7f"))
    if "FeedforwardPID_5m" in baseline_test_map:
        ff_b_lbl = "StaticFF+PID (5m)" if single_generator else "FF+PID (5m)"
        compare_items.append((ff_b_lbl, [baseline_test_map["FeedforwardPID_5m"].get(k, float("nan")) for k, _ in active_sc], "#2ca02c"))
    for algo in present_algos:
        sub = df_final_seed_means[df_final_seed_means["algo"] == algo]
        if not sub.empty:
            compare_items.append(
                (
                    algo.replace("LINEAR_", "Lin-").replace("_", "+"),
                    [float(sub[k].mean()) for k, _ in active_sc],
                    algo_cols.get(algo, "#333333"),
                )
            )

    w = 0.84 / max(1, len(compare_items))
    for idx_c, (lbl, vals, col) in enumerate(compare_items):
        off = (idx_c - 0.5 * (len(compare_items) - 1)) * w
        ax1.bar(xs + off, vals, width=w, color=col, alpha=0.88, edgecolor="k", lw=0.40, label=lbl)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in active_sc])
    ax1.set_ylabel("真实越界率 (%)")
    ax1.set_title(b_title, fontweight="bold")
    ax1.legend(loc="upper right" if single_generator else "upper left", ncol=2, fontsize=7.6)
    ax1.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)


def plot_48h_corl_hero_curves(
    traces: dict[str, list[dict]],
    best_rl_name: str,
    second_rl_name: str | None,
    fig_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "WenQuanYi Zen Hei",
        "WenQuanYi Micro Hei",
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    ref = traces["FeedforwardPID_5m"]
    t_hr = np.array([d["time_hr"] for d in ref])
    is_dual = "fa1_cmd_m3h" in ref[0] and ("m3_meas_th" in ref[0])
    dur_h = int(round(float(max(t_hr))))

    fig, axs = plt.subplots(6, 1, figsize=(14.5, 15.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.55, 1.30, 1.1, 1.1, 1.3]})

    ax0 = axs[0]
    ax0.axhspan(3.0, 3.5, color="#2ca02c", alpha=0.11, label="合格带 [3.0, 3.5]")
    ax0.axhline(3.25, color="k", ls=":", lw=1.0)
    ax0.axhline(3.00, color="#d62728", ls="--", lw=0.95)
    ax0.axhline(3.50, color="#ff7f0e", ls="--", lw=0.95)
    ax0.axhline(3.78, color="#8c564b", ls="-.", lw=0.9, label="物理硬顶 ~3.78")

    ax0.plot(t_hr, [d["pH3_true"] for d in traces["Manual_5m"]], color="#7f7f7f", lw=1.15, alpha=0.78, label="Manual (5 min)")
    ax0.plot(t_hr, [d["pH3_true"] for d in ref], color="#2ca02c", lw=1.75, label="FF+PID (5 min)")
    if second_rl_name and second_rl_name in traces:
        ax0.plot(t_hr, [d["pH3_true"] for d in traces[second_rl_name]], color="#1f77b4", lw=1.65, ls="--", label=f"{second_rl_name.replace('_', '+')} (Offline RL)")
    ax0.plot(t_hr, [d["pH3_true"] for d in traces[best_rl_name]], color="#d62728", lw=2.05, label=f"{best_rl_name.replace('_', '+')} (Offline RL 最优)")
    ax0.set_ylim(2.20, 3.90)
    ax0.set_ylabel("3# 出口真实 pH")
    ax0.set_title(f"株冶中性浸出前三槽级联 {dur_h}h 闭环控制对比 (独立测试种子 Seed 2004, S3 多源慢漂工况)", fontweight="bold")
    ax0.legend(loc="upper right", ncol=3, fontsize=8.4)
    ax0.grid(alpha=0.25)

    ax1 = axs[1]
    if is_dual:
        ax1.plot(t_hr, [d["fa1_cmd_m3h"] for d in ref], color="#2ca02c", lw=1.25, ls="--", alpha=0.75, label="1#废液 Fa1 (FF+PID)")
        ax1.plot(t_hr, [d["fa2_cmd_m3h"] for d in ref], color="#17becf", lw=1.25, ls="--", alpha=0.75, label="2#废液 Fa2 (FF+PID)")
        ax1.plot(t_hr, [d["fa1_cmd_m3h"] for d in traces[best_rl_name]], color="#d62728", lw=1.75, label=f"1#废液 Fa1 ({best_rl_name.replace('_', '+')})")
        ax1.plot(t_hr, [d["fa2_cmd_m3h"] for d in traces[best_rl_name]], color="#9467bd", lw=1.65, label=f"2#废液 Fa2 ({best_rl_name.replace('_', '+')})")
        ax1.set_ylabel("双阀废酸指令 (m³/h)")
        ax1.legend(loc="upper right", ncol=4, fontsize=8.0)
    else:
        ax1.plot(t_hr, [d["fa_cmd_m3h"] for d in traces["Manual_5m"]], color="#7f7f7f", lw=1.1, alpha=0.75, label="Fa_cmd (Manual 5m)")
        ax1.plot(t_hr, [d["fa_cmd_m3h"] for d in ref], color="#2ca02c", lw=1.55, label="Fa_cmd (FF+PID 5m)")
        ax1.plot(t_hr, [d["fa_cmd_m3h"] for d in traces[best_rl_name]], color="#d62728", lw=1.85, label=f"Fa_cmd ({best_rl_name.replace('_', '+')})")
        ax1.set_ylabel("废酸指令 (m³/h)")
        ax1.legend(loc="upper right", ncol=3, fontsize=8.4)
    ax1.grid(alpha=0.25)

    ax2 = axs[2]
    ax2.plot(t_hr, [d["m_tot_true_th"] for d in ref], color="#8c564b", lw=1.7, label="总锌焙砂 M_tot (t/h)")
    ax2.plot(t_hr, [d["m1_meas_th"] for d in ref], color="#d95f02", lw=1.1, label="1# 焙砂实测 M1_meas")
    ax2.plot(t_hr, [d["m2_meas_th"] for d in ref], color="#e7298a", lw=1.1, label="2# 焙砂实测 M2_meas")
    if is_dual:
        ax2.plot(t_hr, [d["m3_meas_th"] for d in ref], color="#66a61e", lw=1.25, label="3# 焙砂实测 M3_meas")
    ax2.set_ylabel("锌焙砂 (t/h)")
    ax2.legend(loc="upper right", ncol=4 if is_dual else 3, fontsize=8.2)
    ax2.grid(alpha=0.25)

    ax3 = axs[3]
    ax3.plot(t_hr, [d["fsup_true_m3h"] for d in ref], color="#08519c", lw=1.6, label="酸浸上清真实流量 Fsup_true")
    ax3.set_ylabel("酸上清 (m³/h)")
    ax3.legend(loc="upper right", fontsize=8.2)
    ax3.grid(alpha=0.25)

    ax4 = axs[4]
    ax4.plot(t_hr, [d["fmix_true_m3h"] for d in ref], color="#cc4c02", lw=1.6, label="混合液真实流量 Fmix_true")
    ax4.set_ylabel("混合液 (m³/h)")
    ax4.legend(loc="upper right", fontsize=8.2)
    ax4.grid(alpha=0.25)

    ax5 = axs[5]
    ax5.plot(t_hr, [d["cf_true_gl"] for d in ref], color="#6a3d9a", lw=1.7, label="隐藏废酸 $\\mathrm{H_2SO_4}$ 浓度 Cf(t) [g/L]")
    ax5.set_ylabel("废酸酸度 (g/L)", color="#6a3d9a")
    ax5_r = ax5.twinx()
    ax5_r.plot(t_hr, [d["c_fe3_3_gl"] for d in ref], color="#2ca02c", lw=1.3, ls="--", label="出口 $\\mathrm{Fe^{3+}}$ (FF+PID)")
    ax5_r.plot(
        t_hr,
        [d["c_fe3_3_gl"] for d in traces[best_rl_name]],
        color="#d62728",
        lw=1.5,
        label=f"出口 $\\mathrm{{Fe^{{3+}}}}$ ({best_rl_name.replace('_', '+')})",
    )
    ax5_r.set_ylabel("溶解 $\\mathrm{Fe^{3+}}$ (g/L)", color="#d62728")
    l1, lb1 = ax5.get_legend_handles_labels()
    l2, lb2 = ax5_r.get_legend_handles_labels()
    ax5.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=3, fontsize=8.0)
    ax5.set_xlabel(f"连续生产时间 Time (hours, {dur_h}h 零停机评估段)")
    ax5.set_xlim(0.0, max(t_hr))
    ax5.grid(alpha=0.25)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)


def run_corl_pipeline(
    *,
    dataset_path: Path,
    out_root: Path,
    algos: list[str] | None = None,
    train_seeds: tuple[int, ...] = (0, 1, 2),
    parallel_seeds: int = 3,
    max_steps: int = 80_000,
    eval_every: int = 10_000,
    eval_checkpoints: tuple[int, ...] | None = None,
    ckpt_every: int = 40_000,
    batch_size: int = 256,
    eval_workers: int = 10,
    version: str = "v2",
    ablation_stage: str = "M5",
    obs_lags: int | None = None,
    single_generator: bool = False,
    eval_ood: bool = True,
    smoke: bool = False,
    resume: bool = False,
    device: str = "cuda",
) -> dict[str, Any]:
    import torch
    from corl_algorithms.common import save_torch_checkpoint
    from corl_algorithms.linear_bc import fit_closed_form_ridge_bc

    torch.set_num_threads(4)

    if smoke:
        train_seeds = (0,)
        parallel_seeds = 1
        max_steps = 2_000
        eval_every = 2_000
        eval_checkpoints = (2_000,)
        ckpt_every = 2_000
        eval_workers = min(4, eval_workers)
        if ablation_stage not in ("V2_1", "V2_1_2D"):
            version = "v1"

    default_algos = list(ALGO_ORDER) if (smoke or single_generator) else list(V2_ALGO_ORDER)
    algo_list = [a.upper().replace("+", "_").replace("-", "_") for a in (algos or default_algos)]
    cfg = make_v2_config(ablation_stage) if version == "v2" else LeachBenchmarkConfig()  # type: ignore[arg-type]
    eff_lags = int(cfg.multi_rate.window_len if obs_lags is None else obs_lags)
    eff_obs_dim = eff_lags * int(cfg.multi_rate.obs_channels)
    ckpt_every = min(int(ckpt_every), max(2_000, int(max_steps) // 3))

    if eval_checkpoints is None:
        if version == "v2":
            if max_steps == 80_000:
                eval_checkpoints = V2_EVAL_CHECKPOINTS
            elif max_steps == 30_000:
                eval_checkpoints = V2_30K_EVAL_CHECKPOINTS
            else:
                # True dense-early ("前密后疏") evaluation schedule scaled cleanly to arbitrary `max_steps`
                early_pts = [0, 250, 500, 1_000, 2_000, 3_500, 5_000, 7_500, 10_000, 15_000, 20_000]
                pts_set = {p for p in early_pts if p <= max_steps}
                step_stride = max(1_000, int(eval_every))
                for p in range(0, max_steps + 1, step_stride):
                    pts_set.add(p)
                pts_set.add(max_steps)
                eval_checkpoints = tuple(sorted(pts_set))
        else:
            pts = list(range(0, max_steps + 1, max(1, eval_every)))
            if pts[-1] != max_steps:
                pts.append(max_steps)
            eval_checkpoints = tuple(pts)
    eval_step_set = set(int(s) for s in eval_checkpoints)

    avail_gb = get_available_ram_gb()
    if avail_gb < 8.0:
        eval_workers = min(eval_workers, 8)
    print(
        f"[Hardware Guardrail] Avail RAM = {avail_gb:.2f} GB | Device = {device} | "
        f"Vectorized seeds/group = {parallel_seeds} | Pure-NumPy eval workers = {eval_workers}",
        flush=True,
    )

    raw_data = load_offline_dataset(
        dataset_path,
        expected_episode_steps=cfg.multi_rate.episode_steps,
        obs_dim=cfg.multi_rate.obs_dim,
        act_dim=cfg.multi_rate.act_dim,
    )
    data = slice_dataset_obs_lags(raw_data, obs_lags=eff_lags, full_window_len=cfg.multi_rate.window_len)
    print(
        f"[Dataset Loaded] N = {data['observations'].shape[0]:,} steps | Stored window = {cfg.multi_rate.window_len}x{cfg.multi_rate.obs_channels} "
        f"-> Policy obs_lags L = {eff_lags} (obs_dim = {eff_obs_dim}D, act_dim = {cfg.multi_rate.act_dim}D)",
        flush=True,
    )
    normalizer = StateNormalizer.fit(data["observations"])
    replay = TorchReplayBuffer(data, normalizer, device=device)

    ckpt_dir = out_root / "checkpoints"
    res_dir = out_root / "results"
    fig_dir = out_root / "figs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    curve_seeds = CURVE_EVAL_SEEDS[:1] if smoke else CURVE_EVAL_SEEDS
    test_seeds = FINAL_TEST_SEEDS[:1] if smoke else FINAL_TEST_SEEDS
    ood_seeds = FINAL_OOD_TEST_SEEDS[:1] if smoke else FINAL_OOD_TEST_SEEDS
    run_ood = bool(eval_ood and version == "v2" and not smoke)
    if single_generator:
        eval_scenarios: tuple[str, ...] = ("S3_multi_ou_drift",)
    elif ablation_stage in ("V2_1", "V2_1_2D"):
        eval_scenarios = ("S3_multi_ou_drift", "S4_compound_stress")
    else:
        eval_scenarios = SCENARIO_NAMES

    curve_rows: list[dict[str, Any]] = []
    curve_csv = res_dir / "corl_learning_curves.csv"
    if resume and curve_csv.exists():
        curve_rows = pd.read_csv(curve_csv).to_dict("records")

    def _dedup_curves_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame()
        df_c = pd.DataFrame(rows)
        df_c = df_c.drop_duplicates(subset=["algo", "train_seed", "step"], keep="last")
        return df_c.sort_values(["algo", "train_seed", "step"]).reset_index(drop=True)

    # CRITICAL on Linux/Colab: force `spawn` so worker processes NEVER inherit `torch` / CUDA context!
    pool_ctx = (
        ProcessPoolExecutor(max_workers=eval_workers, mp_context=mp.get_context("spawn"))
        if eval_workers > 1
        else None
    )
    pending_curve_tasks: list[tuple[str, int, int, list[Future | dict[str, Any]]]] = []

    def _drain_completed_curve_tasks(wait_all: bool = False) -> None:
        nonlocal pending_curve_tasks, curve_rows
        still_pending = []
        updated = False
        for algo_k, t_seed, step_k, job_list in pending_curve_tasks:
            done_now = wait_all or all((not isinstance(j, Future)) or j.done() for j in job_list)
            if done_now:
                recs = _resolve_jobs(job_list)
                agg = summarize_episode_records(recs)
                curve_rows.append({"algo": algo_k, "train_seed": t_seed, "step": step_k, **agg})
                updated = True
            else:
                still_pending.append((algo_k, t_seed, step_k, job_list))
        pending_curve_tasks = still_pending
        if updated and curve_rows:
            df_dedup = _dedup_curves_df(curve_rows)
            curve_rows = df_dedup.to_dict("records")
            df_dedup.to_csv(curve_csv, index=False)

    try:
        # Group seeds by `parallel_seeds` (either [0,1,2] in one batched trainer, or [0], [1], [2])
        seed_groups: list[tuple[int, ...]] = []
        step_sz = max(1, int(parallel_seeds))
        for i in range(0, len(train_seeds), step_sz):
            seed_groups.append(tuple(train_seeds[i : i + step_sz]))

        for algo in algo_list:
            for s_group in seed_groups:
                final_paths = [ckpt_dir / algo / f"seed{s}" / "final.pt" for s in s_group]
                final_npz_paths = [ckpt_dir / algo / f"seed{s}" / "final_numpy.npz" for s in s_group]
                if resume and all(p.exists() for p in final_paths) and all(p.exists() for p in final_npz_paths):
                    existing_pairs = {(str(r["algo"]), int(r["train_seed"]), int(r["step"])) for r in curve_rows}
                    backfilled = 0
                    for s_val in s_group:
                        for st_k in sorted(eval_step_set):
                            if (algo, int(s_val), int(st_k)) in existing_pairs:
                                continue
                            cand_npz = ckpt_dir / algo / f"seed{s_val}" / f"step_{st_k}_numpy.npz"
                            if not cand_npz.exists() and st_k == max_steps:
                                cand_npz = ckpt_dir / algo / f"seed{s_val}" / "final_numpy.npz"
                            if cand_npz.exists():
                                jobs = _submit_policy_eval_jobs(pool_ctx, cand_npz, cfg, curve_seeds, s_val, eval_scenarios=eval_scenarios)
                                pending_curve_tasks.append((algo, s_val, int(st_k), jobs))
                                backfilled += 1
                    msg_bf = f" (backfilling {backfilled} missing curve checkpoints)" if backfilled > 0 else ""
                    print(f"[{algo} seeds={s_group}] Already completed (`final.pt` & `final_numpy.npz` found), skipping{msg_bf}.", flush=True)
                    continue

                trainer = build_trainer(
                    algo,
                    obs_dim=eff_obs_dim,
                    act_dim=cfg.multi_rate.act_dim,
                    seeds=s_group,
                    normalizer=normalizer,
                    device=device,
                    gamma=cfg.multi_rate.gamma,
                    max_steps=max_steps,
                )

                group_tag = "_".join(str(s) for s in s_group)
                resume_ckpt = ckpt_dir / algo / f"group_{group_tag}_latest.pt"
                start_step = 0
                if resume and resume_ckpt.exists():
                    st = torch.load(resume_ckpt, map_location=device, weights_only=False)
                    trainer.load_state_dict(st["trainer"])
                    start_step = int(st["step"])
                    print(f"[{algo} seeds={s_group}] Resumed from step {start_step:,}.", flush=True)

                gen = torch.Generator(device=device)
                gen.manual_seed(100003 + sum(s_group) * 97 + start_step)

                # Step 0 initial curve evaluation
                if start_step == 0 and (0 in eval_step_set) and not smoke:
                    for idx_s, s_val in enumerate(s_group):
                        npz_p = ckpt_dir / algo / f"seed{s_val}" / "step_0_numpy.npz"
                        trainer.export_numpy_policy(idx_s).save_npz(npz_p)
                        jobs = _submit_policy_eval_jobs(pool_ctx, npz_p, cfg, curve_seeds, s_val, eval_scenarios=eval_scenarios)
                        pending_curve_tasks.append((algo, s_val, 0, jobs))

                t_algo0 = time.perf_counter()
                last_metrics: dict[str, float] = {}
                for step in range(start_step + 1, max_steps + 1):
                    batch = replay.sample_multi_seed(len(s_group), batch_size, generator=gen)
                    last_metrics = trainer.train_step(batch)

                    if (step in eval_step_set) or step == max_steps:
                        _drain_completed_curve_tasks(wait_all=False)
                        for idx_s, s_val in enumerate(s_group):
                            npz_p = ckpt_dir / algo / f"seed{s_val}" / f"step_{step}_numpy.npz"
                            trainer.export_numpy_policy(idx_s).save_npz(npz_p)
                            jobs = _submit_policy_eval_jobs(pool_ctx, npz_p, cfg, curve_seeds, s_val, eval_scenarios=eval_scenarios)
                            pending_curve_tasks.append((algo, s_val, step, jobs))

                        elapsed = time.perf_counter() - t_algo0
                        ms_per_step = 1000.0 * elapsed / max(1, step - start_step)
                        print(
                            f"[{algo:13s} seeds={list(s_group)} | step {step:6d}/{max_steps}] "
                            f"{ms_per_step:5.2f} ms/step | metrics={ {k: round(v, 3) for k, v in last_metrics.items()} }",
                            flush=True,
                        )

                    if step % ckpt_every == 0 or step == max_steps:
                        save_torch_checkpoint(
                            resume_ckpt,
                            {"step": step, "trainer": trainer.state_dict()},
                        )

                # Persist standalone per-seed `final_numpy.npz` first, then `final.pt` as completion marker
                for idx_s, s_val in enumerate(s_group):
                    fin_npz = ckpt_dir / algo / f"seed{s_val}" / "final_numpy.npz"
                    trainer.export_numpy_policy(idx_s).save_npz(fin_npz)
                    fin_pt = ckpt_dir / algo / f"seed{s_val}" / "final.pt"
                    save_torch_checkpoint(fin_pt, trainer.export_single_seed_state(idx_s, max_steps))

                del trainer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Wait for all asynchronous curve evaluations to finish
        _drain_completed_curve_tasks(wait_all=True)
        df_curves_done = _dedup_curves_df(curve_rows)

        # --- One-Shot Final Evaluation on Held-Out Test Seeds (2004-2010) ---
        ood_msg = f" & OOD S5 {list(ood_seeds)}" if run_ood else " (Single Unified Generator, no OOD)"
        print(f"Running final test evaluation on unseen seeds {list(test_seeds)} x {list(eval_scenarios)}{ood_msg}...", flush=True)
        base_ctrls = [
            "OracleFFPID_5m",
            "Manual_5m",
            "IndustrialPID_5m",
            "FeedforwardPID_5m",
        ]
        if not single_generator:
            base_ctrls.append("FeedforwardPID_1m")
        if version == "v1":
            base_ctrls.extend(["Behav_manual", "Behav_ff_conservative", "Behav_ff_medium", "Behav_ff_aggressive"])

        base_test_payloads = [
            (cfg, c_kind, scen, es, (scen == "S3_multi_ou_drift" and es == test_seeds[0] and c_kind in ("Manual_5m", "FeedforwardPID_5m")))
            for c_kind in base_ctrls
            for scen in eval_scenarios
            for es in test_seeds
        ]
        if run_ood:
            base_test_payloads.extend(
                [(cfg, c_kind, "S5_ood_combined", osd, False) for c_kind in base_ctrls for osd in ood_seeds]
            )
        base_test_recs = (
            [eval_baseline_worker(p) for p in base_test_payloads]
            if pool_ctx is None
            else list(pool_ctx.map(eval_baseline_worker, base_test_payloads))
        )

        hero_traces: dict[str, list[dict]] = {}
        for r in base_test_recs:
            if "diagnostics" in r:
                hero_traces[r["controller"]] = r.pop("diagnostics")

        baseline_test_map: dict[str, dict[str, float]] = {}
        for c_kind in base_ctrls:
            sub_id = [r for r in base_test_recs if r["controller"] == c_kind and r["scenario"] in eval_scenarios]
            agg_b = summarize_episode_records(sub_id)
            sub_s5 = [r for r in base_test_recs if r["controller"] == c_kind and r["scenario"] == "S5_ood_combined"]
            if sub_s5:
                agg_b["S5_OOB_pct"] = float(np.mean([r["OOB_pct"] for r in sub_s5]))
            baseline_test_map[c_kind] = agg_b

        # Also evaluate closed-form Gauss-Newton Ridge Linear-BC when linear baselines are included
        if version == "v2" and not smoke and any(a.startswith("LINEAR_") for a in algo_list):
            ridge_pol = fit_closed_form_ridge_bc(data["observations"], data["actions"], normalizer, l2_coef=1e-3)
            ridge_npz = ckpt_dir / "LINEAR_BC_RIDGE" / "closed_form_numpy.npz"
            ridge_pol.save_npz(ridge_npz)
            r_jobs = _submit_policy_eval_jobs(pool_ctx, ridge_npz, cfg, test_seeds, 0, eval_scenarios=eval_scenarios)
            r_id_recs = _resolve_jobs(r_jobs)
            agg_rg = summarize_episode_records(r_id_recs)
            if run_ood:
                r_ood_jobs = [
                    (
                        eval_numpy_policy_episode_worker((str(ridge_npz), cfg, "S5_ood_combined", int(osd), 0, False))
                        if pool_ctx is None
                        else pool_ctx.submit(eval_numpy_policy_episode_worker, (str(ridge_npz), cfg, "S5_ood_combined", int(osd), 0, False))
                    )
                    for osd in ood_seeds
                ]
                r_s5_recs = _resolve_jobs(r_ood_jobs)
                agg_rg["S5_OOB_pct"] = float(np.mean([r["OOB_pct"] for r in r_s5_recs]))
            baseline_test_map["Linear_BC_ClosedForm"] = agg_rg

        # Curve-seed reference lines for fig8
        ref_kinds = ("OracleFFPID_5m", "Manual_5m", "IndustrialPID_5m", "FeedforwardPID_5m")
        curve_ref_payloads = [
            (cfg, c_kind, scen, cs, False)
            for c_kind in ref_kinds
            for scen in eval_scenarios
            for cs in curve_seeds
        ]
        curve_ref_recs = (
            [eval_baseline_worker(p) for p in curve_ref_payloads]
            if pool_ctx is None
            else list(pool_ctx.map(eval_baseline_worker, curve_ref_payloads))
        )
        baseline_curve_summaries = {
            c_kind: summarize_episode_records([r for r in curve_ref_recs if r["controller"] == c_kind])
            for c_kind in ref_kinds
        }
        baseline_curve_ref = {
            c_kind: baseline_curve_summaries[c_kind]["Weighted4321_OOB_pct"]
            for c_kind in ref_kinds
        }
        baseline_curve_ret_ref = {
            c_kind: baseline_curve_summaries[c_kind]["Obs_Return"]
            for c_kind in ref_kinds
        }

        # Dual-track model evaluation: (1) Fixed endpoint `final_numpy.npz` and (2) Best validation `Obs_Return`
        rl_test_ep_rows: list[dict[str, Any]] = []
        rl_seed_final_rows: list[dict[str, Any]] = []
        rl_seed_best_rows: list[dict[str, Any]] = []

        for algo in algo_list:
            for s_val in train_seeds:
                fin_npz = ckpt_dir / algo / f"seed{s_val}" / "final_numpy.npz"
                if not fin_npz.exists():
                    continue

                # Track 1: Fixed endpoint
                jobs_fin = _submit_policy_eval_jobs(pool_ctx, fin_npz, cfg, test_seeds, s_val, eval_scenarios=eval_scenarios)
                jobs_fin_s5 = (
                    [
                        (
                            eval_numpy_policy_episode_worker((str(fin_npz), cfg, "S5_ood_combined", int(osd), int(s_val), False))
                            if pool_ctx is None
                            else pool_ctx.submit(eval_numpy_policy_episode_worker, (str(fin_npz), cfg, "S5_ood_combined", int(osd), int(s_val), False))
                        )
                        for osd in ood_seeds
                    ]
                    if run_ood
                    else []
                )
                recs_fin = _resolve_jobs(jobs_fin)
                recs_fin_s5 = _resolve_jobs(jobs_fin_s5) if jobs_fin_s5 else []
                agg_fin = summarize_episode_records(recs_fin)
                if recs_fin_s5:
                    agg_fin["S5_OOB_pct"] = float(np.mean([r["OOB_pct"] for r in recs_fin_s5]))
                rl_seed_final_rows.append({"algo": algo, "train_seed": s_val, "selected_step": max_steps, "track": "final", **agg_fin})

                # Track 2: Zero-leakage validation selection by maximum `Obs_Return` on curve_seeds (2001-2003)
                best_step = max_steps
                best_npz = fin_npz
                if not df_curves_done.empty:
                    sub_c = df_curves_done[(df_curves_done["algo"] == algo) & (df_curves_done["train_seed"] == s_val)]
                    if not sub_c.empty:
                        best_idx = int(sub_c["Obs_Return"].idxmax())
                        cand_step = int(df_curves_done.loc[best_idx, "step"])
                        cand_p = ckpt_dir / algo / f"seed{s_val}" / f"step_{cand_step}_numpy.npz"
                        if cand_p.exists():
                            best_step = cand_step
                            best_npz = cand_p
                            shutil.copyfile(cand_p, ckpt_dir / algo / f"seed{s_val}" / "best_obs_numpy.npz")

                trace_seed = test_seeds[0] if s_val == train_seeds[0] else None
                if best_npz == fin_npz and trace_seed is None:
                    recs_best = copy.deepcopy(recs_fin)
                    recs_best_s5 = copy.deepcopy(recs_fin_s5)
                else:
                    jobs_best = _submit_policy_eval_jobs(pool_ctx, best_npz, cfg, test_seeds, s_val, return_trace_for_seed=trace_seed, eval_scenarios=eval_scenarios)
                    jobs_best_s5 = (
                        [
                            (
                                eval_numpy_policy_episode_worker((str(best_npz), cfg, "S5_ood_combined", int(osd), int(s_val), False))
                                if pool_ctx is None
                                else pool_ctx.submit(eval_numpy_policy_episode_worker, (str(best_npz), cfg, "S5_ood_combined", int(osd), int(s_val), False))
                            )
                            for osd in ood_seeds
                        ]
                        if run_ood
                        else []
                    )
                    recs_best = _resolve_jobs(jobs_best)
                    recs_best_s5 = _resolve_jobs(jobs_best_s5) if jobs_best_s5 else []
                    for r in recs_best:
                        if "diagnostics" in r:
                            if r["scenario"] == "S3_multi_ou_drift":
                                hero_traces[algo] = r.pop("diagnostics")
                            else:
                                r.pop("diagnostics")

                rl_test_ep_rows.extend([{**r, "track": "best_obs", "selected_step": best_step} for r in recs_best])
                agg_best = summarize_episode_records(recs_best)
                if recs_best_s5:
                    agg_best["S5_OOB_pct"] = float(np.mean([r["OOB_pct"] for r in recs_best_s5]))
                rl_seed_best_rows.append({"algo": algo, "train_seed": s_val, "selected_step": best_step, "track": "best_obs", **agg_best})

    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    df_curves = _dedup_curves_df(curve_rows)
    df_rl_eps = pd.DataFrame(rl_test_ep_rows)
    df_rl_seeds = pd.DataFrame(rl_seed_best_rows)
    df_rl_seeds_final = pd.DataFrame(rl_seed_final_rows)

    df_curves.to_csv(curve_csv, index=False)
    df_rl_eps.to_csv(res_dir / "corl_final_test_episodes.csv", index=False)
    pd.concat([df_rl_seeds, df_rl_seeds_final], ignore_index=True).to_csv(
        res_dir / "corl_final_seed_summaries.csv", index=False
    )

    # Normalized score:
    # - In V2_1_2D (where FeedforwardPID_5m is StaticFF+PID ~29% and OracleFFPID_5m is 2D cascade ~0.9%):
    #   0 = FeedforwardPID_5m (plant static FF+PID baseline), 100 = OracleFFPID_5m (2D cascade upper bound).
    # - Legacy M0-V2: 0 = Manual_5m, 100 = FeedforwardPID_5m.
    oob_man5 = baseline_test_map["Manual_5m"]["Weighted4321_OOB_pct"]
    oob_ff5 = baseline_test_map["FeedforwardPID_5m"]["Weighted4321_OOB_pct"]
    if ablation_stage == "V2_1_2D" and "OracleFFPID_5m" in baseline_test_map:
        oob_ref0 = oob_ff5
        oob_ref100 = baseline_test_map["OracleFFPID_5m"]["Weighted4321_OOB_pct"]
    else:
        oob_ref0 = oob_man5
        oob_ref100 = oob_ff5
    denom = max(1e-6, oob_ref0 - oob_ref100)

    summary_table_rows: list[dict[str, Any]] = []
    for c_kind, agg in baseline_test_map.items():
        score = 100.0 * (oob_ref0 - agg["Weighted4321_OOB_pct"]) / denom
        summary_table_rows.append(
            {
                "method": c_kind,
                "track": "baseline",
                "Weighted4321_OOB_mean": round(agg["Weighted4321_OOB_pct"], 2),
                "Weighted4321_OOB_std": 0.0,
                "S1_OOB_mean": round(agg["S1_OOB_pct"], 2),
                "S2_OOB_mean": round(agg["S2_OOB_pct"], 2),
                "S3_OOB_mean": round(agg["S3_OOB_pct"], 2),
                "S4_OOB_mean": round(agg["S4_OOB_pct"], 2),
                "S5_OOD_OOB_mean": round(agg.get("S5_OOB_pct", float("nan")), 2),
                "IsoShift_OOB_mean": round(agg.get("IsoShift_OOB_pct", 0.0), 2),
                "OAR_below30_mean": round(agg.get("OAR_below30_pct", 0.0), 2),
                "UAR_above35_mean": round(agg.get("UAR_above35_pct", 0.0), 2),
                "Sludge1_pct_mean": round(agg.get("Sludge1_pct", 0.0), 2),
                "Fa1_Share_mean": round(100.0 * agg.get("Fa1_Share_mean", 0.75), 1),
                "Fa2_Zero_pct_mean": round(agg.get("Fa2_Zero_pct", 0.0), 1),
                "RMSE_325_mean": round(agg["RMSE_325"], 3),
                "Mean_step_dFa_cmd": round(agg["Mean_step_dFa_cmd"], 2),
                "P95_Fe3_gl": round(agg["P95_Fe3_gl"], 3),
                "Mean_ZnEff_pct": round(agg["Mean_ZnEff_pct"], 2),
                "Obs_Return_mean": round(agg["Obs_Return"], 1),
                "Norm_Score": round(score, 1),
            }
        )

    best_rl = algo_list[0]
    second_rl = None
    rl_ranking: list[tuple[float, str]] = []

    for track_lbl, df_src in (("best_Obs_Return", df_rl_seeds), (f"final_{max_steps//1000}k", df_rl_seeds_final)):
        for algo in algo_list:
            sub = df_src[df_src["algo"] == algo]
            if sub.empty:
                continue
            w_mean = float(sub["Weighted4321_OOB_pct"].mean())
            w_std = float(sub["Weighted4321_OOB_pct"].std(ddof=0))
            if track_lbl == "best_Obs_Return":
                rl_ranking.append((w_mean, algo))
            score = 100.0 * (oob_ref0 - w_mean) / denom
            s5_val = float(sub["S5_OOB_pct"].mean()) if "S5_OOB_pct" in sub.columns else float("nan")
            summary_table_rows.append(
                {
                    "method": algo,
                    "track": track_lbl,
                    "Weighted4321_OOB_mean": round(w_mean, 2),
                    "Weighted4321_OOB_std": round(w_std, 2),
                    "S1_OOB_mean": round(float(sub["S1_OOB_pct"].mean()), 2),
                    "S2_OOB_mean": round(float(sub["S2_OOB_pct"].mean()), 2),
                    "S3_OOB_mean": round(float(sub["S3_OOB_pct"].mean()), 2),
                    "S4_OOB_mean": round(float(sub["S4_OOB_pct"].mean()), 2),
                    "S5_OOD_OOB_mean": round(s5_val, 2),
                    "IsoShift_OOB_mean": round(float(sub["IsoShift_OOB_pct"].mean()), 2) if "IsoShift_OOB_pct" in sub.columns else 0.0,
                    "OAR_below30_mean": round(float(sub["OAR_below30_pct"].mean()), 2) if "OAR_below30_pct" in sub.columns else 0.0,
                    "UAR_above35_mean": round(float(sub["UAR_above35_pct"].mean()), 2) if "UAR_above35_pct" in sub.columns else 0.0,
                    "Sludge1_pct_mean": round(float(sub["Sludge1_pct"].mean()), 2) if "Sludge1_pct" in sub.columns else 0.0,
                    "Fa1_Share_mean": round(100.0 * float(sub["Fa1_Share_mean"].mean()), 1) if "Fa1_Share_mean" in sub.columns else 75.0,
                    "Fa2_Zero_pct_mean": round(float(sub["Fa2_Zero_pct"].mean()), 1) if "Fa2_Zero_pct" in sub.columns else 0.0,
                    "RMSE_325_mean": round(float(sub["RMSE_325"].mean()), 3),
                    "Mean_step_dFa_cmd": round(float(sub["Mean_step_dFa_cmd"].mean()), 2),
                    "P95_Fe3_gl": round(float(sub["P95_Fe3_gl"].mean()), 3),
                    "Mean_ZnEff_pct": round(float(sub["Mean_ZnEff_pct"].mean()), 2),
                    "Obs_Return_mean": round(float(sub["Obs_Return"].mean()), 1),
                    "Norm_Score": round(score, 1),
                }
            )

    rl_ranking.sort(key=lambda t: t[0])
    if rl_ranking:
        best_rl = rl_ranking[0][1]
    if len(rl_ranking) > 1:
        second_rl = rl_ranking[1][1]

    df_summary = pd.DataFrame(summary_table_rows)
    df_summary.to_csv(res_dir / "corl_benchmark_summary.csv", index=False)

    # Compute validation selection alignment correlation & MLP nonlinearity fraction (1 - R^2)
    extra_diag_lines: list[str] = []
    if not df_curves.empty and len(df_curves) > 3:
        r_val = float(np.corrcoef(df_curves["Obs_Return"].to_numpy(), df_curves["Weighted4321_OOB_pct"].to_numpy())[0, 1])
        extra_diag_lines.append(
            f"  * 零真值泄漏选模一致性：验证集 (2001-2003) 跨检查点 Corr(Obs_Return, True_W4321_OOB) = {r_val:.4f} (n={len(df_curves)})"
        )
    td3_best_p = ckpt_dir / "TD3_BC" / f"seed{train_seeds[0]}" / "best_obs_numpy.npz"
    if td3_best_p.exists():
        pol_mlp = NumpyOfflinePolicy.load_npz(td3_best_p)
        sub_obs = data["observations"][::8]
        a_mlp = pol_mlp.act_batch(sub_obs).astype(np.float64)
        pol_lin_proj = fit_closed_form_ridge_bc(sub_obs, a_mlp, normalizer, l2_coef=1e-4)
        a_lin_proj = pol_lin_proj.act_batch(sub_obs).astype(np.float64)
        ss_res = float(np.sum((a_mlp - a_lin_proj) ** 2))
        ss_tot = float(np.sum((a_mlp - a_mlp.mean(axis=0, keepdims=True)) ** 2))
        r2_proj = 1.0 - ss_res / max(1e-12, ss_tot)
        extra_diag_lines.append(
            f"  * 非线性收益诊断：最优 MLP-TD3+BC 策略动作 ({cfg.multi_rate.act_dim}D) 的线性可解释度 R^2 = {r2_proj:.4f} (非线性残差占比 1-R^2 = {100.0*(1.0-r2_proj):.2f}%)"
        )

    dur_h = int(round(cfg.duration_hours))
    test_hdr = (
        f"  * 独立盲测集：同分布全新车间轨迹 Seeds {list(test_seeds)} × {dur_h}h ({len(test_seeds)} 周) | 策略状态窗口 L = {eff_lags} ({eff_obs_dim}D -> {cfg.multi_rate.act_dim}D)。"
        if single_generator
        else f"  * 独立终测集：同分布 Seeds {list(test_seeds)} × {list(eval_scenarios)} + 分布外泛化 Seeds {list(ood_seeds) if run_ood else []}。"
    )
    report_txt = [
        "==========================================================================================================",
        f"  株冶湿法炼锌前三槽级联 — 离线强化学习基准主对比报告 ({version.upper()}:{ablation_stage} Dual-Track Protocol)",
        "  * 训练奖励与验证选模仅使用可观测 pH3_meas 与双阀指令 (零真值泄漏)；闭环考核统一使用 1 min 真实 pH3_true 结算。",
        f"  * 双轨汇报：best_Obs_Return (验证集 2001-2003 最高可观测回报检查点) 与 final_{max_steps//1000}k (固定终点权重)。",
        test_hdr,
        *extra_diag_lines,
        "==========================================================================================================",
        df_summary.to_string(index=False),
        "",
    ]
    (res_dir / "corl_benchmark_report.txt").write_text("\n".join(report_txt), encoding="utf-8")

    if not df_curves.empty:
        plot_learning_curves(
            df_curves,
            baseline_curve_ref,
            fig_dir / "fig8_corl_learning_curves.png",
            baseline_ret_ref=baseline_curve_ret_ref,
            dataset_size=int(data["observations"].shape[0]),
            batch_size=batch_size,
            duration_hours=dur_h,
            single_generator=single_generator,
            obs_lags=eff_lags,
        )
    if not df_rl_seeds.empty:
        plot_final_test_summary(
            df_rl_seeds,
            baseline_test_map,
            fig_dir / "fig9_corl_vs_pid_summary.png",
            single_generator=single_generator,
            obs_lags=eff_lags,
        )
    if best_rl in hero_traces and "Manual_5m" in hero_traces and "FeedforwardPID_5m" in hero_traces:
        hero_fn = f"fig10_{dur_h}h_corl_control_curves.png"
        plot_48h_corl_hero_curves(hero_traces, best_rl, second_rl, fig_dir / hero_fn)

    return {
        "summary_df": df_summary,
        "curves_df": df_curves,
        "report_path": res_dir / "corl_benchmark_report.txt",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None, help="Output root directory (default: stage-specific)")
    parser.add_argument("--version", choices=["v1", "v2"], default="v2")
    parser.add_argument(
        "--stage",
        choices=["M5", "M6", "V2_1", "V2_1_2D"],
        default="V2_1_2D",
        help="Ablation stage (M5, M6, V2_1, or V2_1_2D)",
    )
    parser.add_argument("--obs-lags", type=int, default=None, help="Policy observation window length L in [1..20] (e.g. 1 -> 8D)")
    parser.add_argument("--single-generator", action="store_true", help="Evaluate strictly on the unified workshop generator")
    parser.add_argument("--no-ood", action="store_true", help="Skip S5 OOD stress evaluation to focus on main ID track")
    parser.add_argument("--algos", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--parallel-seeds", type=int, choices=[1, 3], default=3)
    parser.add_argument("--max-steps", type=int, default=80_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--eval-workers", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    if args.dataset is None:
        default_ds = (
            "datasets/v2_1_2d/zhuye_v21_2d_mixed.npz"
            if args.stage == "V2_1_2D"
            else "datasets/zhuye_v21_mixed.npz"
        )
        ds_path = root / default_ds
    else:
        ds_path = Path(args.dataset) if Path(args.dataset).is_absolute() else (root / args.dataset)

    if args.out_dir is None:
        out_root = (root / "runs_v21_2d") if args.stage == "V2_1_2D" else root
    else:
        out_root = Path(args.out_dir)
    res = run_corl_pipeline(
        dataset_path=ds_path,
        out_root=out_root,
        algos=args.algos,
        train_seeds=tuple(args.seeds),
        parallel_seeds=args.parallel_seeds,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        eval_workers=args.eval_workers,
        version=args.version,
        ablation_stage=args.stage,
        obs_lags=args.obs_lags,
        single_generator=args.single_generator,
        eval_ood=(not args.no_ood),
        smoke=args.smoke,
        resume=args.resume,
    )
    print(res["report_path"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
