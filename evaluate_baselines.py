"""48-hour multi-scenario evaluation and full process curve plotting suite.

Evaluates the four basic control methods across S1-S4 (48h continuous non-shutdown operation):
    1. ManualOperatorController   (人工周期巡检经验调酸)
    2. NaivePIDController         (教科书纯反馈 PID)
    3. IndustrialPIDController    (纯反馈抗饱和慢加快减工业 PID)
    4. FeedforwardPIDController   (7信号分槽动态前馈 + 工业 PID)

Generates comprehensive time-series curve plots of:
    - 3# outlet pH (true & measured) and 1# / 2# / 3# cascade pH profiles
    - Total & per-tank spent acid flows (Fa_true, Fa1_meas, Fa2_meas, split ratio)
    - Total & per-tank zinc calcine feeds (M_tot, M1_meas, M2_meas)
    - Acid-leach supernatant flow (Fsup_true, Fsup_meas)
    - Mixed liquor flow (Fmix_true, Fmix_meas)
    - Hidden acid concentration / soluble-Zn grade drifts and 3# outlet Fe3+ impurity
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baseline_controllers import (
    FeedforwardPIDController,
    IndustrialPIDController,
    ManualOperatorController,
    NaivePIDController,
)
from config import LeachBenchmarkConfig, PlantConfig, ScenarioName
from industrial_env import ZhuyeNeutralLeachEnv
from leach_plant import ZhuyeThreeTankPlant, solve_tank_ph

SCENARIO_ORDER: list[ScenarioName] = [
    "S1_stationary_grade",
    "S2_acid_tank_switch",
    "S3_multi_ou_drift",
    "S4_compound_stress",
]

SCENARIO_TITLES: dict[str, str] = {
    "S1_stationary_grade": "S1: 名义酸浓品位 + 班次流量波动",
    "S2_acid_tank_switch": "S2: 废酸储槽换罐阶跃漂移",
    "S3_multi_ou_drift": "S3: 多源隐变量连续慢漂 (日常工况)",
    "S4_compound_stress": "S4: 换罐跳变 + 多源慢漂 + 反相冲击",
}

CONTROLLER_SPECS: list[tuple[str, str, str]] = [
    ("Manual", "人工经验巡检 (Manual)", "#7f7f7f"),
    ("NaivePID", "教科书纯反馈 PID (Naive PID)", "#d62728"),
    ("IndustrialPID", "纯反馈工业 PID (Ind. PID)", "#1f77b4"),
    ("FeedforwardPID", "分槽前馈+工业 PID (FF+PID)", "#2ca02c"),
]


def configure_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def build_controller(kind: str, cfg: LeachBenchmarkConfig):
    if kind == "Manual":
        return ManualOperatorController(cfg)
    if kind == "NaivePID":
        return NaivePIDController(cfg)
    if kind == "IndustrialPID":
        return IndustrialPIDController(cfg)
    if kind == "FeedforwardPID":
        return FeedforwardPIDController(cfg, style="medium", exploration=False)
    raise ValueError(f"Unknown controller kind: {kind}")


def compute_episode_metrics(diag: list[dict]) -> dict[str, float]:
    ph3 = np.array([d["pH3_true"] for d in diag], dtype=np.float64)
    ph3_m = np.array([d["pH3_meas"] for d in diag], dtype=np.float64)
    dfa = np.array([d["delta_fa_m3h"] for d in diag], dtype=np.float64)
    fa = np.array([d["fa_true_m3h"] for d in diag], dtype=np.float64)
    fe3 = np.array([d["c_fe3_3_gl"] for d in diag], dtype=np.float64)
    eta_zn = np.array([d["zn_leach_eff_pct"] for d in diag], dtype=np.float64)
    rew = np.array([d["reward"] for d in diag], dtype=np.float64)

    in_band = (ph3 >= 3.0) & (ph3 <= 3.5)
    tight_band = (ph3 >= 3.15) & (ph3 <= 3.35)
    over_acid = ph3 < 3.0
    severe_over = ph3 < 2.85
    under_acid = ph3 > 3.5

    in_band_meas = (ph3_m >= 3.0) & (ph3_m <= 3.5)

    return {
        "OOB_true_pct": float(100.0 * np.mean(~in_band)),
        "IBR_30_35_pct": float(100.0 * np.mean(in_band)),
        "IBR_315_335_pct": float(100.0 * np.mean(tight_band)),
        "OAR_below30_pct": float(100.0 * np.mean(over_acid)),
        "Severe_OAR_below285_pct": float(100.0 * np.mean(severe_over)),
        "UAR_above35_pct": float(100.0 * np.mean(under_acid)),
        "OOB_meas_pct": float(100.0 * np.mean(~in_band_meas)),
        "RMSE_325": float(np.sqrt(np.mean((ph3 - 3.25) ** 2))),
        "Mean_dFa_m3h": float(np.mean(dfa)),
        "Mean_Fa_m3h": float(np.mean(fa)),
        "Mean_Fe3_gl": float(np.mean(fe3)),
        "P95_Fe3_gl": float(np.percentile(fe3, 95.0)),
        "Mean_ZnEff_pct": float(np.mean(eta_zn)),
        "Return": float(np.sum(rew)),
    }


def run_episode(cfg: LeachBenchmarkConfig, ctrl_kind: str, seed: int) -> tuple[list[dict], dict[str, float]]:
    env = ZhuyeNeutralLeachEnv(cfg)
    obs, _ = env.reset(seed=seed)
    ctrl = build_controller(ctrl_kind, cfg)
    ctrl.reset(seed=seed + 17)

    while True:
        u_cmd = ctrl.act(obs)
        obs, _, term, trunc, _ = env.step(u_cmd)
        if term or trunc:
            break
    diag = env.get_diagnostics()
    return diag, compute_episode_metrics(diag)


def plot_48h_full_process_curves(
    traces_by_ctrl: dict[str, list[dict]],
    scenario_key: str,
    fig_path: Path,
) -> None:
    """Master 6-panel 48h curve plot: pH3, Spent Acid (Fa/Fa1/Fa2), Calcine (M/M1/M2), Fsup, Fmix, Hidden Cf & Fe3+."""
    fig, axs = plt.subplots(
        6,
        1,
        figsize=(14.5, 16.0),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.55, 1.35, 1.15, 1.15, 1.30]},
    )

    ref_diag = traces_by_ctrl["FeedforwardPID"]
    t_hr = np.array([d["time_hr"] for d in ref_diag])

    # --- Panel 1: 3# Outlet pH Control Comparison ---
    ax0 = axs[0]
    ax0.axhspan(3.0, 3.5, color="#2ca02c", alpha=0.11, label="目标合格区间 [3.0, 3.5]")
    ax0.axhspan(2.0, 3.0, color="#d62728", alpha=0.05)
    ax0.axhline(3.25, color="k", ls=":", lw=1.1, label="设定点 pH = 3.25")
    ax0.axhline(3.00, color="#d62728", ls="--", lw=1.0, label="过酸红线 3.0 (防铁溶出)")
    ax0.axhline(3.50, color="#ff7f0e", ls="--", lw=1.0, label="欠酸上限 3.5")

    for kind, label, color in CONTROLLER_SPECS:
        d_list = traces_by_ctrl[kind]
        ls = "--" if kind == "NaivePID" else "-"
        lw = 2.0 if kind == "FeedforwardPID" else (1.55 if kind == "IndustrialPID" else 1.25)
        alpha = 0.78 if kind in ("Manual", "NaivePID") else 0.95
        ax0.plot(t_hr, [d["pH3_true"] for d in d_list], color=color, ls=ls, lw=lw, alpha=alpha, label=label)

    ax0.plot(
        t_hr,
        [d["pH3_meas"] for d in ref_diag],
        color="#2ca02c",
        lw=0.65,
        alpha=0.30,
        label="FF+PID 实测 pH3_meas (含滞后/噪声)",
    )
    ax0.axhline(3.78, color="#8c564b", ls="-.", lw=1.0, alpha=0.80, label="铁铝水解/胶体包裹物理硬顶 (~3.78)")
    ax0.set_ylim(2.15, 3.92)
    ax0.set_ylabel("3# 出口 pH")
    ax0.set_title(f"株冶中性浸出前三槽级联 48h 连续运行控制与物料全景曲线 — {SCENARIO_TITLES[scenario_key]}", fontsize=12.5, fontweight="bold")
    ax0.legend(loc="upper right", ncol=4, fontsize=8.3, framealpha=0.92)
    ax0.grid(alpha=0.25)

    # --- Panel 2: Spent Acid Control Flows (Total Fa + 1# Fa1_meas + 2# Fa2_meas) ---
    ax1 = axs[1]
    ax1.plot(t_hr, [d["fa_true_m3h"] for d in traces_by_ctrl["Manual"]], color="#7f7f7f", lw=1.15, alpha=0.80, label="总废酸 Fa (人工巡检阶梯)")
    ax1.plot(t_hr, [d["fa_true_m3h"] for d in traces_by_ctrl["IndustrialPID"]], color="#1f77b4", lw=1.35, alpha=0.88, label="总废酸 Fa (纯反馈工业 PID)")
    ax1.plot(t_hr, [d["fa_true_m3h"] for d in ref_diag], color="#2ca02c", lw=1.85, label="总废酸 Fa (分槽前馈+PID)")
    ax1.plot(t_hr, [d["fa1_meas_m3h"] for d in ref_diag], color="#008080", lw=1.15, ls="-.", alpha=0.85, label="1# 槽废酸实测 Fa1_meas (~75% 波动分流)")
    ax1.plot(t_hr, [d["fa2_meas_m3h"] for d in ref_diag], color="#9467bd", lw=1.15, ls="-.", alpha=0.85, label="2# 槽废酸实测 Fa2_meas (~25% 波动分流)")
    ax1.set_ylabel("废酸流量 (m³/h)")
    ax1.legend(loc="upper right", ncol=3, fontsize=8.2, framealpha=0.92)
    ax1.grid(alpha=0.25)

    # --- Panel 3: Zinc Calcine Feeds (Total M_tot + 1# M1_meas + 2# M2_meas) ---
    ax2 = axs[2]
    ax2.plot(t_hr, [d["m_tot_true_th"] for d in ref_diag], color="#8c564b", lw=1.8, label="锌焙砂总给料 M_tot (t/h)")
    ax2.plot(t_hr, [d["m1_meas_th"] for d in ref_diag], color="#d95f02", lw=1.2, alpha=0.85, label="1# 槽焙砂皮带秤实测 M1_meas (~65% 波动)")
    ax2.plot(t_hr, [d["m2_meas_th"] for d in ref_diag], color="#e7298a", lw=1.2, alpha=0.85, label="2# 槽焙砂皮带秤实测 M2_meas (~35% 波动)")
    ax2.set_ylabel("锌焙砂 (t/h)")
    ax2.legend(loc="upper right", ncol=3, fontsize=8.3, framealpha=0.92)
    ax2.grid(alpha=0.25)

    # --- Panel 4: Acid-Leach Supernatant Flow (Fsup) ---
    ax3 = axs[3]
    ax3.plot(t_hr, [d["fsup_meas_m3h"] for d in ref_diag], color="#1f77b4", lw=0.75, alpha=0.35, label="酸浸上清液实测 Fsup_meas (含电磁流量计噪声)")
    ax3.plot(t_hr, [d["fsup_true_m3h"] for d in ref_diag], color="#08519c", lw=1.65, label="酸浸上清液真实流量 Fsup_true (m³/h)")
    ax3.axhline(280.0, color="k", ls=":", lw=0.9, alpha=0.6, label="标称值 280 m³/h")
    ax3.set_ylabel("酸上清 (m³/h)")
    ax3.legend(loc="upper right", ncol=3, fontsize=8.3, framealpha=0.92)
    ax3.grid(alpha=0.25)

    # --- Panel 5: Mixed Liquor Flow (Fmix) ---
    ax4 = axs[4]
    ax4.plot(t_hr, [d["fmix_meas_m3h"] for d in ref_diag], color="#ff7f0e", lw=0.75, alpha=0.35, label="混合液实测 Fmix_meas (含噪声)")
    ax4.plot(t_hr, [d["fmix_true_m3h"] for d in ref_diag], color="#cc4c02", lw=1.65, label="混合液真实流量 Fmix_true (m³/h)")
    ax4.axhline(140.0, color="k", ls=":", lw=0.9, alpha=0.6, label="标称值 140 m³/h")
    ax4.set_ylabel("混合液 (m³/h)")
    ax4.legend(loc="upper right", ncol=3, fontsize=8.3, framealpha=0.92)
    ax4.grid(alpha=0.25)

    # --- Panel 6: Hidden Spent-Acid Concentration Cf(t) & 3# Outlet Impurity Fe3+ ---
    ax5 = axs[5]
    cf_arr = [d["cf_true_gl"] for d in ref_diag]
    ax5.plot(t_hr, cf_arr, color="#6a3d9a", lw=1.75, label="隐藏废酸 $\\mathrm{H_2SO_4}$ 浓度 Cf(t) [g/L, 控制器不可见]")
    ax5.axhline(170.0, color="#6a3d9a", ls=":", lw=0.9, alpha=0.7)
    ax5.set_ylabel("废酸酸度 (g/L)", color="#6a3d9a")
    ax5.tick_params(axis="y", labelcolor="#6a3d9a")

    ax5_r = ax5.twinx()
    ax5_r.plot(t_hr, [d["c_fe3_3_gl"] for d in traces_by_ctrl["Manual"]], color="#7f7f7f", lw=1.1, ls="--", alpha=0.75, label="3# 出口杂质 $\\mathrm{Fe^{3+}}$ (人工)")
    ax5_r.plot(t_hr, [d["c_fe3_3_gl"] for d in ref_diag], color="#2ca02c", lw=1.45, label="3# 出口杂质 $\\mathrm{Fe^{3+}}$ (FF+PID)")
    ax5_r.set_ylabel("出口溶解 $\\mathrm{Fe^{3+}}$ (g/L)", color="#2ca02c")
    ax5_r.tick_params(axis="y", labelcolor="#2ca02c")

    lines_l, labels_l = ax5.get_legend_handles_labels()
    lines_r, labels_r = ax5_r.get_legend_handles_labels()
    ax5.legend(lines_l + lines_r, labels_l + labels_r, loc="upper right", ncol=3, fontsize=8.2, framealpha=0.92)
    ax5.grid(alpha=0.25)
    ax5.set_xlim(0.0, max(t_hr))
    ax5.set_xlabel("连续生产时间 Time (hours, 6 个 8h 班次, dt = 1 min)")

    # Mark 8-hour shift boundaries across all panels
    for shift_h in range(8, int(max(t_hr)), 8):
        for ax in axs:
            ax.axvline(shift_h, color="k", ls=":", lw=0.65, alpha=0.22)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)


def plot_cascade_profile_and_titration(sample_diag: list[dict], fig_path: Path) -> None:
    """3-panel mechanistic verification: Titration curve, Dual-path step lag, and 1#/2#/3# pH cascade."""
    pcfg = PlantConfig()
    fig = plt.figure(figsize=(14.2, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.15])

    # Subplot A: 70 C ZnSO4 Slurry Titration Curve
    ax_tit = fig.add_subplot(gs[0, 0])
    ch_grid = np.linspace(-0.004, 0.42, 450)
    phs, _ = solve_tank_ph(ch_grid, 2.38, 150.0, 70.0, pcfg)
    ax_tit.plot(ch_grid, phs, color="#1f77b4", lw=2.2)
    ax_tit.axhspan(3.0, 3.5, color="#2ca02c", alpha=0.14, label="3# 目标窗口 [3.0, 3.5] (陡坡区)")
    plant = ZhuyeThreeTankPlant(pcfg)
    ss = plant.compute_steady_state()
    ss_phs, _ = solve_tank_ph(ss[:, 4], ss[:, 7], ss[:, 5], 70.0, pcfg)
    tank_colors = ["#d62728", "#ff7f0e", "#2ca02c"]
    for idx in range(3):
        ax_tit.scatter([ss[idx, 4]], [ss_phs[idx]], color=tank_colors[idx], s=70, zorder=5,
                       label=f"{idx+1}# 槽稳态点 (pH={ss_phs[idx]:.2f})")
    ax_tit.set_xlabel("总可滴定质子浓度 $C_{\\mathrm{H,tot}}$ (mol $\\mathrm{H^+}$/L)")
    ax_tit.set_ylabel("矿浆真实 pH (70 °C)")
    ax_tit.set_title("A. 高浓硫酸锌体系缓冲滴定大曲率特性", fontweight="bold")
    ax_tit.legend(loc="upper right", fontsize=8.3)
    ax_tit.grid(alpha=0.25)

    # Subplot B: Dual-Path Step Response (Fa1 vs Fa2 vs Blended 7.5:2.5)
    ax_step = fig.add_subplot(gs[0, 1])
    for mode_label, d_fa1, d_fa2, col, ls in [
        ("仅 1# 加酸 +15 m³/h (1#→2#→3#, 滞后 ~99 min)", 15.0, 0.0, "#1f77b4", "--"),
        ("仅 2# 加酸 +15 m³/h (2#→3#, 滞后 ~64 min)", 0.0, 15.0, "#ff7f0e", "-."),
        ("总阀加酸 +15 m³/h (7.5 : 2.5 双通路合成)", 11.25, 3.75, "#2ca02c", "-"),
    ]:
        p_sim = ZhuyeThreeTankPlant(pcfg)
        s0 = p_sim.reset()
        u = p_sim.nominal_inputs()
        u.fa1_m3h += d_fa1
        u.fa2_m3h += d_fa2
        tr = [s0["pH3_true"]] + [p_sim.step_one_minute(u)["pH3_true"] for _ in range(180)]
        ax_step.plot(np.arange(len(tr)), tr, color=col, ls=ls, lw=2.0, label=mode_label)
    ax_step.axhline(3.0, color="#d62728", ls=":", lw=1.0, label="过酸边界 3.0")
    ax_step.set_xlabel("阶跃后时间 (minutes)")
    ax_step.set_ylabel("3# 槽出口真实 pH3")
    ax_step.set_title("B. 1# 与 2# 双支路跨槽大滞后阶跃响应对比", fontweight="bold")
    ax_step.legend(loc="upper right", fontsize=8.2)
    ax_step.grid(alpha=0.25)

    # Subplot C: Full 48h Tank 1# -> Tank 2# -> Tank 3# Cascade pH Evolution
    ax_cas = fig.add_subplot(gs[1, :])
    t_hr = np.array([d["time_hr"] for d in sample_diag])
    ax_cas.plot(t_hr, [d["pH1_true"] for d in sample_diag], color="#d62728", lw=1.45, label="1# 浸出槽真实 pH1 (强酸快速溶锌区, 控制器不可见)")
    ax_cas.plot(t_hr, [d["pH2_true"] for d in sample_diag], color="#ff7f0e", lw=1.55, label="2# 浸出槽真实 pH2 (二次补酸过渡区, 控制器不可见)")
    ax_cas.plot(t_hr, [d["pH3_true"] for d in sample_diag], color="#2ca02c", lw=1.95, label="3# 浸出槽真实 pH3 (终点中和受控出口)")
    ax_cas.axhspan(3.0, 3.5, color="#2ca02c", alpha=0.12, label="3# 出口合格控制带 [3.0, 3.5]")
    ax_cas.set_xlim(0.0, max(t_hr))
    ax_cas.set_ylim(1.0, 4.1)
    ax_cas.set_xlabel("连续生产时间 Time (hours)")
    ax_cas.set_ylabel("各槽矿浆真实 pH")
    ax_cas.set_title("C. 48h 连续运行下 1# → 2# → 3# 级联浸出槽沿程 pH 演化轨迹 (FF+PID, S3 工况)", fontweight="bold")
    ax_cas.legend(loc="lower right", ncol=2, fontsize=8.8)
    ax_cas.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)


def plot_four_scenarios_comparison(
    hero_traces: dict[str, dict[str, list[dict]]],
    fig_path: Path,
) -> None:
    """4x2 grid comparing S1-S4: pH3 control trajectories (top) and Spent Acid / Cf drift (bottom)."""
    fig, axs = plt.subplots(3, 2, figsize=(15.0, 11.2), sharex=True)
    scen_pairs = [
        ("S1_stationary_grade", 0),
        ("S2_acid_tank_switch", 1),
    ]
    # Plot 2x2 pH3 panels + bottom row flow/drift summary? Even cleaner: 4 rows x 1 or 2x2 subplots!
    plt.close(fig)

    fig, axs = plt.subplots(4, 2, figsize=(15.5, 13.5), sharex=True, gridspec_kw={"width_ratios": [1.35, 1.0]})
    for row_idx, scen in enumerate(SCENARIO_ORDER):
        ax_ph = axs[row_idx, 0]
        ax_fl = axs[row_idx, 1]
        tr_map = hero_traces[scen]
        ref = tr_map["FeedforwardPID"]
        t_hr = np.array([d["time_hr"] for d in ref])

        ax_ph.axhspan(3.0, 3.5, color="#2ca02c", alpha=0.11)
        ax_ph.axhline(3.25, color="k", ls=":", lw=0.9)
        ax_ph.axhline(3.00, color="#d62728", ls="--", lw=0.85)
        ax_ph.axhline(3.50, color="#ff7f0e", ls="--", lw=0.85)

        for kind, label, col in [
            ("Manual", "人工巡检", "#7f7f7f"),
            ("IndustrialPID", "纯反馈工业 PID", "#1f77b4"),
            ("FeedforwardPID", "分槽前馈+PID", "#2ca02c"),
        ]:
            lw = 1.85 if kind == "FeedforwardPID" else 1.25
            ax_ph.plot(t_hr, [d["pH3_true"] for d in tr_map[kind]], color=col, lw=lw, label=label)

        ax_ph.axhline(3.78, color="#8c564b", ls="-.", lw=0.85, alpha=0.75)
        ax_ph.set_ylim(2.25, 3.90)
        ax_ph.set_ylabel("3# 出口 pH")
        ax_ph.set_title(f"{SCENARIO_TITLES[scen]} — pH 控制对比", fontsize=10.2, fontweight="bold")
        if row_idx == 0:
            ax_ph.legend(loc="upper right", ncol=3, fontsize=8.2)
        ax_ph.grid(alpha=0.25)

        # Right column: Fa (FF+PID) + M_tot scaled + Hidden Cf(t)
        ax_fl.plot(t_hr, [d["fa_true_m3h"] for d in ref], color="#2ca02c", lw=1.5, label="总废酸 Fa (m³/h)")
        ax_fl.plot(t_hr, [d["cf_true_gl"] for d in ref], color="#6a3d9a", lw=1.4, ls="--", label="隐藏废酸酸度 Cf (g/L)")
        ax_fl_r = ax_fl.twinx()
        ax_fl_r.plot(t_hr, [d["m_tot_true_th"] for d in ref], color="#8c564b", lw=1.2, alpha=0.8, label="总焙砂 M_tot (t/h)")
        ax_fl_r.set_ylim(34.0, 58.0)
        ax_fl_r.set_ylabel("焙砂 (t/h)", color="#8c564b", fontsize=8.5)
        ax_fl.set_ylim(95.0, 225.0)
        ax_fl.set_ylabel("Fa / Cf", fontsize=8.5)
        ax_fl.set_title(f"{SCENARIO_TITLES[scen]} — 废酸、焙砂与酸浓演化", fontsize=10.2)
        if row_idx == 0:
            l1, lb1 = ax_fl.get_legend_handles_labels()
            l2, lb2 = ax_fl_r.get_legend_handles_labels()
            ax_fl.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=3, fontsize=7.8)
        ax_fl.grid(alpha=0.25)

    axs[-1, 0].set_xlabel("连续生产时间 Time (hours)")
    axs[-1, 1].set_xlabel("连续生产时间 Time (hours)")
    axs[-1, 0].set_xlim(0.0, max(t_hr))
    fig.tight_layout()
    fig.savefig(fig_path, dpi=165)
    plt.close(fig)


def plot_oob_ladder_summary(df: pd.DataFrame, fig_path: Path) -> None:
    """Grouped bar chart of Out-of-Band % across S1-S4 + Over-Acid vs Under-Acid breakdown."""
    fig, axs = plt.subplots(1, 2, figsize=(14.2, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax0 = axs[0]
    x = np.arange(len(SCENARIO_ORDER))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for (kind, label, col), off in zip(CONTROLLER_SPECS, offsets):
        means = [
            df[(df["scenario"] == sc) & (df["controller"] == kind)]["OOB_true_pct"].mean()
            for sc in SCENARIO_ORDER
        ]
        bars = ax0.bar(x + off, means, width=w, color=col, alpha=0.88, edgecolor="k", lw=0.6, label=label)
        for bx, val in zip(bars, means):
            ax0.text(bx.get_x() + bx.get_width() / 2.0, val + 0.8, f"{val:.1f}%", ha="center", fontsize=7.8)

    ax0.set_xticks(x)
    ax0.set_xticklabels(["S1\n名义成分基准", "S2\n废酸换罐阶跃", "S3\n多源连续慢漂", "S4\n复合极限冲击"], fontsize=9.5)
    ax0.set_ylabel("pH 越界比例 Out-of-Band [超出 3.0~3.5] (%)")
    ax0.set_ylim(0.0, max(58.0, df["OOB_true_pct"].max() + 8.0))
    ax0.set_title("A. 四大工况下各控制方法 pH 越界率阶梯对比 (48h 均值)", fontweight="bold")
    ax0.legend(loc="upper left", fontsize=8.4)
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: Non-stationary composite average (S2-S4) stacked Over-Acid (<3.0) + Under-Acid (>3.5)
    ax1 = axs[1]
    nonstat = df[df["scenario"] != "S1_stationary_grade"]
    kinds = [c[0] for c in CONTROLLER_SPECS]
    short_labels = ["人工巡检\n(Manual)", "教科书 PID\n(Naive)", "纯反馈工业 PID\n(Ind. PID)", "分槽前馈+PID\n(FF+PID)"]
    oar = [nonstat[nonstat["controller"] == k]["OAR_below30_pct"].mean() for k in kinds]
    uar = [nonstat[nonstat["controller"] == k]["UAR_above35_pct"].mean() for k in kinds]

    xb = np.arange(len(kinds))
    ax1.bar(xb, oar, width=0.48, color="#d62728", alpha=0.86, label="过酸违约率 pH < 3.0 (铁杂质返溶)")
    ax1.bar(xb, uar, width=0.48, bottom=oar, color="#ff7f0e", alpha=0.86, label="欠酸违约率 pH > 3.5 (浸出受抑)")
    for idx_b, (v_o, v_u) in enumerate(zip(oar, uar)):
        tot = v_o + v_u
        ax1.text(idx_b, tot + 0.9, f"总越界 {tot:.1f}%", ha="center", fontsize=8.6, fontweight="bold")

    ax1.set_xticks(xb)
    ax1.set_xticklabels(short_labels, fontsize=9.0)
    ax1.set_ylim(0.0, max(58.0, max(o + u for o, u in zip(oar, uar)) + 9.0))
    ax1.set_ylabel("非平稳工况 (S2–S4) 平均越界构成 (%)")
    ax1.set_title("B. 非平稳生产工况下过酸与欠酸违约构成", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.4)
    ax1.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)


def run_fixed_pid_regime_study(hours: float, seeds: list[int], fig_path: Path, csv_path: Path) -> pd.DataFrame:
    """Quantify & visualize why NO single fixed-parameter linear PID can handle all regimes.

    Compares 3 fixed linear PID tunings (standard EMA-filtered PID without nonlinear interlock crutches)
    across 4 contrasting operating sub-regimes:
        - R1_nominal_calm           : Calm nominal regime (Cf = 170 g/L, Q ~ 580 m3/h)
        - R2_lowflow_highacid       : Low liquid flow (~122m lag) + concentrated acid (188 g/L, high-gain cliff)
        - R3_highflow_dilute_ceiling: High liquid flow + dilute acid (149 g/L) + calcine surges (pH<=3.78 ceiling trap)
        - R4_compound_alternating   : Full-swing alternating stress across shifts
    """
    pid_tunings = [
        ("PID_Conservative", "保守整定 PID (适配浓酸长滞后)", "#1f77b4", {"kp": 14.0, "ki": 0.08, "kd": 40.0}),
        ("PID_Balanced", "名义折中 PID (标准整定)", "#2ca02c", {"kp": 42.0, "ki": 0.55, "kd": 45.0}),
        ("PID_Aggressive", "激进整定 PID (适配稀酸平顶)", "#d62728", {"kp": 78.0, "ki": 2.40, "kd": 20.0}),
    ]

    regimes = [
        ("R1_nominal_calm", "R1: 平稳标称工况"),
        ("R2_lowflow_highacid", "R2: 低液量+浓酸高敏工况\n(122min长滞后 + 过酸悬崖)"),
        ("R3_highflow_dilute_ceiling", "R3: 高液量+稀酸重负荷\n(pH≤3.78 钝化平顶陷阱)"),
        ("R4_compound_alternating", "R4: 跨班次大幅交替冲击"),
    ]

    def _make_regime_cfg(r_key: str) -> LeachBenchmarkConfig:
        c = LeachBenchmarkConfig(duration_hours=hours)
        if r_key == "R1_nominal_calm":
            c.disturbance.scenario = "S1_stationary_grade"
            c.disturbance.m_tot_bounds_th = (45.2, 48.4)
            c.disturbance.fsup_bounds_m3h = (268.0, 292.0)
            c.disturbance.fmix_bounds_m3h = (132.0, 148.0)
        elif r_key == "R2_lowflow_highacid":
            c.disturbance.scenario = "S2_acid_tank_switch"
            c.disturbance.cf_bounds_gl = (182.0, 194.0)
            c.disturbance.cf_switch_hold_min_range = (240, 340)
            c.disturbance.m_tot_bounds_th = (38.0, 44.5)
            c.disturbance.fsup_bounds_m3h = (215.0, 242.0)
            c.disturbance.fmix_bounds_m3h = (92.0, 112.0)
        elif r_key == "R3_highflow_dilute_ceiling":
            c.disturbance.scenario = "S2_acid_tank_switch"
            c.disturbance.cf_bounds_gl = (142.0, 154.0)
            c.disturbance.cf_switch_hold_min_range = (220, 320)
            c.disturbance.m_tot_bounds_th = (50.2, 55.5)
            c.disturbance.fsup_bounds_m3h = (315.0, 345.0)
            c.disturbance.fmix_bounds_m3h = (165.0, 192.0)
        elif r_key == "R4_compound_alternating":
            c.disturbance.scenario = "S4_compound_stress"
            c.disturbance.cf_bounds_gl = (145.0, 193.0)
        return c

    rows: list[dict] = []
    sample_traces: dict[tuple[str, str], list[dict]] = {}

    for r_key, _ in regimes:
        for seed in seeds:
            for t_key, _, _, gains in pid_tunings:
                cfg = _make_regime_cfg(r_key)
                # Standard fixed-gain linear parallel PID across all regimes (zero parameter adaptation)
                ctrl_cfg = LeachBenchmarkConfig(duration_hours=hours)
                ctrl_cfg.controller.naive_kp = gains["kp"]
                ctrl_cfg.controller.naive_ki = gains["ki"]
                ctrl_cfg.controller.naive_kd = gains["kd"]

                env = ZhuyeNeutralLeachEnv(cfg)
                obs, _ = env.reset(seed=seed)
                ctrl = NaivePIDController(ctrl_cfg)
                ctrl.reset(seed=seed)
                while True:
                    u_cmd = ctrl.act(obs)
                    obs, _, term, trunc, _ = env.step(u_cmd)
                    if term or trunc:
                        break
                diag = env.get_diagnostics()
                if seed == seeds[0]:
                    sample_traces[(r_key, t_key)] = diag
                m = compute_episode_metrics(diag)
                rows.append({"regime": r_key, "pid_tuning": t_key, "seed": seed, **m})

    df_gap = pd.DataFrame(rows)
    df_gap.to_csv(csv_path, index=False)

    # Plot 2x2 comprehensive Fixed-PID Disparity Figure
    fig, axs = plt.subplots(2, 2, figsize=(15.0, 9.8), gridspec_kw={"height_ratios": [1.15, 1.05]})

    for col_i, (r_key, r_title) in enumerate([
        ("R2_lowflow_highacid", "A. 低液量+浓酸高敏工况 (长滞后 + 过酸悬崖区)"),
        ("R3_highflow_dilute_ceiling", "B. 高液量+稀酸重负荷工况 (pH≤3.78 铁水解/包裹平顶区)"),
    ]):
        ax = axs[0, col_i]
        ax.axhspan(3.0, 3.5, color="#2ca02c", alpha=0.11, label="目标合格带 [3.0, 3.5]")
        ax.axhline(3.25, color="k", ls=":", lw=1.0)
        ax.axhline(3.00, color="#d62728", ls="--", lw=0.95, label="过酸溶铁红线 3.0")
        ax.axhline(3.50, color="#ff7f0e", ls="--", lw=0.95, label="欠酸上限 3.5")
        ax.axhline(3.78, color="#8c564b", ls="-.", lw=1.0, label="物理硬顶 ~3.78")
        for t_key, t_label, col, _ in pid_tunings:
            d_tr = sample_traces[(r_key, t_key)]
            t_hr = np.array([d["time_hr"] for d in d_tr])
            ax.plot(t_hr, [d["pH3_true"] for d in d_tr], color=col, lw=1.7, label=t_label)
        ax.set_xlim(0.0, max(t_hr))
        ax.set_ylim(2.15, 3.90)
        ax.set_xlabel("连续运行时间 Time (hours)")
        ax.set_ylabel("3# 槽出口真实 pH3")
        ax.set_title(r_title, fontweight="bold")
        ax.legend(loc="lower right" if col_i == 1 else "upper right", fontsize=8.2)
        ax.grid(alpha=0.25)

    # Bottom-Left: Grouped Bar of OOB_true_pct across R1-R4 for the 3 Fixed PIDs
    ax_bar = axs[1, 0]
    xr = np.arange(len(regimes))
    bw = 0.24
    for idx_t, (t_key, t_label, col, _) in enumerate(pid_tunings):
        vals = [
            df_gap[(df_gap["regime"] == rk) & (df_gap["pid_tuning"] == t_key)]["OOB_true_pct"].mean()
            for rk, _ in regimes
        ]
        bars = ax_bar.bar(xr + (idx_t - 1) * bw, vals, width=bw, color=col, alpha=0.88, edgecolor="k", lw=0.6, label=t_label)
        for b_item, v in zip(bars, vals):
            ax_bar.text(b_item.get_x() + b_item.get_width() / 2.0, v + 0.9, f"{v:.1f}%", ha="center", fontsize=8.0)

    ax_bar.set_xticks(xr)
    ax_bar.set_xticklabels([rt for _, rt in regimes], fontsize=8.8)
    ax_bar.set_ylabel("pH 越界比例 Out-of-Band (%)")
    ax_bar.set_ylim(0.0, max(68.0, df_gap["OOB_true_pct"].max() + 10.0))
    ax_bar.set_title("C. 同一套固定参数 PID 跨不同工况的越界率鸿沟对比", fontweight="bold")
    ax_bar.legend(loc="upper left", fontsize=8.4)
    ax_bar.grid(axis="y", alpha=0.25)

    # Bottom-Right: Dual Metallurgical Penalty (R2 Dissolved Fe3+ Surge vs R3 Zn Leaching Efficiency Drop)
    ax_kpi = axs[1, 1]
    t_labels_short = ["保守整定 PID\n(Kp=14, Ki=0.08)", "名义折中 PID\n(Kp=42, Ki=0.55)", "激进整定 PID\n(Kp=78, Ki=2.40)"]
    xk = np.arange(len(pid_tunings))
    fe_r2 = [
        df_gap[(df_gap["regime"] == "R2_lowflow_highacid") & (df_gap["pid_tuning"] == tk)]["P95_Fe3_gl"].mean()
        for tk, _, _, _ in pid_tunings
    ]
    zn_loss_r3 = [
        100.0 - df_gap[(df_gap["regime"] == "R3_highflow_dilute_ceiling") & (df_gap["pid_tuning"] == tk)]["Mean_ZnEff_pct"].mean()
        for tk, _, _, _ in pid_tunings
    ]
    b1 = ax_kpi.bar(xk - 0.17, fe_r2, width=0.32, color="#d62728", alpha=0.85, label="R2 浓酸工况出口 P95 溶解 $\\mathrm{Fe^{3+}}$ (g/L, 越低越好)")
    ax_kpi_r = ax_kpi.twinx()
    b2 = ax_kpi_r.bar(xk + 0.17, zn_loss_r3, width=0.32, color="#ff7f0e", alpha=0.85, label="R3 稀酸平顶工况未溶氧化锌渣损率 100-η_Zn (%, 越低越好)")

    for b_item, v in zip(b1, fe_r2):
        ax_kpi.text(b_item.get_x() + b_item.get_width() / 2.0, v + 0.04, f"{v:.2f} g/L", ha="center", fontsize=8.0, color="#a50f15")
    for b_item, v in zip(b2, zn_loss_r3):
        ax_kpi_r.text(b_item.get_x() + b_item.get_width() / 2.0, v + 0.25, f"{v:.1f}%", ha="center", fontsize=8.0, color="#b35806")

    ax_kpi.set_xticks(xk)
    ax_kpi.set_xticklabels(t_labels_short, fontsize=8.8)
    ax_kpi.set_ylabel("R2 出口 P95 $\\mathrm{Fe^{3+}}$ (g/L)", color="#d62728")
    ax_kpi_r.set_ylabel("R3 未溶氧化锌损失率 (%)", color="#ff7f0e")
    ax_kpi.set_ylim(0.0, max(fe_r2) * 1.28)
    ax_kpi_r.set_ylim(0.0, max(zn_loss_r3) * 1.28)
    ax_kpi.set_title("D. 固定参数 PID 顾此失彼的冶金代价：过酸溶铁 vs 欠酸跑生", fontweight="bold")
    l1, lb1 = ax_kpi.get_legend_handles_labels()
    l2, lb2 = ax_kpi_r.get_legend_handles_labels()
    ax_kpi.legend(l1 + l2, lb1 + lb2, loc="upper center", fontsize=8.0)
    ax_kpi.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)
    return df_gap


def plot_multi_seed_comparison(
    traces_by_seed: dict[int, dict[str, list[dict]]],
    scenario_key: str,
    fig_path: Path,
) -> None:
    """5-row x N-seed side-by-side panorama showing how each seed generates an independent 48h plant run."""
    seeds = list(traces_by_seed.keys())
    n_s = len(seeds)
    fig, axs = plt.subplots(
        5,
        n_s,
        figsize=(5.6 * n_s, 13.8),
        sharex=True,
        sharey="row",
        gridspec_kw={"height_ratios": [1.85, 1.30, 1.20, 1.20, 1.15]},
    )
    if n_s == 1:
        axs = axs[:, None]

    for col_i, s_id in enumerate(seeds):
        tr_map = traces_by_seed[s_id]
        ref = tr_map["FeedforwardPID"]
        t_hr = np.array([d["time_hr"] for d in ref])

        # Row 0: 3# Outlet pH
        ax0 = axs[0, col_i]
        ax0.axhspan(3.0, 3.5, color="#2ca02c", alpha=0.12)
        ax0.axhline(3.25, color="k", ls=":", lw=0.9)
        ax0.axhline(3.00, color="#d62728", ls="--", lw=0.85)
        ax0.axhline(3.50, color="#ff7f0e", ls="--", lw=0.85)
        ax0.axhline(3.78, color="#8c564b", ls="-.", lw=0.85)
        ax0.plot(t_hr, [d["pH3_true"] for d in tr_map["Manual"]], color="#7f7f7f", lw=1.1, alpha=0.82, label="人工巡检")
        ax0.plot(t_hr, [d["pH3_true"] for d in tr_map["IndustrialPID"]], color="#1f77b4", lw=1.35, label="纯反馈工业 PID")
        ax0.plot(t_hr, [d["pH3_true"] for d in ref], color="#2ca02c", lw=1.85, label="分槽前馈+PID")
        ax0.set_ylim(2.20, 3.90)
        ax0.set_title(f"随机种子 Seed = {s_id} (独立 48h 生产周)", fontsize=11.0, fontweight="bold")
        if col_i == 0:
            ax0.set_ylabel("3# 出口 pH")
            ax0.legend(loc="lower right", fontsize=8.0)
        ax0.grid(alpha=0.25)

        # Row 1: Total & Branch Spent Acid (Fa, Fa1, Fa2)
        ax1 = axs[1, col_i]
        ax1.plot(t_hr, [d["fa_true_m3h"] for d in ref], color="#2ca02c", lw=1.55, label="总废酸 Fa (FF+PID)")
        ax1.plot(t_hr, [d["fa1_meas_m3h"] for d in ref], color="#008080", lw=1.05, ls="-.", label="1# 废酸 Fa1_meas")
        ax1.plot(t_hr, [d["fa2_meas_m3h"] for d in ref], color="#9467bd", lw=1.05, ls="-.", label="2# 废酸 Fa2_meas")
        if col_i == 0:
            ax1.set_ylabel("废酸流量 (m³/h)")
            ax1.legend(loc="upper right", fontsize=7.8)
        ax1.grid(alpha=0.25)

        # Row 2: Total & Branch Zinc Calcine (M_tot, M1, M2)
        ax2 = axs[2, col_i]
        ax2.plot(t_hr, [d["m_tot_true_th"] for d in ref], color="#8c564b", lw=1.6, label="总焙砂 M_tot")
        ax2.plot(t_hr, [d["m1_meas_th"] for d in ref], color="#d95f02", lw=1.05, label="1# 焙砂 M1_meas")
        ax2.plot(t_hr, [d["m2_meas_th"] for d in ref], color="#e7298a", lw=1.05, label="2# 焙砂 M2_meas")
        if col_i == 0:
            ax2.set_ylabel("锌焙砂 (t/h)")
            ax2.legend(loc="upper right", fontsize=7.8)
        ax2.grid(alpha=0.25)

        # Row 3: Acid Supernatant Fsup & Mixed Liquor Fmix
        ax3 = axs[3, col_i]
        ax3.plot(t_hr, [d["fsup_true_m3h"] for d in ref], color="#08519c", lw=1.5, label="酸浸上清 Fsup")
        ax3.plot(t_hr, [d["fmix_true_m3h"] for d in ref], color="#cc4c02", lw=1.5, label="混合液 Fmix")
        if col_i == 0:
            ax3.set_ylabel("上清/混合液 (m³/h)")
            ax3.legend(loc="upper right", fontsize=8.0)
        ax3.grid(alpha=0.25)

        # Row 4: Hidden Spent-Acid H2SO4 Cf(t)
        ax4 = axs[4, col_i]
        ax4.plot(t_hr, [d["cf_true_gl"] for d in ref], color="#6a3d9a", lw=1.6, label="隐藏废酸酸度 Cf (g/L)")
        ax4.axhline(170.0, color="k", ls=":", lw=0.85, alpha=0.6)
        ax4.set_xlabel("连续运行时间 Time (hours)")
        ax4.set_xlim(0.0, max(t_hr))
        if col_i == 0:
            ax4.set_ylabel("废酸酸度 (g/L)")
            ax4.legend(loc="upper right", fontsize=8.0)
        ax4.grid(alpha=0.25)

    fig.suptitle(f"不同随机种子 (Seeds {seeds}) 下的独立 48h 物料扰动与 pH 控制曲线对比 — {SCENARIO_TITLES[scenario_key]}", fontsize=13.0, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=165)
    plt.close(fig)


def main() -> None:
    configure_chinese_font()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=48.0, help="Continuous horizon in hours (default 48h)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103], help="Evaluation scenario seeds")
    parser.add_argument("--only-regime-gap", action="store_true", help="Only refresh R1-R4 fixed-PID regime gap study")
    parser.add_argument("--skip-regime-gap", action="store_true", help="Reuse cached R1-R4 CSV when refreshing S1-S4")
    parser.add_argument("--only-multi-seed", action="store_true", help="Generate per-seed 6-panel 48h plots & multi-seed grid")
    parser.add_argument("--scenario", default="S3_multi_ou_drift", choices=SCENARIO_ORDER, help="Scenario for --only-multi-seed")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    res_dir = root / "results"
    fig_dir = root / "figs"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if args.only_multi_seed:
        scen = args.scenario
        traces_by_seed: dict[int, dict[str, list[dict]]] = {}
        for seed in args.seeds:
            traces_by_seed[seed] = {}
            for kind, _, _ in CONTROLLER_SPECS:
                cfg = LeachBenchmarkConfig(duration_hours=args.hours)
                cfg.disturbance.scenario = scen
                diag, m = run_episode(cfg, kind, seed=seed)
                traces_by_seed[seed][kind] = diag
            msg = " | ".join(
                f"{k}: OOB={compute_episode_metrics(traces_by_seed[seed][k])['OOB_true_pct']:5.1f}%"
                for k, _, _ in CONTROLLER_SPECS
            )
            print(f"  [Seed {seed} | {scen}] {msg}", flush=True)
            plot_48h_full_process_curves(
                traces_by_seed[seed],
                scen,
                fig_dir / f"fig1_48h_process_curves_{scen[:2]}_seed{seed}.png",
            )
        plot_multi_seed_comparison(
            traces_by_seed,
            scen,
            fig_dir / f"fig6_multi_seed_comparison_{scen[:2]}.png",
        )
        print(f"Saved per-seed 48h figures and multi-seed comparison -> {fig_dir}")
        return

    if args.only_regime_gap:
        df_gap = run_fixed_pid_regime_study(
            args.hours,
            args.seeds,
            fig_dir / "fig5_fixed_pid_regime_gap.png",
            res_dir / "fixed_pid_regime_gap.csv",
        )
        df_gap_sum = (
            df_gap.groupby(["pid_tuning", "regime"])[
                ["OOB_true_pct", "OAR_below30_pct", "UAR_above35_pct", "RMSE_325", "P95_Fe3_gl", "Mean_ZnEff_pct"]
            ]
            .mean()
            .round(2)
        )
        print(df_gap_sum.to_string())
        return

    rows: list[dict] = []
    hero_traces: dict[str, dict[str, list[dict]]] = {sc: {} for sc in SCENARIO_ORDER}

    print(f"Evaluating 4 controllers x 4 scenarios x {len(args.seeds)} seeds ({args.hours:.1f}h @ dt=1min)...")
    for scen in SCENARIO_ORDER:
        for seed in args.seeds:
            for kind, _, _ in CONTROLLER_SPECS:
                cfg = LeachBenchmarkConfig(duration_hours=args.hours)
                cfg.disturbance.scenario = scen
                diag, metrics = run_episode(cfg, kind, seed=seed)
                if seed == args.seeds[0]:
                    hero_traces[scen][kind] = diag
                rows.append({"scenario": scen, "controller": kind, "seed": seed, **metrics})
        # Print quick per-scenario summary
        sub_s = [r for r in rows if r["scenario"] == scen]
        msg = " | ".join(
            f"{k}: OOB={np.mean([r['OOB_true_pct'] for r in sub_s if r['controller'] == k]):5.1f}%"
            for k, _, _ in CONTROLLER_SPECS
        )
        print(f"  [{scen:20s}] {msg}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(res_dir / "baseline_episodes.csv", index=False)

    summary_cols = [
        "OOB_true_pct",
        "IBR_30_35_pct",
        "IBR_315_335_pct",
        "OAR_below30_pct",
        "UAR_above35_pct",
        "RMSE_325",
        "Mean_dFa_m3h",
        "Mean_Fe3_gl",
        "Mean_ZnEff_pct",
        "Return",
    ]
    ctrl_order = [c[0] for c in CONTROLLER_SPECS]
    idx_tuples = [(sc, k) for sc in SCENARIO_ORDER for k in ctrl_order]
    df_sum = (
        df.groupby(["scenario", "controller"])[summary_cols]
        .mean()
        .reindex(pd.MultiIndex.from_tuples(idx_tuples, names=["scenario", "controller"]))
        .round(2)
    )
    df_sum.to_csv(res_dir / "baseline_summary.csv")

    # Generate all 4 publication-ready diagnostic & process curve figures
    plot_48h_full_process_curves(
        hero_traces["S3_multi_ou_drift"],
        "S3_multi_ou_drift",
        fig_dir / "fig1_48h_process_curves_S3.png",
    )
    plot_48h_full_process_curves(
        hero_traces["S4_compound_stress"],
        "S4_compound_stress",
        fig_dir / "fig1b_48h_process_curves_S4.png",
    )
    plot_cascade_profile_and_titration(
        hero_traces["S3_multi_ou_drift"]["FeedforwardPID"],
        fig_dir / "fig2_cascade_and_titration.png",
    )
    plot_four_scenarios_comparison(
        hero_traces,
        fig_dir / "fig3_four_scenarios_curves.png",
    )
    plot_oob_ladder_summary(
        df,
        fig_dir / "fig4_oob_ladder_summary.png",
    )

    # Also compute overall non-stationary (S2-S4) mean table
    df_nonstat = (
        df[df["scenario"] != "S1_stationary_grade"]
        .groupby("controller")[summary_cols]
        .mean()
        .reindex(ctrl_order)
        .round(2)
    )

    # 3. Fixed-parameter PID cross-regime disparity study
    gap_csv = res_dir / "fixed_pid_regime_gap.csv"
    if args.skip_regime_gap and gap_csv.exists():
        df_gap = pd.read_csv(gap_csv)
    else:
        print("Running Fixed-Parameter PID cross-regime disparity study (R1-R4)...", flush=True)
        df_gap = run_fixed_pid_regime_study(
            args.hours,
            args.seeds,
            fig_dir / "fig5_fixed_pid_regime_gap.png",
            gap_csv,
        )
    df_gap_sum = (
        df_gap.groupby(["pid_tuning", "regime"])[
            ["OOB_true_pct", "OAR_below30_pct", "UAR_above35_pct", "RMSE_325", "P95_Fe3_gl", "Mean_ZnEff_pct"]
        ]
        .mean()
        .round(2)
    )

    # Global max pH3 verification across all evaluated trajectories
    max_ph3_obs = max(max(d["pH3_true"] for d in tr) for sc_map in hero_traces.values() for tr in sc_map.values())

    report_text = "\n".join(
        [
            "=== 株冶湿法炼锌中性浸出前三槽级联仿真器 — 基线控制评估报告 ===",
            f"仿真时长: {args.hours:.1f} h ({int(args.hours * 60)} 步, dt = 1 min) | 随机种子: {args.seeds}",
            f"全工况最高真实 3# 出口 pH 物理上界校验: max(pH3_true) = {max_ph3_obs:.3f} (严格 <= 3.80)",
            "",
            "--- 1. 分工况 (S1–S4) 性能汇总均值 ---",
            df_sum.to_string(),
            "",
            "--- 2. 非平稳工况 (S2+S3+S4) 综合平均表现 ---",
            df_nonstat.to_string(),
            "",
            "--- 3. 同一套固定参数 PID 跨不同子工况 (R1–R4) 运行差距剖析 ---",
            df_gap_sum.to_string(),
        ]
    )
    (res_dir / "summary_report.txt").write_text(report_text + "\n", encoding="utf-8")
    print("\n" + report_text)
    print(f"\nSaved figures -> {fig_dir}\nSaved reports -> {res_dir}")


if __name__ == "__main__":
    main()
