"""Generate comprehensive 48h baseline control curves on the calibrated V2 simulator.

Outputs:
    1. `figs/fig_v2_baseline_48h_detail_S3.png`: 6-panel mechanistic & control detail on S3 (Seed 2001).
    2. `figs/fig_v2_baseline_scenarios_S1_to_S5.png`: 5x2 pH3_true & Fa_cmd comparison across S1-S4 + S5_OOD.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from closed_loop_eval import eval_baseline_worker
from config import make_v2_config

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "WenQuanYi Zen Hei",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def plot_s3_detail(traces: dict[str, dict], fig_path: Path) -> None:
    ref = traces["FeedforwardPID_5m"]["diagnostics"]
    t_hr = np.array([d["time_hr"] for d in ref])

    fig, axs = plt.subplots(
        6, 1, figsize=(14.8, 16.5), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.45, 1.55, 1.25, 1.35, 1.30]},
    )

    # 1. 3# Outlet True pH across baselines
    ax = axs[0]
    ax.axhspan(3.0, 3.5, color="#2ca02c", alpha=0.11, label="合格 pH 带 [3.00, 3.50]")
    ax.axhline(3.25, color="k", ls=":", lw=1.0, label="目标 pH* = 3.25")
    ax.axhline(3.00, color="#d62728", ls="--", lw=0.9)
    ax.axhline(3.50, color="#ff7f0e", ls="--", lw=0.9)

    specs = [
        ("PureFeedforward_5m", "纯前馈无反馈 PureFF (5m)", "#9467bd", "--", 1.25, 0.72),
        ("Manual_5m", "人工巡检 Manual (5m)", "#7f7f7f", "-", 1.35, 0.85),
        ("IndustrialPID_5m", "纯反馈工业 PID (5m 重整定)", "#1f77b4", "-", 1.55, 0.90),
        ("FeedforwardPID_5m", "7信号前馈+PID (5m 重整定)", "#d62728", "-", 2.00, 0.98),
    ]
    for key, lbl, col, ls, lw, al in specs:
        r = traces[key]
        ph_arr = [d["pH3_true"] for d in r["diagnostics"]]
        ax.plot(t_hr, ph_arr, color=col, ls=ls, lw=lw, alpha=al, label=f"{lbl} [OOB={r['OOB_pct']:.1f}%]")
    ax.set_ylim(2.45, 3.92)
    ax.set_ylabel("3# 出口真实 pH")
    ax.set_title("株冶湿法炼锌前三槽 V2 仿真器 — 基础控制器 48h 闭环动态全貌 (S3 多源换批慢漂, Seed 2001)", fontweight="bold", fontsize=12.5)
    ax.legend(loc="upper right", ncol=3, fontsize=8.4)
    ax.grid(alpha=0.25)

    # 2. Sensor non-ideality: True pH3 vs Bypass Fouled/Delayed/HOLD Measured pH3 (on FF+PID)
    ax1 = axs[1]
    ph_t = np.array([d["pH3_true"] for d in ref])
    ph_m = np.array([d["pH3_meas"] for d in ref])
    hold_mask = np.array([bool(d.get("ph_is_holding", False)) for d in ref])
    ax1.axhspan(3.0, 3.5, color="#2ca02c", alpha=0.08)
    ax1.plot(t_hr, ph_t, color="#d62728", lw=1.7, label="槽内真实 pH3_true (FF+PID)")
    ax1.plot(t_hr, ph_m, color="#17becf", lw=1.25, alpha=0.90, label="旁路电极实测 pH3_meas (6-9m滞后 + 结垢钝化 + 慢漂)")
    if np.any(hold_mask):
        hold_idx = np.where(hold_mask)[0]
        ax1.scatter(t_hr[hold_idx], ph_m[hold_idx], color="k", s=18, zorder=5, label="自动冲洗 HOLD 保持窗口 (4 min)")
    ax1.set_ylim(2.70, 3.72)
    ax1.set_ylabel("真实 vs 实测 pH")
    ax1.legend(loc="upper right", ncol=3, fontsize=8.4)
    ax1.grid(alpha=0.25)

    # 3. Spent-acid setpoint command Fa_cmd & valve stiction execution
    ax2 = axs[2]
    ax2.plot(t_hr, [d["fa_cmd_m3h"] for d in traces["Manual_5m"]["diagnostics"]], color="#7f7f7f", lw=1.2, alpha=0.82, label="Fa_cmd 人工巡检 (4 m³/h 粗台阶)")
    ax2.plot(t_hr, [d["fa_cmd_m3h"] for d in traces["IndustrialPID_5m"]["diagnostics"]], color="#1f77b4", lw=1.45, alpha=0.88, label="Fa_cmd 纯反馈工业 PID (慢加快减)")
    ax2.plot(t_hr, [d["fa_cmd_m3h"] for d in ref], color="#d62728", lw=1.75, label="Fa_cmd 前馈+PID (5m 设定值)")
    ax2.plot(t_hr, [d["fa_true_m3h"] for d in ref], color="#2ca02c", lw=1.15, ls="--", alpha=0.85, label="Fa_true 实际入槽总酸流 (含 1.2% 粘滞死区)")
    ax2.set_ylabel("废酸流量 (m³/h)")
    ax2.legend(loc="upper right", ncol=2, fontsize=8.3)
    ax2.grid(alpha=0.25)

    # 4. Exogenous measurable loads + belt-scale bias
    ax3 = axs[3]
    m_true = np.array([d["m_tot_true_th"] for d in ref])
    m_meas = np.array([d["m1_meas_th"] + d["m2_meas_th"] for d in ref])
    ax3.plot(t_hr, m_true, color="#8c564b", lw=1.8, label="真实总给矿 M_tot_true (t/h)")
    ax3.plot(t_hr, m_meas, color="#e377c2", lw=1.0, alpha=0.72, label="皮带秤实测 M1+M2 (含 ±4.2% 湿分偏置)")
    ax3.set_ylabel("锌焙砂 (t/h)", color="#8c564b")
    ax3_r = ax3.twinx()
    ax3_r.plot(t_hr, [d["fsup_true_m3h"] for d in ref], color="#08519c", lw=1.35, ls="--", label="酸上清 Fsup (m³/h)")
    ax3_r.plot(t_hr, [d["fmix_true_m3h"] for d in ref], color="#cc4c02", lw=1.35, ls=":", label="混合液 Fmix (m³/h)")
    ax3_r.set_ylabel("背景液流量 (m³/h)", color="#08519c")
    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=4, fontsize=8.0)
    ax3.grid(alpha=0.25)

    # 5. Unmeasured hidden batch jumps (Cf, beta_sol, theta_fast, F_unmeas)
    ax4 = axs[4]
    ax4.plot(t_hr, [d["cf_true_gl"] for d in ref], color="#6a3d9a", lw=1.8, label="隐藏废酸浓度 Cf_true (g/L 换罐阶跃)")
    ax4.plot(t_hr, [100.0 + 3.0 * d["f_unmeas_true_m3h"] for d in ref], color="#7f7f7f", lw=1.0, ls=":", alpha=0.0)  # spacer
    ax4.set_ylim(136.0, 198.0)
    ax4.set_ylabel("废酸 H2SO4 (g/L)", color="#6a3d9a")
    ax4_r = ax4.twinx()
    ax4_r.plot(t_hr, [100.0 * d["beta_sol_true"] for d in ref], color="#2ca02c", lw=1.55, label="隐藏可溶锌率 β_sol (%)")
    ax4_r.plot(t_hr, [100.0 * d["theta_fast_true"] for d in ref], color="#ff7f0e", lw=1.45, ls="--", label="隐藏快溶相占比 θ_fast (%)")
    ax4_r.set_ylim(55.0, 103.0)
    ax4_r.set_ylabel("矿相比例 (%)", color="#2ca02c")
    l1, lb1 = ax4.get_legend_handles_labels()
    l2, lb2 = ax4_r.get_legend_handles_labels()
    ax4.legend([l1[0], *l2], [lb1[0], *lb2], loc="upper right", ncol=3, fontsize=8.2)
    ax4.grid(alpha=0.25)

    # 6. Metallurgical KPIs: Dissolved Fe3+ impurity & Zn leach efficiency + unmeasured water
    ax5 = axs[5]
    ax5.plot(t_hr, [d["c_fe3_3_gl"] for d in traces["Manual_5m"]["diagnostics"]], color="#7f7f7f", lw=1.2, alpha=0.8, label="3# 溶解铁 Fe3+ (Manual)")
    ax5.plot(t_hr, [d["c_fe3_3_gl"] for d in traces["IndustrialPID_5m"]["diagnostics"]], color="#1f77b4", lw=1.35, label="3# 溶解铁 Fe3+ (IndPID)")
    ax5.plot(t_hr, [d["c_fe3_3_gl"] for d in ref], color="#d62728", lw=1.7, label="3# 溶解铁 Fe3+ (FF+PID)")
    ax5.set_ylabel("出口 Fe3+ (g/L)", color="#d62728")
    ax5_r = ax5.twinx()
    ax5_r.fill_between(t_hr, 0.0, [d["f_unmeas_true_m3h"] for d in ref], color="#17becf", alpha=0.18, label="1# 未测杂散回水 F_unmeas (m³/h)")
    ax5_r.set_ylim(0.0, 22.0)
    ax5_r.set_ylabel("未测回水 (m³/h)", color="#17becf")
    l1, lb1 = ax5.get_legend_handles_labels()
    l2, lb2 = ax5_r.get_legend_handles_labels()
    ax5.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=4, fontsize=8.2)
    ax5.set_xlabel("连续运行时间 Time (hours, t=0 为非稳态交接班起跑)")
    ax5.set_xlim(0.0, 48.0)
    ax5.grid(alpha=0.25)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=175)
    plt.close(fig)


def plot_all_scenarios_grid(scen_traces: dict[tuple[str, str], dict], fig_path: Path) -> None:
    scen_meta = [
        ("S1_stationary_grade", "S1 平稳品位 (负荷波动 + 槽容失配 + 滞后电极)"),
        ("S2_acid_tank_switch", "S2 废酸换罐阶跃 (Cf ∈ [144, 190] g/L)"),
        ("S3_multi_ou_drift", "S3 多源换批与慢漂 (品位+矿相阶跃 + 回水 + 酸浓)"),
        ("S4_compound_stress", "S4 反相复合压力冲击 (给矿与上清反相跳变)"),
        ("S5_ood_combined", "S5 分布外极端测试 (Cf ∈ [122, 198] + 重度结垢12m + 0.82槽容)"),
    ]
    ctrls = [
        ("Manual_5m", "Manual (5m)", "#7f7f7f", "-", 1.25),
        ("IndustrialPID_5m", "IndPID (5m)", "#1f77b4", "-", 1.45),
        ("FeedforwardPID_5m", "FF+PID (5m)", "#d62728", "-", 1.85),
        ("FeedforwardPID_1m", "FF+PID (1m原生)", "#2ca02c", "--", 1.20),
    ]

    fig, axs = plt.subplots(5, 2, figsize=(15.4, 16.2), sharex=True, gridspec_kw={"width_ratios": [1.35, 1.0]})

    for row_i, (sc_key, sc_title) in enumerate(scen_meta):
        ax_ph = axs[row_i, 0]
        ax_fa = axs[row_i, 1]
        ax_ph.axhspan(3.0, 3.5, color="#2ca02c", alpha=0.11)
        ax_ph.axhline(3.25, color="k", ls=":", lw=0.9)
        ax_ph.axhline(3.00, color="#d62728", ls="--", lw=0.8)
        ax_ph.axhline(3.50, color="#ff7f0e", ls="--", lw=0.8)

        for c_key, c_lbl, col, ls, lw in ctrls:
            r = scen_traces[(sc_key, c_key)]
            diag = r["diagnostics"]
            t_hr = [d["time_hr"] for d in diag]
            ax_ph.plot(t_hr, [d["pH3_true"] for d in diag], color=col, ls=ls, lw=lw, label=f"{c_lbl}: OOB={r['OOB_pct']:.1f}%")
            if c_key != "FeedforwardPID_1m":
                ax_fa.plot(t_hr, [d["fa_cmd_m3h"] for d in diag], color=col, ls=ls, lw=lw, label=c_lbl)

        ax_ph.set_ylim(2.40, 3.82)
        ax_ph.set_ylabel("pH3_true")
        ax_ph.set_title(f"{sc_title} — 3# 出口真实 pH", fontweight="bold", fontsize=10.2)
        ax_ph.legend(loc="upper right", ncol=2, fontsize=7.8)
        ax_ph.grid(alpha=0.25)

        ax_fa.set_ylim(55.0, 235.0)
        ax_fa.set_ylabel("Fa_cmd (m³/h)")
        ax_fa.set_title(f"{sc_key[:2]} — 废酸流量设定值指令", fontweight="bold", fontsize=10.2)
        if row_i == 0:
            ax_fa.legend(loc="upper right", ncol=3, fontsize=8.0)
        ax_fa.grid(alpha=0.25)

    axs[-1, 0].set_xlabel("连续运行时间 Time (hours)")
    axs[-1, 1].set_xlabel("连续运行时间 Time (hours)")
    axs[-1, 0].set_xlim(0.0, 48.0)

    fig.suptitle("完整 V2 仿真器五大工况 (S1–S4 同分布 + S5 分布外) 基础控制器 48h 控制曲线对比", fontweight="bold", fontsize=13.0, y=0.992)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.978))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=175)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    fig_dir = root / "figs"
    cfg = make_v2_config("M5")

    s3_ctrls = ["PureFeedforward_5m", "Manual_5m", "IndustrialPID_5m", "FeedforwardPID_5m"]
    grid_scens = [
        ("S1_stationary_grade", 2001),
        ("S2_acid_tank_switch", 2001),
        ("S3_multi_ou_drift", 2001),
        ("S4_compound_stress", 2001),
        ("S5_ood_combined", 5001),
    ]
    grid_ctrls = ["Manual_5m", "IndustrialPID_5m", "FeedforwardPID_5m", "FeedforwardPID_1m"]

    payloads = []
    for ck in s3_ctrls:
        payloads.append(("s3", cfg, ck, "S3_multi_ou_drift", 2001))
    for sc, sd in grid_scens:
        for ck in grid_ctrls:
            payloads.append(("grid", cfg, ck, sc, sd))

    with ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context("spawn")) as pool:
        futs = [(tag, sc, ck, pool.submit(eval_baseline_worker, (c, ck, sc, sd, True))) for tag, c, ck, sc, sd in payloads]
        s3_map: dict[str, dict] = {}
        grid_map: dict[tuple[str, str], dict] = {}
        for tag, sc, ck, f in futs:
            res = f.result()
            if tag == "s3":
                s3_map[ck] = res
            else:
                grid_map[(sc, ck)] = res

    p1 = fig_dir / "fig_v2_baseline_48h_detail_S3.png"
    p2 = fig_dir / "fig_v2_baseline_scenarios_S1_to_S5.png"
    plot_s3_detail(s3_map, p1)
    plot_all_scenarios_grid(grid_map, p2)
    print(f"Saved:\n  {p1}\n  {p2}")
    for (sc, ck), r in grid_map.items():
        print(f"  {sc:22s} | {ck:18s} | OOB={r['OOB_pct']:5.2f}% | Return={r['Obs_Return']:6.1f} | dFa={r['Mean_step_dFa_cmd']:5.2f}")


if __name__ == "__main__":
    main()
