"""Generate rich 48h V2.1 closed-loop control comparison figures (ID S4 & OOD S5) from trained Pilot CORL checkpoints."""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import make_v21_config
from closed_loop_eval import eval_numpy_policy_episode_worker, run_single_5min_baseline_episode


def _setup_fonts() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "WenQuanYi Zen Hei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _run_suite(cfg, ckpt_root: Path, scenario: str, seed: int) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for ck in ("OracleFFPID_5m", "Manual_5m", "IndustrialPID_5m", "FeedforwardPID_5m"):
        out[ck] = run_single_5min_baseline_episode(cfg, ck, scenario, seed, return_trace=True)

    pol_specs = [
        ("LINEAR_TD3_BC", ckpt_root / "LINEAR_TD3_BC" / "seed0" / "best_obs_numpy.npz"),
        ("TD3_BC", ckpt_root / "TD3_BC" / "seed0" / "best_obs_numpy.npz"),
        ("OFFLINE_SAC_best", ckpt_root / "OFFLINE_SAC" / "seed0" / "best_obs_numpy.npz"),
        ("OFFLINE_SAC_50k", ckpt_root / "OFFLINE_SAC" / "seed0" / "final_numpy.npz"),
    ]
    for name, npz_p in pol_specs:
        if npz_p.exists():
            out[name] = eval_numpy_policy_episode_worker((str(npz_p), cfg, scenario, seed, 0, True))
    return out


def _plot_control_figure(
    results: dict[str, dict],
    title: str,
    fig_path: Path,
    zoom_window_hr: tuple[float, float] = (16.0, 26.0),
) -> None:
    _setup_fonts()
    ref = results["TD3_BC"]["diagnostics"]
    t_hr = np.array([d["time_hr"] for d in ref])

    def _arr(key: str, field: str) -> np.ndarray:
        return np.array([d[field] for d in results[key]["diagnostics"]], dtype=np.float64)

    def _lbl(key: str, disp: str) -> str:
        r = results[key]
        return f"{disp} (OOB={r['OOB_pct']:.1f}%, dFa={r['Mean_step_dFa_cmd']:.1f})"

    fig, axs = plt.subplots(
        6,
        1,
        figsize=(15.2, 16.5),
        gridspec_kw={"height_ratios": [2.4, 1.85, 1.45, 1.15, 1.15, 1.25]},
    )

    # Panel 1: 3# True pH
    ax0 = axs[0]
    ax0.axhspan(3.0, 3.5, color="#2ca02c", alpha=0.11, label="合格 pH 带 [3.0, 3.5]")
    ax0.axhline(3.0, color="#d62728", ls="--", lw=1.0, alpha=0.8)
    ax0.axhline(3.5, color="#ff7f0e", ls="--", lw=1.0, alpha=0.8)
    ax0.axhline(3.25, color="#333333", ls=":", lw=0.9, alpha=0.7)

    ax0.plot(t_hr, _arr("IndustrialPID_5m", "pH3_true"), color="#aec7e8", lw=1.15, alpha=0.9, label=_lbl("IndustrialPID_5m", "Ind-PID 5m"))
    ax0.plot(t_hr, _arr("FeedforwardPID_5m", "pH3_true"), color="#2ca02c", lw=1.35, alpha=0.9, label=_lbl("FeedforwardPID_5m", "StaticFF+PID 5m"))
    ax0.plot(t_hr, _arr("LINEAR_TD3_BC", "pH3_true"), color="#17becf", lw=1.35, ls="--", alpha=0.95, label=_lbl("LINEAR_TD3_BC", "Linear-TD3+BC"))
    ax0.plot(t_hr, _arr("OFFLINE_SAC_best", "pH3_true"), color="#e377c2", lw=1.25, ls="-.", alpha=0.9, label=_lbl("OFFLINE_SAC_best", "Offline-SAC (best)"))
    ax0.plot(t_hr, _arr("OracleFFPID_5m", "pH3_true"), color="#222222", lw=1.15, ls=":", alpha=0.85, label=_lbl("OracleFFPID_5m", "Oracle 反应不变量上界"))
    ax0.plot(t_hr, _arr("TD3_BC", "pH3_true"), color="#d62728", lw=2.0, label=_lbl("TD3_BC", "TD3+BC (MLP 最优)"))
    ax0.set_ylabel("3# 出口真实 pH3")
    ax0.set_ylim(2.05, 3.85)
    ax0.set_xlim(0.0, float(t_hr.max()))
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=8.3, framealpha=0.92)
    ax0.set_title(title, fontsize=12.8, fontweight="bold", pad=12)
    ax0.grid(alpha=0.25)

    # Panel 2: Full 48h Fa_cmd (highlighting smooth TD3+BC vs chattering OFFLINE_SAC_50k vs sluggish Ind-PID)
    ax1 = axs[1]
    ax1.plot(t_hr, _arr("OFFLINE_SAC_50k", "fa_cmd_m3h"), color="#e377c2", lw=0.85, alpha=0.55, label=_lbl("OFFLINE_SAC_50k", "Offline-SAC 50k (无保守高频抽打)"))
    ax1.plot(t_hr, _arr("IndustrialPID_5m", "fa_cmd_m3h"), color="#1f77b4", lw=1.1, alpha=0.65, label="Ind-PID 5m 废酸指令")
    ax1.plot(t_hr, _arr("FeedforwardPID_5m", "fa_cmd_m3h"), color="#2ca02c", lw=1.25, alpha=0.85, label="StaticFF+PID 5m 废酸指令")
    ax1.plot(t_hr, _arr("OracleFFPID_5m", "fa_cmd_m3h"), color="#222222", lw=1.25, ls=":", alpha=0.9, label="Oracle 理想废酸指令")
    ax1.plot(t_hr, _arr("TD3_BC", "fa_cmd_m3h"), color="#d62728", lw=1.65, label="TD3+BC (MLP) 废酸指令")
    ax1.axvspan(zoom_window_hr[0], zoom_window_hr[1], color="#ffdf80", alpha=0.18, label=f"局部放大窗口 [{zoom_window_hr[0]:.0f}h, {zoom_window_hr[1]:.0f}h]")
    ax1.set_ylabel("总废酸指令 Fa (m³/h)")
    ax1.set_ylim(5.0, 268.0)
    ax1.set_xlim(0.0, float(t_hr.max()))
    ax1.legend(loc="upper right", ncol=3, fontsize=8.0, framealpha=0.9)
    ax1.grid(alpha=0.25)

    # Panel 3: Zoomed 10h actuation detail (shows OFFLINE_SAC bang-bang chatter vs smooth TD3+BC vs Oracle)
    ax2 = axs[2]
    m_z = (t_hr >= zoom_window_hr[0]) & (t_hr <= zoom_window_hr[1])
    tz = t_hr[m_z]
    ax2.plot(tz, _arr("OFFLINE_SAC_50k", "fa_cmd_m3h")[m_z], color="#e377c2", lw=1.35, alpha=0.85, label="Offline-SAC 50k (OOD 高估致阀门剧烈震荡)")
    ax2.plot(tz, _arr("LINEAR_TD3_BC", "fa_cmd_m3h")[m_z], color="#17becf", lw=1.3, ls="--", label="Linear-TD3+BC")
    ax2.plot(tz, _arr("FeedforwardPID_5m", "fa_cmd_m3h")[m_z], color="#2ca02c", lw=1.25, alpha=0.85, label="StaticFF+PID 5m")
    ax2.plot(tz, _arr("OracleFFPID_5m", "fa_cmd_m3h")[m_z], color="#222222", lw=1.4, ls=":", label="Oracle 上界")
    ax2.plot(tz, _arr("TD3_BC", "fa_cmd_m3h")[m_z], color="#d62728", lw=1.9, label="TD3+BC (MLP)")
    ax2.set_ylabel("局部放大 Fa (m³/h)")
    ax2.set_xlabel(f"局部细节时间窗口 ({zoom_window_hr[0]:.0f}h – {zoom_window_hr[1]:.0f}h，清晰对比阀门动作平滑度)")
    ax2.set_xlim(zoom_window_hr[0], zoom_window_hr[1])
    ax2.legend(loc="upper right", ncol=3, fontsize=8.0, framealpha=0.9)
    ax2.grid(alpha=0.25)

    # Panel 4: Calcine M_tot + Fsup surge
    ax3 = axs[3]
    m_tot = _arr("TD3_BC", "m1_true_th") + _arr("TD3_BC", "m2_true_th")
    fsup = _arr("TD3_BC", "fsup_true_m3h")
    l1 = ax3.plot(t_hr, m_tot, color="#8c564b", lw=1.6, label="总焙砂量 M_tot (t/h, 左轴)")
    ax3.set_ylabel("总焙砂 M_tot (t/h)", color="#8c564b")
    ax3.set_xlim(0.0, float(t_hr.max()))
    ax3.grid(alpha=0.25)
    ax3_r = ax3.twinx()
    l2 = ax3_r.plot(t_hr, fsup, color="#1f77b4", lw=1.35, alpha=0.9, label="酸浸上清 Fsup (m³/h, 右轴)")
    ax3_r.set_ylabel("酸上清 Fsup (m³/h)", color="#1f77b4")
    ax3.legend(l1 + l2, [x.get_label() for x in (l1 + l2)], loc="upper right", ncol=2, fontsize=8.2)

    # Panel 5: Fmix ON/OFF pump stops + total residence time tau
    ax4 = axs[4]
    fmix = _arr("TD3_BC", "fmix_true_m3h")
    fa_ex = _arr("TD3_BC", "fa_cmd_m3h")
    q_tot = np.maximum(150.0, fa_ex + fsup + fmix)
    tau_min = 900.0 / (q_tot / 60.0)
    l3 = ax4.plot(t_hr, fmix, color="#d95f02", lw=1.5, label="混合液 Fmix (m³/h，停泵清零, 左轴)")
    ax4.set_ylabel("混合液 Fmix (m³/h)", color="#d95f02")
    ax4.set_ylim(-10.0, max(210.0, float(fmix.max()) + 15.0))
    ax4.set_xlim(0.0, float(t_hr.max()))
    ax4.grid(alpha=0.25)
    ax4_r = ax4.twinx()
    l4 = ax4_r.plot(t_hr, tau_min, color="#7570b3", lw=1.35, ls="--", label="三槽总停留时间 τ (min, 右轴)")
    ax4_r.set_ylabel("总停留时间 τ (min)", color="#7570b3")
    ax4.legend(l3 + l4, [x.get_label() for x in (l3 + l4)], loc="upper right", ncol=2, fontsize=8.2)

    # Panel 6: Hidden non-stationary drifts Cf(t) & beta_sol(t)
    ax5 = axs[5]
    cf = _arr("TD3_BC", "cf_true_gl")
    beta = _arr("TD3_BC", "beta_sol_true") * 100.0
    l5 = ax5.plot(t_hr, cf, color="#6a3d9a", lw=1.55, label="隐藏废酸浓度 Cf(t) (g/L, 左轴)")
    ax5.set_ylabel("废酸浓度 Cf (g/L)", color="#6a3d9a")
    ax5.set_xlabel("连续生产时间 Time (hours，48h 零停机闭环评估段)")
    ax5.set_xlim(0.0, float(t_hr.max()))
    ax5.grid(alpha=0.25)
    ax5_r = ax5.twinx()
    l6 = ax5_r.plot(t_hr, beta, color="#b15928", lw=1.4, ls="--", label="隐藏可溶锌率 β_sol(t) (%, 右轴)")
    ax5_r.set_ylabel("可溶锌率 β_sol (%)", color="#b15928")
    ax5.legend(l5 + l6, [x.get_label() for x in (l5 + l6)], loc="upper right", ncol=2, fontsize=8.2)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=175)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    ckpt_root = root / "v21_pilot_out" / "checkpoints"
    fig_dir = root / "v21_pilot_out" / "figs"
    cfg = make_v21_config()

    res_s4 = _run_suite(cfg, ckpt_root, "S4_compound_stress", seed=2005)
    _plot_control_figure(
        res_s4,
        "V2.1 阶段 A 同分布复合冲击工况 48h 闭环控制对比 (Seed 2005, S4 Compound Stress)",
        fig_dir / "fig11_v21_s4_deep_dive.png",
        zoom_window_hr=(14.0, 24.0),
    )

    res_s5 = _run_suite(cfg, ckpt_root, "S5_ood_combined", seed=5003)
    _plot_control_figure(
        res_s5,
        "V2.1 阶段 A 分布外泛化工况 48h 闭环控制对比 (Seed 5003, S5 OOD: 0.82×槽容 + 极端矿酸批)",
        fig_dir / "fig12_v21_s5_ood_curves.png",
        zoom_window_hr=(20.0, 30.0),
    )
    print("Saved fig11_v21_s4_deep_dive.png & fig12_v21_s5_ood_curves.png cleanly.")


if __name__ == "__main__":
    main()
