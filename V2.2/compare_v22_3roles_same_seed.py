"""Same-seed (CRN) 120h closed-loop visual & quantitative comparison of the 3 V2.2 behavior policies.

Compares on the EXACT same exogenous disturbance realization, plant mismatch, initial state,
and deterministic 0-4h cut-head (`use_v22_fixed_cut_head=True`):
  - PoorStepLag_5m    (`PoorStepLag2DController`, nominal no-exploration baseline)
  - MediumStaticFF_5m (`MediumStaticFF2DController`, nominal no-exploration baseline)
  - GoodSpatialFF_5m  (`GoodSpatialFF2DController`, nominal no-exploration baseline)
  - OracleFFPID_5m    (privileged 2D cascade upper bound reference)

Outputs (saved to `V2.2/figs/v2_2_3roles_crn_seed<SEED>/`):
  1. `fig_crn_seed<SEED>_120h_overview.png`   — 0..124h 6-panel synchronized overview
  2. `fig_crn_seed<SEED>_key_events_zoom.png` — 3x3 local zoom on R4a, R4b, and largest Cf batch switch
  3. `crn_seed<SEED>_metrics.csv`             — global + per-regime metrics table
  4. `crn_seed<SEED>_summary.json`            — full metrics + zero-error CRN alignment audit
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT_V22 = Path(__file__).resolve().parent
if str(ROOT_V22) not in sys.path:
    sys.path.insert(0, str(ROOT_V22))

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "WenQuanYi Zen Hei",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

from closed_loop_eval import _make_baseline_ctrl, run_oracle_2d_episode_loop
from config import make_v22_2d_config
from disturbances import REGIME_ID_TO_NAME
from multi_rate_env import MultiRateLeachEnv, evaluate_5min_episode_metrics
from seed_manifest import load_seed_manifest

REGIME_ZH: dict[int, str] = {
    1: "R1 常规双槽",
    2: "R2 低负荷大滞后",
    3: "R3 高负荷三槽全开",
    4: "R4a 等总量切槽",
    5: "R4b 混合液停泵",
}
REGIME_COLORS: dict[int, str] = {
    1: "#d9f0d3",
    2: "#bae6fd",
    3: "#ddd6fe",
    4: "#fde047",
    5: "#fecaca",
}

METHODS: list[tuple[str, str, str, str, float]] = [
    # (ctrl_kind, display_zh, color, linestyle, linewidth)
    ("PoorStepLag_5m", "Manual: 熟练事件触发人工 (15-25m/±0.18/ΔM≥3.8)", "#dc2626", "-", 1.50),
    ("MediumStaticFF_5m", "Medium: 标称静态前馈 (MediumStaticFF)", "#2563eb", "-", 1.45),
    ("GoodSpatialFF_5m", "Good: 空间快调前馈 (GoodSpatialFF)", "#16a34a", "-", 1.55),
    ("OracleFFPID_5m", "Oracle: 全状态级联上限 (参考)", "#334155", "--", 1.15),
]

EXOGENOUS_CHECK_KEYS: tuple[str, ...] = (
    "m1_true_th",
    "m2_true_th",
    "m3_true_th",
    "fsup_true_m3h",
    "fmix_true_m3h",
    "cf_true_gl",
    "beta_sol_true",
    "csup_true_gl",
    "cmix_true_gl",
    "temp_true_c",
    "f_unmeas_true_m3h",
    "regime_id",
)


def _run_one_method(seed: int, ctrl_kind: str) -> dict[str, Any]:
    cfg = make_v22_2d_config(enable_secondary_disturbances=True)
    pc = cfg.plant
    env = MultiRateLeachEnv(cfg)
    obs0, r_info = env.reset(seed=int(seed))

    snap_t4_plant_state = env.base_env.plant.state.copy()
    snap_t4_obs_flat = obs0["flat"].copy()
    snap_t4_fa2d_cmd0 = np.asarray(r_info["fa2d_cmd0"], dtype=np.float64).copy()
    pre_diags = list(r_info["pre_cut_diagnostics"])

    if ctrl_kind == "OracleFFPID_5m":
        diag_kept, obs_ret, cmd_deltas = run_oracle_2d_episode_loop(env, cfg)
    else:
        ctrl = _make_baseline_ctrl(ctrl_kind, cfg, episode_seed=int(seed))
        ctrl.reset(seed=int(seed) * 31 + 17)
        ctrl.bumpless_init(
            r_info["fa2d_cmd0"],
            r_info["obs_1min"],
            r_info["warmup_obs_1min_seq"],
            dt_min_ref=env.decision_minutes,
        )
        cur_obs_1m = r_info["obs_1min"]
        obs_ret = 0.0
        cmd_deltas = []
        for _ in range(env.episode_steps):
            fa2d_req = ctrl.decide(cur_obs_1m, dt_min=env.decision_minutes)
            _, r_k, _, _, s_info = env.step(fa2d_req)
            for o1 in s_info["obs_1min_seq"]:
                ctrl.observe_minute(o1)
            cur_obs_1m = s_info["obs_1min"]
            obs_ret += float(r_k)
            cmd_deltas.append(float(s_info["cmd_delta_m3h"]))
        diag_kept = env.get_diagnostics()

    kpis = evaluate_5min_episode_metrics(
        diag_kept,
        obs_ret,
        cmd_deltas,
        fa_min_m3h=pc.fa_min_m3h,
        fa_max_m3h=pc.fa_max_m3h,
        fa1_bounds_m3h=pc.fa1_bounds_m3h,
        fa2_bounds_m3h=pc.fa2_bounds_m3h,
    )

    # Extra per-regime breakdown (OOB%, OAR%, UAR%, RMSE_325, hours)
    ph_arr = np.array([float(d["pH3_true"]) for d in diag_kept], dtype=np.float64)
    reg_arr = np.array([int(d["regime_id"]) for d in diag_kept], dtype=np.int32)
    per_regime: dict[str, dict[str, float]] = {}
    for rid in (1, 2, 3, 4, 5):
        rname = REGIME_ID_TO_NAME[rid]
        m = reg_arr == rid
        cnt = int(np.sum(m))
        if cnt > 0:
            ph_r = ph_arr[m]
            per_regime[rname] = {
                "hours": cnt / 60.0,
                "oob_pct": float(100.0 * np.mean((ph_r < 3.0) | (ph_r > 3.5))),
                "oar_pct": float(100.0 * np.mean(ph_r < 3.0)),
                "uar_pct": float(100.0 * np.mean(ph_r > 3.5)),
                "rmse_325": float(np.sqrt(np.mean((ph_r - 3.25) ** 2))),
            }
        else:
            per_regime[rname] = {"hours": 0.0, "oob_pct": float("nan"), "oar_pct": float("nan"), "uar_pct": float("nan"), "rmse_325": float("nan")}

    return {
        "ctrl_kind": ctrl_kind,
        "pre_diags": pre_diags,
        "diag_kept": diag_kept,
        "kpis": kpis,
        "per_regime": per_regime,
        "t4_plant_state": snap_t4_plant_state,
        "t4_obs_flat": snap_t4_obs_flat,
        "t4_fa2d_cmd0": snap_t4_fa2d_cmd0,
    }


def _verify_crn_alignment(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ref_name = METHODS[0][0]
    ref = runs[ref_name]
    report: dict[str, Any] = {
        "reference": ref_name,
        "t4_handover_max_abs_err": {},
        "exogenous_7200m_max_abs_err": {},
        "all_exact_zero": True,
    }
    for kind, run in runs.items():
        if kind == ref_name:
            continue
        e_state = float(np.max(np.abs(run["t4_plant_state"] - ref["t4_plant_state"])))
        e_obs = float(np.max(np.abs(run["t4_obs_flat"] - ref["t4_obs_flat"])))
        e_cmd0 = float(np.max(np.abs(run["t4_fa2d_cmd0"] - ref["t4_fa2d_cmd0"])))
        report["t4_handover_max_abs_err"][kind] = {
            "plant_state_24d": e_state,
            "obs_window_160d": e_obs,
            "fa2d_cmd0": e_cmd0,
        }
        if max(e_state, e_obs, e_cmd0) > 0.0:
            report["all_exact_zero"] = False

        exo_errs: dict[str, float] = {}
        for key in EXOGENOUS_CHECK_KEYS:
            a = np.array([float(d[key]) for d in ref["diag_kept"]], dtype=np.float64)
            b = np.array([float(d[key]) for d in run["diag_kept"]], dtype=np.float64)
            err = float(np.max(np.abs(a - b)))
            exo_errs[key] = err
            if err > 0.0:
                report["all_exact_zero"] = False
        report["exogenous_7200m_max_abs_err"][kind] = exo_errs
    return report


def _find_contiguous_spans(t_hr: np.ndarray, reg_arr: np.ndarray) -> list[tuple[float, float, int, int, int]]:
    spans: list[tuple[float, float, int, int, int]] = []
    cur = int(reg_arr[0])
    s_i = 0
    for i in range(1, len(reg_arr)):
        if int(reg_arr[i]) != cur:
            spans.append((float(t_hr[s_i]), float(t_hr[i - 1]), cur, s_i, i - 1))
            cur = int(reg_arr[i])
            s_i = i
    spans.append((float(t_hr[s_i]), float(t_hr[-1]), cur, s_i, len(reg_arr) - 1))
    return spans


def _plot_overview(seed: int, runs: dict[str, dict[str, Any]], out_path: Path) -> None:
    ref = runs[METHODS[0][0]]
    pre = ref["pre_diags"]
    kept_ref = ref["diag_kept"]
    cut_min = len(pre)
    cut_hr = cut_min / 60.0

    t_pre = np.arange(1, cut_min + 1, dtype=np.float64) / 60.0
    t_kept = cut_hr + np.arange(1, len(kept_ref) + 1, dtype=np.float64) / 60.0
    t_all = np.concatenate([t_pre, t_kept])
    reg_kept = np.array([int(d["regime_id"]) for d in kept_ref], dtype=np.int32)
    spans = _find_contiguous_spans(t_kept, reg_kept)

    fig, axs = plt.subplots(
        6,
        1,
        figsize=(17.6, 18.6),
        sharex=True,
        gridspec_kw={"height_ratios": [2.25, 1.45, 1.45, 1.20, 1.15, 1.15]},
    )

    start_ph = float(kept_ref[0]["pH3_true"])
    for idx_ax, ax in enumerate(axs):
        ax.axvspan(
            0.0,
            cut_hr,
            facecolor="#cbd5e1",
            alpha=0.45,
            hatch="///",
            edgecolor="#64748b",
            lw=0.6,
            zorder=1,
            label="0–4h 固定无探索切头段 (同一起跑线)" if idx_ax == 0 else None,
        )
        ax.axvline(
            cut_hr,
            color="#111827",
            lw=1.8,
            ls="--",
            zorder=10,
            label=f"t=4h 同步接管点 (pH3={start_ph:.2f})" if idx_ax == 0 else None,
        )
        if idx_ax in (0, 2, 3, 4):
            for t0_s, t1_s, rid, _, _ in spans:
                if rid in (4, 5):
                    ax.axvspan(
                        t0_s,
                        t1_s,
                        facecolor=REGIME_COLORS[rid],
                        alpha=0.28,
                        edgecolor="#d97706" if rid == 4 else "#dc2626",
                        lw=0.8,
                        ls="-.",
                        zorder=1,
                    )

    # ---- Panel 1: pH3_true comparison ----
    ax0 = axs[0]
    for t0_s, t1_s, rid, _, _ in spans:
        ax0.axvspan(t0_s, t1_s, facecolor=REGIME_COLORS[rid], alpha=0.35, zorder=0)
        if (t1_s - t0_s) >= 2.2:
            ax0.text(
                0.5 * (t0_s + t1_s),
                3.84,
                REGIME_ID_TO_NAME[rid],
                ha="center",
                va="top",
                fontsize=8.5,
                fontweight="bold",
                color="#1f2937",
            )
    ax0.axhspan(3.0, 3.5, facecolor="#86efac", alpha=0.14, zorder=1)
    ax0.axhline(3.25, color="#0f172a", lw=0.8, ls=":", alpha=0.6, zorder=2)
    ax0.axhline(3.0, color="#dc2626", lw=0.95, ls="--", alpha=0.75, zorder=2)
    ax0.axhline(3.5, color="#ea580c", lw=0.95, ls="--", alpha=0.75, zorder=2)

    pre_ph = np.array([float(d["pH3_true"]) for d in pre], dtype=np.float64)
    ax0.plot(t_pre, pre_ph, color="#64748b", lw=1.4, zorder=4)

    for kind, label_zh, color, ls, lw in METHODS:
        ph_k = np.array([float(d["pH3_true"]) for d in runs[kind]["diag_kept"]], dtype=np.float64)
        kp = runs[kind]["kpis"]
        ax0.plot(
            t_kept,
            ph_k,
            color=color,
            ls=ls,
            lw=lw,
            alpha=0.92 if kind != "OracleFFPID_5m" else 0.85,
            zorder=6 if kind != "OracleFFPID_5m" else 5,
            label=f"{label_zh} | OOB={kp['OOB_pct']:.1f}% | RMSE={kp['RMSE_325']:.3f} | 步均回报={kp['Avg_Step_Return']:+.3f}",
        )

    ax0.set_ylim(2.45, 3.92)
    ax0.set_ylabel("3# 出口真实 pH3", fontsize=10.5, fontweight="bold")
    ax0.grid(True, alpha=0.25, ls="--")
    h0, l0 = ax0.get_legend_handles_labels()
    present_rids = sorted(int(r) for r in np.unique(reg_kept))
    reg_patches = [
        Patch(facecolor=REGIME_COLORS[r], alpha=0.55, edgecolor="#64748b", label=REGIME_ZH[r])
        for r in present_rids
    ]
    ax0.legend(
        handles=h0 + reg_patches,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=8.3,
        framealpha=0.95,
    )

    # ---- Panel 2: Total acid command Fa_tot = Fa1 + Fa2 ----
    ax1 = axs[1]
    pre_fatot = np.array([float(d["fa_cmd_m3h"]) for d in pre], dtype=np.float64)
    ax1.plot(t_pre, pre_fatot, color="#64748b", lw=1.2)
    for kind, label_zh, color, ls, lw in METHODS:
        ft = np.array([float(d["fa_cmd_m3h"]) for d in runs[kind]["diag_kept"]], dtype=np.float64)
        kp = runs[kind]["kpis"]
        ax1.plot(
            t_kept,
            ft,
            color=color,
            ls=ls,
            lw=lw * 0.92,
            alpha=0.90,
            label=f"{label_zh.split(':')[0]} (均步变 ΔFa={kp['Mean_step_dFa_cmd']:.2f} m³/h)",
        )
    ax1.set_ylabel("总废酸指令 Fa1+Fa2\n(m³/h)", fontsize=10.0, fontweight="bold")
    ax1.grid(True, alpha=0.25, ls="--")
    ax1.legend(loc="upper right", ncol=4, fontsize=8.5, framealpha=0.92)

    # ---- Panel 3: 2# Trim Valve Fa2_cmd ----
    ax2 = axs[2]
    pre_fa2 = np.array([float(d["fa2_cmd_m3h"]) for d in pre], dtype=np.float64)
    ax2.plot(t_pre, pre_fa2, color="#64748b", lw=1.2)
    for kind, label_zh, color, ls, lw in METHODS:
        f2 = np.array([float(d["fa2_cmd_m3h"]) for d in runs[kind]["diag_kept"]], dtype=np.float64)
        kp = runs[kind]["kpis"]
        ax2.plot(
            t_kept,
            f2,
            color=color,
            ls=ls,
            lw=lw * 0.92,
            alpha=0.90,
            label=f"{label_zh.split(':')[0]} (Fa1均值占比={100*kp['Fa1_Share_mean']:.1f}%, Fa2零关断={kp['Fa2_Zero_pct']:.1f}%)",
        )
    ax2.set_ylabel("2# 快调阀指令 Fa2\n(m³/h)", fontsize=10.0, fontweight="bold")
    ax2.grid(True, alpha=0.25, ls="--")
    ax2.legend(loc="upper right", ncol=2, fontsize=8.4, framealpha=0.92)

    # ---- Panel 4: Shared Calcine Feeds M1, M2, M3, M_tot ----
    ax3 = axs[3]
    raw_all = pre + kept_ref
    m1_all = np.array([float(d["m1_true_th"]) for d in raw_all], dtype=np.float64)
    m2_all = np.array([float(d["m2_true_th"]) for d in raw_all], dtype=np.float64)
    m3_all = np.array([float(d["m3_true_th"]) for d in raw_all], dtype=np.float64)
    mt_all = np.array([float(d["m_tot_true_th"]) for d in raw_all], dtype=np.float64)
    ax3.plot(t_all, mt_all, color="#111827", lw=1.35, ls="--", label="总焙砂 M_tot = M1+M2+M3 (R4a 严格守恒)")
    ax3.plot(t_all, m1_all, color="#92400e", lw=1.25, label="1# 焙砂 M1 (t/h)")
    ax3.plot(t_all, m2_all, color="#15803d", lw=1.25, label="2# 焙砂 M2 (t/h)")
    ax3.fill_between(t_all, 0.0, m3_all, color="#a855f7", alpha=0.22)
    ax3.plot(t_all, m3_all, color="#7e22ce", lw=1.40, label="3# 直投焙砂 M3 (R3全开 + R4a切槽)")
    ax3.set_ylabel("共享外生焙砂给料\n(t/h)", fontsize=10.0, fontweight="bold")
    ax3.grid(True, alpha=0.25, ls="--")
    ax3.legend(loc="upper right", ncol=4, fontsize=8.5, framealpha=0.92)

    # ---- Panel 5: Shared Liquid Feeds Fsup, Fmix ----
    ax4 = axs[4]
    fsup_all = np.array([float(d["fsup_true_m3h"]) for d in raw_all], dtype=np.float64)
    fmix_all = np.array([float(d["fmix_true_m3h"]) for d in raw_all], dtype=np.float64)
    ax4.plot(t_all, fsup_all, color="#0284c7", lw=1.35, label="酸浸上清液 Fsup (m³/h)")
    ax4.plot(t_all, fmix_all, color="#ea580c", lw=1.35, label="混合液 Fmix (m³/h，R4b 停泵归零)")
    ax4.set_ylabel("共享外生液路流量\n(m³/h)", fontsize=10.0, fontweight="bold")
    ax4.grid(True, alpha=0.25, ls="--")
    ax4.legend(loc="upper right", ncol=2, fontsize=8.8, framealpha=0.92)

    # ---- Panel 6: Shared Primary Latent Variables Cf & beta_sol ----
    ax5 = axs[5]
    cf_all = np.array([float(d["cf_true_gl"]) for d in raw_all], dtype=np.float64)
    bt_all = 100.0 * np.array([float(d["beta_sol_true"]) for d in raw_all], dtype=np.float64)
    l_cf = ax5.plot(t_all, cf_all, color="#7c3aed", lw=1.50, label="主隐变量: 废酸游离酸浓度 Cf(t) (g/L, 左轴)")
    ax5.axhline(170.0, color="#7c3aed", lw=0.7, ls=":", alpha=0.5)
    ax5.set_ylabel("废酸浓度 Cf (g/L)", fontsize=10.0, fontweight="bold", color="#7c3aed")
    ax5.set_ylim(140.0, 200.0)
    ax5.grid(True, alpha=0.25, ls="--")

    ax5r = ax5.twinx()
    l_bt = ax5r.plot(t_all, bt_all, color="#b45309", lw=1.40, ls="--", label="主隐变量: 焙砂可溶锌率 β_sol(t) (%, 右轴)")
    ax5r.axhline(91.0, color="#b45309", lw=0.7, ls=":", alpha=0.5)
    ax5r.set_ylabel("可溶锌率 β_sol (%)", fontsize=10.0, fontweight="bold", color="#b45309")
    ax5r.set_ylim(85.5, 95.5)

    lines5 = l_cf + l_bt
    ax5.legend(lines5, [ln.get_label() for ln in lines5], loc="upper right", ncol=2, fontsize=8.6, framealpha=0.92)

    ax5.set_xlabel("总仿真时间 Time (hours; 0–4h 固定切头同起点 | 4–124h 为 120h 正式同扰动闭环对比)", fontsize=10.8, fontweight="bold")
    ax5.set_xlim(0.0, 124.0)
    ax5.set_xticks(np.arange(0, 125, 8))

    kp_p = runs["PoorStepLag_5m"]["kpis"]
    kp_m = runs["MediumStaticFF_5m"]["kpis"]
    kp_g = runs["GoodSpatialFF_5m"]["kpis"]
    kp_o = runs["OracleFFPID_5m"]["kpis"]
    reg_tag = "+".join(REGIME_ID_TO_NAME[r] for r in present_rids)
    week_kind = "全工况校准周" if len(present_rids) == 5 else f"纯宏观三工况周 (仅含 {reg_tag})"
    fig.suptitle(
        f"V2.2-2D 同种子同扰动 (CRN) 120h 三档行为策略全景对比  |  {week_kind} Seed {seed}\n"
        f"真值越界率 OOB: Manual={kp_p['OOB_pct']:.1f}%  |  Medium={kp_m['OOB_pct']:.1f}%  |  Good={kp_g['OOB_pct']:.1f}%  |  Oracle={kp_o['OOB_pct']:.2f}%  "
        f"(全部 12 项外生扰动与 t=4h 接管初态偏差 = 0.0)",
        fontsize=12.8,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.960))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _select_macro_r123_windows(diag_kept: list[dict[str, Any]]) -> list[dict[str, Any]]:
    t_kept = 4.0 + np.arange(1, len(diag_kept) + 1, dtype=np.float64) / 60.0
    reg_kept = np.array([int(d["regime_id"]) for d in diag_kept], dtype=np.int32)
    spans = _find_contiguous_spans(t_kept, reg_kept)

    windows: list[dict[str, Any]] = []
    for rid, tag, action_mode in (
        (1, "R1 常规双槽", "fa_tot"),
        (2, "R2 低负荷大滞后", "fa_tot"),
        (3, "R3 高负荷三槽全开", "fa2"),
    ):
        cand = [s for s in spans if s[2] == rid]
        if not cand:
            continue
        best = max(cand, key=lambda s: (s[1] - s[0]))
        t0 = max(4.0, best[0] - 2.0)
        t1 = min(124.0, best[1] + 2.0)
        windows.append(
            {
                "kind": f"R{rid}",
                "rid": rid,
                "title": f"{tag} ({best[0]:.1f}–{best[1]:.1f}h，持续 {best[1]-best[0]:.1f}h)",
                "t0": t0,
                "t1": t1,
                "ev0": best[0],
                "ev1": best[1],
                "action_mode": action_mode,
            }
        )
    return windows


def _plot_macro_r123_zoom(seed: int, runs: dict[str, dict[str, Any]], out_path: Path) -> list[dict[str, Any]]:
    kept_ref = runs[METHODS[0][0]]["diag_kept"]
    t_kept = 4.0 + np.arange(1, len(kept_ref) + 1, dtype=np.float64) / 60.0
    events = _select_macro_r123_windows(kept_ref)

    fig, axs = plt.subplots(
        3,
        len(events),
        figsize=(18.5, 11.2),
        gridspec_kw={"height_ratios": [1.45, 1.15, 1.05]},
    )

    for col, ev in enumerate(events):
        t0, t1, ev0, ev1 = ev["t0"], ev["t1"], ev["ev0"], ev["ev1"]
        mask = (t_kept >= t0) & (t_kept <= t1)
        ev_mask = (t_kept >= ev0) & (t_kept <= ev1)
        t_sub = t_kept[mask]
        rid = int(ev["rid"])

        for row in range(3):
            axs[row, col].axvspan(ev0, ev1, facecolor=REGIME_COLORS[rid], alpha=0.35, zorder=0)
            axs[row, col].axvline(ev0, color="#64748b", lw=0.9, ls=":", zorder=2)
            axs[row, col].axvline(ev1, color="#64748b", lw=0.9, ls=":", zorder=2)
            axs[row, col].set_xlim(t0, t1)
            axs[row, col].grid(True, alpha=0.25, ls="--")

        ax_ph = axs[0, col]
        ax_ph.axhspan(3.0, 3.5, facecolor="#86efac", alpha=0.14, zorder=1)
        ax_ph.axhline(3.25, color="#0f172a", lw=0.8, ls=":", alpha=0.6)
        ax_ph.axhline(3.0, color="#dc2626", lw=0.9, ls="--", alpha=0.75)
        ax_ph.axhline(3.5, color="#ea580c", lw=0.9, ls="--", alpha=0.75)
        for kind, label_zh, color, ls, lw in METHODS:
            ph_all_m = np.array([float(d["pH3_true"]) for d in runs[kind]["diag_kept"]], dtype=np.float64)
            ph_sub = ph_all_m[mask]
            ph_ev = ph_all_m[ev_mask]
            oob_ev = float(100.0 * np.mean((ph_ev < 3.0) | (ph_ev > 3.5)))
            ax_ph.plot(
                t_sub,
                ph_sub,
                color=color,
                ls=ls,
                lw=lw * 1.1,
                label=f"{label_zh.split(':')[0]} (该段OOB={oob_ev:.1f}%)",
            )
        ax_ph.set_ylim(2.42, 3.84)
        ax_ph.set_title(ev["title"], fontsize=11.0, fontweight="bold")
        if col == 0:
            ax_ph.set_ylabel("3# 出口真实 pH3", fontsize=10.2, fontweight="bold")
        ax_ph.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

        ax_act = axs[1, col]
        for kind, label_zh, color, ls, lw in METHODS:
            key_act = "fa2_cmd_m3h" if ev["action_mode"] == "fa2" else "fa_cmd_m3h"
            y_sub = np.array([float(d[key_act]) for d in runs[kind]["diag_kept"]], dtype=np.float64)[mask]
            ax_act.plot(t_sub, y_sub, color=color, ls=ls, lw=lw * 1.05, label=label_zh.split(":")[0])
        ax_act.set_ylabel(
            "2# 快调阀 Fa2 (m³/h)" if ev["action_mode"] == "fa2" else "总废酸指令 Fa1+Fa2 (m³/h)",
            fontsize=10.0,
            fontweight="bold",
        )
        ax_act.legend(loc="best", ncol=2, fontsize=8.0, framealpha=0.90)

        ax_d = axs[2, col]
        m1_s = np.array([float(d["m1_true_th"]) for d in kept_ref], dtype=np.float64)[mask]
        m2_s = np.array([float(d["m2_true_th"]) for d in kept_ref], dtype=np.float64)[mask]
        m3_s = np.array([float(d["m3_true_th"]) for d in kept_ref], dtype=np.float64)[mask]
        mt_s = np.array([float(d["m_tot_true_th"]) for d in kept_ref], dtype=np.float64)[mask]
        cf_s = np.array([float(d["cf_true_gl"]) for d in kept_ref], dtype=np.float64)[mask]
        l1 = ax_d.plot(t_sub, mt_s, color="#111827", lw=1.35, ls="--", label="总矿 M_tot (左)")
        l2 = ax_d.plot(t_sub, m1_s, color="#92400e", lw=1.15, label="M1")
        l3 = ax_d.plot(t_sub, m2_s, color="#15803d", lw=1.15, label="M2")
        l4 = ax_d.plot(t_sub, m3_s, color="#7e22ce", lw=1.40, label="M3")
        ax_d.set_ylabel("焙砂给料 (t/h)", fontsize=10.0, fontweight="bold")
        ax_dr = ax_d.twinx()
        l5 = ax_dr.plot(t_sub, cf_s, color="#7c3aed", lw=1.30, ls=":", alpha=0.85, label="隐变量 Cf (g/L, 右)")
        ax_dr.set_ylabel("Cf (g/L)", fontsize=9.2, color="#7c3aed")
        ax_dr.set_ylim(142.0, 198.0)
        lines = l1 + l2 + l3 + l4 + l5
        ax_d.legend(lines, [x.get_label() for x in lines], loc="lower left", ncol=2, fontsize=7.6, framealpha=0.90)
        ax_d.set_xlabel("仿真时间 Time (hours)", fontsize=10.0, fontweight="bold")

    fig.suptitle(
        f"V2.2-2D 宏观三工况 (R1 常规 / R2 低负荷 / R3 高负荷) 同扰动分段对比 (Seed {seed})",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return events


def _select_key_event_windows(diag_kept: list[dict[str, Any]]) -> list[dict[str, Any]]:
    t_kept = 4.0 + np.arange(1, len(diag_kept) + 1, dtype=np.float64) / 60.0
    reg_kept = np.array([int(d["regime_id"]) for d in diag_kept], dtype=np.int32)
    cf_kept = np.array([float(d["cf_true_gl"]) for d in diag_kept], dtype=np.float64)
    spans = _find_contiguous_spans(t_kept, reg_kept)

    # 1. Pick longest R4a event (avoiding edge clipping)
    r4a_spans = [s for s in spans if s[2] == 4]
    r4a_best = max(r4a_spans, key=lambda s: (s[1] - s[0]))
    win_r4a = {
        "kind": "R4a",
        "title": f"事件 A: R4a 等总量跨槽切槽 ({r4a_best[0]:.1f}–{r4a_best[1]:.1f}h)",
        "t0": max(4.0, r4a_best[0] - 2.0),
        "t1": min(124.0, r4a_best[1] + 2.5),
        "ev0": r4a_best[0],
        "ev1": r4a_best[1],
        "action_mode": "fa2",
    }

    # 2. Pick cleanest interior R4b event (non-boundary-clipped, minimal Cf switch confounding inside event)
    r4b_spans = [s for s in spans if s[2] == 5]
    r4b_interior = [s for s in r4b_spans if s[0] >= 6.0 and s[1] <= 120.5]
    r4b_pool = r4b_interior if r4b_interior else r4b_spans

    def _cf_span_ptp(s: tuple[float, float, int, int, int]) -> float:
        m_c = (t_kept >= max(4.0, s[0] - 1.5)) & (t_kept <= min(124.0, s[1] + 1.5))
        return float(np.ptp(cf_kept[m_c]))

    r4b_best = min(r4b_pool, key=_cf_span_ptp)
    win_r4b = {
        "kind": "R4b",
        "title": f"事件 B: R4b 混合液停泵冲击 ({r4b_best[0]:.1f}–{r4b_best[1]:.1f}h)",
        "t0": max(4.0, r4b_best[0] - 2.0),
        "t1": min(124.0, r4b_best[1] + 3.0),
        "ev0": r4b_best[0],
        "ev1": r4b_best[1],
        "action_mode": "fa_tot",
    }

    # 3. Pick largest 50-min Cf batch switch inside [8h, 116h]
    d_cf = np.abs(cf_kept[50:] - cf_kept[:-50])
    valid_lo = 240  # >= 8h
    valid_hi = len(d_cf) - 480  # <= 116h
    best_idx = int(valid_lo + np.argmax(d_cf[valid_lo:valid_hi]))
    t_sw_start = float(t_kept[best_idx])
    t_sw_end = float(t_kept[best_idx + 50])
    cf_before = float(cf_kept[best_idx])
    cf_after = float(cf_kept[best_idx + 50])
    win_cf = {
        "kind": "Cf_switch",
        "title": f"事件 C: 隐变量 Cf 换批跃变 ({cf_before:.0f}→{cf_after:.0f} g/L @ {t_sw_start:.1f}h)",
        "t0": max(4.0, t_sw_start - 2.0),
        "t1": min(124.0, t_sw_end + 8.0),
        "ev0": t_sw_start,
        "ev1": t_sw_end,
        "action_mode": "fa_tot",
    }
    return [win_r4a, win_r4b, win_cf]


def _plot_key_events_zoom(seed: int, runs: dict[str, dict[str, Any]], out_path: Path) -> list[dict[str, Any]]:
    kept_ref = runs[METHODS[0][0]]["diag_kept"]
    t_kept = 4.0 + np.arange(1, len(kept_ref) + 1, dtype=np.float64) / 60.0
    events = _select_key_event_windows(kept_ref)

    fig, axs = plt.subplots(
        3,
        3,
        figsize=(18.5, 11.2),
        gridspec_kw={"height_ratios": [1.45, 1.15, 1.05]},
    )

    for col, ev in enumerate(events):
        t0, t1, ev0, ev1 = ev["t0"], ev["t1"], ev["ev0"], ev["ev1"]
        mask = (t_kept >= t0) & (t_kept <= t1)
        t_sub = t_kept[mask]

        # Highlight event span across all 3 rows
        span_color = "#fde047" if ev["kind"] == "R4a" else ("#fecaca" if ev["kind"] == "R4b" else "#ddd6fe")
        for row in range(3):
            axs[row, col].axvspan(ev0, ev1, facecolor=span_color, alpha=0.35, zorder=0)
            axs[row, col].axvline(ev0, color="#64748b", lw=0.9, ls=":", zorder=2)
            axs[row, col].axvline(ev1, color="#64748b", lw=0.9, ls=":", zorder=2)
            axs[row, col].set_xlim(t0, t1)
            axs[row, col].grid(True, alpha=0.25, ls="--")

        # Row 0: pH3_true
        ax_ph = axs[0, col]
        ax_ph.axhspan(3.0, 3.5, facecolor="#86efac", alpha=0.16, zorder=1)
        ax_ph.axhline(3.25, color="#0f172a", lw=0.8, ls=":", alpha=0.6)
        ax_ph.axhline(3.0, color="#dc2626", lw=0.9, ls="--", alpha=0.75)
        ax_ph.axhline(3.5, color="#ea580c", lw=0.9, ls="--", alpha=0.75)
        for kind, label_zh, color, ls, lw in METHODS:
            ph_sub = np.array([float(d["pH3_true"]) for d in runs[kind]["diag_kept"]], dtype=np.float64)[mask]
            oob_win = float(100.0 * np.mean((ph_sub < 3.0) | (ph_sub > 3.5)))
            ax_ph.plot(
                t_sub,
                ph_sub,
                color=color,
                ls=ls,
                lw=lw * 1.1,
                label=f"{label_zh.split(':')[0]} (段内OOB={oob_win:.1f}%)",
            )
        ax_ph.set_ylim(2.42, 3.84)
        ax_ph.set_title(ev["title"], fontsize=11.0, fontweight="bold")
        if col == 0:
            ax_ph.set_ylabel("3# 出口真实 pH3", fontsize=10.2, fontweight="bold")
        ax_ph.legend(loc="lower right" if col != 1 else "lower left", fontsize=8.0, framealpha=0.92)

        # Row 1: Control action (Fa2 for R4a; Fa_tot for R4b & Cf_switch)
        ax_act = axs[1, col]
        for kind, label_zh, color, ls, lw in METHODS:
            if ev["action_mode"] == "fa2":
                y_sub = np.array([float(d["fa2_cmd_m3h"]) for d in runs[kind]["diag_kept"]], dtype=np.float64)[mask]
            else:
                y_sub = np.array([float(d["fa_cmd_m3h"]) for d in runs[kind]["diag_kept"]], dtype=np.float64)[mask]
            ax_act.plot(t_sub, y_sub, color=color, ls=ls, lw=lw * 1.05, label=label_zh.split(":")[0])
        if ev["action_mode"] == "fa2":
            ax_act.set_ylabel("2# 快调阀 Fa2 (m³/h)", fontsize=10.0, fontweight="bold")
        else:
            ax_act.set_ylabel("总废酸指令 Fa1+Fa2 (m³/h)", fontsize=10.0, fontweight="bold")
        ax_act.legend(loc="best", ncol=2, fontsize=8.0, framealpha=0.90)

        # Row 2: Shared driving disturbance
        ax_d = axs[2, col]
        if ev["kind"] == "R4a":
            m1_s = np.array([float(d["m1_true_th"]) for d in kept_ref], dtype=np.float64)[mask]
            m2_s = np.array([float(d["m2_true_th"]) for d in kept_ref], dtype=np.float64)[mask]
            m3_s = np.array([float(d["m3_true_th"]) for d in kept_ref], dtype=np.float64)[mask]
            mt_s = np.array([float(d["m_tot_true_th"]) for d in kept_ref], dtype=np.float64)[mask]
            ax_d.plot(t_sub, mt_s, color="#111827", lw=1.35, ls="--", label="总矿 M_tot (守恒)")
            ax_d.plot(t_sub, m1_s, color="#92400e", lw=1.25, label="M1")
            ax_d.plot(t_sub, m2_s, color="#15803d", lw=1.25, label="M2")
            ax_d.plot(t_sub, m3_s, color="#7e22ce", lw=1.55, label="M3 (3#直投)")
            ax_d.set_ylabel("焙砂给料 (t/h)", fontsize=10.0, fontweight="bold")
            ax_d.legend(loc="center right", ncol=2, fontsize=8.0, framealpha=0.92)
        elif ev["kind"] == "R4b":
            fs_s = np.array([float(d["fsup_true_m3h"]) for d in kept_ref], dtype=np.float64)[mask]
            fm_s = np.array([float(d["fmix_true_m3h"]) for d in kept_ref], dtype=np.float64)[mask]
            ax_d.plot(t_sub, fs_s, color="#0284c7", lw=1.55, label="上清液 Fsup")
            ax_d.plot(t_sub, fm_s, color="#ea580c", lw=1.55, label="混合液 Fmix (停泵归零)")
            ax_d.set_ylabel("液路流量 (m³/h)", fontsize=10.0, fontweight="bold")
            ax_d.legend(loc="center right", fontsize=8.2, framealpha=0.92)
        else:
            cf_s = np.array([float(d["cf_true_gl"]) for d in kept_ref], dtype=np.float64)[mask]
            bt_s = 100.0 * np.array([float(d["beta_sol_true"]) for d in kept_ref], dtype=np.float64)[mask]
            l1 = ax_d.plot(t_sub, cf_s, color="#7c3aed", lw=1.60, label="Cf (g/L, 左)")
            ax_d.set_ylabel("废酸浓度 Cf (g/L)", fontsize=10.0, fontweight="bold", color="#7c3aed")
            ax_dr = ax_d.twinx()
            l2 = ax_dr.plot(t_sub, bt_s, color="#b45309", lw=1.40, ls="--", label="β_sol (%, 右)")
            ax_dr.set_ylabel("可溶锌率 β_sol (%)", fontsize=9.5, fontweight="bold", color="#b45309")
            ax_d.legend(l1 + l2, [x.get_label() for x in l1 + l2], loc="lower left", fontsize=8.2, framealpha=0.92)

        ax_d.set_xlabel("仿真时间 Time (hours)", fontsize=10.0, fontweight="bold")

    fig.suptitle(
        f"V2.2-2D 同扰动关键工况局部放大对比 (Seed {seed}) — 直观对比滞后大步人工 / 静态前馈 / 空间快调的响应差异",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return events


def _save_metrics_csv(runs: dict[str, dict[str, Any]], out_csv: Path) -> None:
    fields = [
        "controller",
        "All_OOB_pct",
        "OAR_below30_pct",
        "UAR_above35_pct",
        "RMSE_325",
        "Avg_Step_Return",
        "Obs_Return",
        "Mean_step_dFa_cmd",
        "Sludge1_pct",
        "Fa1_Share_mean",
        "Fa2_Zero_pct",
        "Mean_ZnEff_pct",
        "R1_OOB_pct",
        "R2_OOB_pct",
        "R3_OOB_pct",
        "R4a_OOB_pct",
        "R4b_OOB_pct",
        "R1_RMSE",
        "R2_RMSE",
        "R3_RMSE",
        "R4a_RMSE",
        "R4b_RMSE",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for kind, _, _, _, _ in METHODS:
            kp = runs[kind]["kpis"]
            pr = runs[kind]["per_regime"]
            w.writerow(
                {
                    "controller": kind,
                    "All_OOB_pct": round(kp["OOB_pct"], 3),
                    "OAR_below30_pct": round(kp["OAR_below30_pct"], 3),
                    "UAR_above35_pct": round(kp["UAR_above35_pct"], 3),
                    "RMSE_325": round(kp["RMSE_325"], 4),
                    "Avg_Step_Return": round(kp["Avg_Step_Return"], 4),
                    "Obs_Return": round(kp["Obs_Return"], 2),
                    "Mean_step_dFa_cmd": round(kp["Mean_step_dFa_cmd"], 3),
                    "Sludge1_pct": round(kp["Sludge1_pct"], 3),
                    "Fa1_Share_mean": round(kp["Fa1_Share_mean"], 4),
                    "Fa2_Zero_pct": round(kp["Fa2_Zero_pct"], 3),
                    "Mean_ZnEff_pct": round(kp["Mean_ZnEff_pct"], 3),
                    "R1_OOB_pct": round(pr["R1"]["oob_pct"], 2),
                    "R2_OOB_pct": round(pr["R2"]["oob_pct"], 2),
                    "R3_OOB_pct": round(pr["R3"]["oob_pct"], 2),
                    "R4a_OOB_pct": round(pr["R4a"]["oob_pct"], 2),
                    "R4b_OOB_pct": round(pr["R4b"]["oob_pct"], 2),
                    "R1_RMSE": round(pr["R1"]["rmse_325"], 4),
                    "R2_RMSE": round(pr["R2"]["rmse_325"], 4),
                    "R3_RMSE": round(pr["R3"]["rmse_325"], 4),
                    "R4a_RMSE": round(pr["R4a"]["rmse_325"], 4),
                    "R4b_RMSE": round(pr["R4b"]["rmse_325"], 4),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Same-seed CRN 120h comparison of 3 V2.2 behavior policies + Oracle.")
    parser.add_argument("--seed", type=int, default=40019, help="All-regime week seed (default: 40019 from calib_12).")
    args = parser.parse_args()
    seed = int(args.seed)

    out_dir = ROOT_V22 / "figs" / f"v2_2_3roles_crn_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: dict[str, dict[str, Any]] = {}
    for kind, label_zh, _, _, _ in METHODS:
        print(f"[Run] seed={seed} | {kind} ({label_zh}) ...", flush=True)
        runs[kind] = _run_one_method(seed, kind)

    align_report = _verify_crn_alignment(runs)
    assert align_report["all_exact_zero"], f"CRN alignment failed: {align_report}"
    print(f"[Check] CRN alignment PASSED (all 12 exogenous channels + t=4h handover max_abs_err = 0.0)", flush=True)

    fig_overview = out_dir / f"fig_crn_seed{seed}_120h_overview.png"
    csv_path = out_dir / f"crn_seed{seed}_metrics.csv"
    json_path = out_dir / f"crn_seed{seed}_summary.json"

    _plot_overview(seed, runs, fig_overview)
    reg_present = set(int(d["regime_id"]) for d in runs[METHODS[0][0]]["diag_kept"])
    if {4, 5}.issubset(reg_present):
        fig_zoom = out_dir / f"fig_crn_seed{seed}_key_events_zoom.png"
        events = _plot_key_events_zoom(seed, runs, fig_zoom)
    else:
        fig_zoom = out_dir / f"fig_crn_seed{seed}_macro_r123_zoom.png"
        events = _plot_macro_r123_zoom(seed, runs, fig_zoom)
    _save_metrics_csv(runs, csv_path)

    # Regime hours summary
    regime_hours = {r: round(runs[METHODS[0][0]]["per_regime"][r]["hours"], 2) for r in ("R1", "R2", "R3", "R4a", "R4b")}
    summary = {
        "seed": seed,
        "regime_hours_120h": regime_hours,
        "crn_alignment": align_report,
        "zoom_events": events,
        "methods": {
            kind: {"kpis": runs[kind]["kpis"], "per_regime": runs[kind]["per_regime"]}
            for kind, _, _, _, _ in METHODS
        },
        "artifacts": {
            "overview_png": str(fig_overview),
            "zoom_png": str(fig_zoom),
            "metrics_csv": str(csv_path),
        },
    }
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Per-Regime Hours (Total 120h) ===", regime_hours)
    header = f"{'Controller':18s} | {'AllOOB%':>7s} | {'OAR%':>5s} | {'UAR%':>5s} | {'RMSE':>6s} | {'StepR':>6s} | {'dFa':>5s} | {'R1%':>5s} | {'R2%':>5s} | {'R3%':>5s} | {'R4a%':>5s} | {'R4b%':>5s}"
    print(header)
    print("-" * len(header))
    for kind, _, _, _, _ in METHODS:
        kp = runs[kind]["kpis"]
        pr = runs[kind]["per_regime"]
        print(
            f"{kind:18s} | {kp['OOB_pct']:7.2f} | {kp['OAR_below30_pct']:5.1f} | {kp['UAR_above35_pct']:5.1f} | "
            f"{kp['RMSE_325']:6.3f} | {kp['Avg_Step_Return']:+6.3f} | {kp['Mean_step_dFa_cmd']:5.2f} | "
            f"{pr['R1']['oob_pct']:5.1f} | {pr['R2']['oob_pct']:5.1f} | {pr['R3']['oob_pct']:5.1f} | "
            f"{pr['R4a']['oob_pct']:5.1f} | {pr['R4b']['oob_pct']:5.1f}"
        )
    print(f"\nSaved:\n  {fig_overview}\n  {fig_zoom}\n  {csv_path}\n  {json_path}", flush=True)


if __name__ == "__main__":
    main()
