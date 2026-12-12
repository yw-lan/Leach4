"""5-regime (R1+R2+R3+R4a+R4b) CRN evaluation & visualization of `SkilledManualEventFF2DController`.

Runs `SkilledManualEventFF_5m` (15-25m inspection, +/-0.18 deadzone, immediate |dM_tot|>=3.8 t/h
event-triggered stoichiometric FF, tighter crew bias, larger step size) side-by-side on the exact
same 120h 5-regime disturbance trajectory (`Seed 40069` by default) against:
  - PoorStepLag_5m
  - MediumStaticFF_5m
  - GoodSpatialFF_5m
  - OracleFFPID_5m

Outputs saved to `V2.2/figs/v2_2_skilled_manual_seed<SEED>/`:
  1. `fig_skilled_manual_seed<SEED>_120h_overview.png` — 6-panel 0..124h panorama with event-FF markers
  2. `fig_skilled_manual_seed<SEED>_key_events.png`    — 3x3 local zoom on ore-shift FF, R4a, and R4b/R3
  3. `skilled_manual_seed<SEED>_metrics.csv`           — global + per-regime KPI & valve-texture table
  4. `skilled_manual_seed<SEED>_trajectory.npz`        — saved 5-regime simulation time-series data
  5. `skilled_manual_seed<SEED>_summary.json`          — full metrics + CRN zero-error audit
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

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

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from closed_loop_eval import _make_baseline_ctrl, run_oracle_2d_episode_loop
from config import make_v22_2d_config
from disturbances import REGIME_ID_TO_NAME
from multi_rate_env import MultiRateLeachEnv, evaluate_5min_episode_metrics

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
    ("SkilledManualEventFF_5m", "新策略: 熟练事件触发人工 (15-25m/±0.18/ΔM≥3.8)", "#7c3aed", "-", 2.05),
    ("PoorStepLag_5m",          "原人工: 滞后大步人工 (PoorStepLag)",               "#dc2626", "-", 1.30),
    ("MediumStaticFF_5m",       "中档: 标称静态前馈+PID (MediumStaticFF)",            "#2563eb", "-", 1.30),
    ("GoodSpatialFF_5m",        "高档: 空间动态前馈+PID (GoodSpatialFF)",             "#16a34a", "-", 1.35),
    ("OracleFFPID_5m",          "Oracle: 全状态级联上限 (参考)",                       "#334155", "--", 1.05),
]

EXO_KEYS: tuple[str, ...] = (
    "m1_true_th", "m2_true_th", "m3_true_th",
    "fsup_true_m3h", "fmix_true_m3h",
    "cf_true_gl", "beta_sol_true", "csup_true_gl", "cmix_true_gl",
    "temp_true_c", "f_unmeas_true_m3h", "regime_id",
)


def _valve_stats(fa1: np.ndarray, fa2: np.ndarray) -> dict[str, float]:
    fat = fa1 + fa2
    d1, d2, dt = np.diff(fa1), np.diff(fa2), np.diff(fat)
    a1, a2, at = np.abs(d1), np.abs(d2), np.abs(dt)
    rev1 = 100.0 * float(np.mean((d1[:-1] * d1[1:] < 0) & (np.abs(d1[:-1]) > 2) & (np.abs(d1[1:]) > 2)))
    rev2 = 100.0 * float(np.mean((d2[:-1] * d2[1:] < 0) & (np.abs(d2[:-1]) > 2) & (np.abs(d2[1:]) > 2)))
    revt = 100.0 * float(np.mean((dt[:-1] * dt[1:] < 0) & (np.abs(dt[:-1]) > 2) & (np.abs(dt[1:]) > 2)))
    anti2 = 100.0 * float(np.mean((d1 * d2 < 0) & (a1 > 2) & (a2 > 2)))
    # 3-step spike-and-return > 8 m3/h
    def _spk(x: np.ndarray) -> float:
        dx = x[1:-3] - x[:-4]
        fmin = np.minimum(np.minimum(x[2:-2] - x[1:-3], x[3:-1] - x[1:-3]), x[4:] - x[1:-3])
        fmax = np.maximum(np.maximum(x[2:-2] - x[1:-3], x[3:-1] - x[1:-3]), x[4:] - x[1:-3])
        hit = ((dx > 8.0) & (fmin < -0.5 * dx)) | ((dx < -8.0) & (fmax > -0.5 * dx))
        return float(np.sum(hit))
    return {
        "hold_pct": 100.0 * float(np.mean(at < 0.05)),
        "mean_dFa_tot": float(at.mean()),
        "max_dFa_tot": float(at.max()),
        "pct_dFa_gt2": 100.0 * float(np.mean(at > 2.0)),
        "pct_dFa_gt10": 100.0 * float(np.mean(at > 10.0)),
        "rev1_gt2_pct": rev1,
        "rev2_gt2_pct": rev2,
        "revT_gt2_pct": revt,
        "anti_gt2_pct": anti2,
        "spk8_tot": _spk(fat),
        "spk8_fa2": _spk(fa2),
    }


def _run_method(seed: int, ctrl_kind: str) -> dict[str, Any]:
    cfg = make_v22_2d_config(enable_secondary_disturbances=True)
    pc = cfg.plant
    env = MultiRateLeachEnv(cfg)
    obs0, r_info = env.reset(seed=int(seed))

    snap_state = env.base_env.plant.state.copy()
    snap_obs = obs0["flat"].copy()
    snap_cmd0 = np.asarray(r_info["fa2d_cmd0"], dtype=np.float64).copy()
    pre_diags = list(r_info["pre_cut_diagnostics"])

    reasons: list[str] = []
    cmd5_list: list[np.ndarray] = []

    if ctrl_kind == "OracleFFPID_5m":
        diag_kept, obs_ret, cmd_deltas = run_oracle_2d_episode_loop(env, cfg)
        for d in diag_kept[::5]:
            cmd5_list.append(np.array([float(d["fa1_cmd_m3h"]), float(d["fa2_cmd_m3h"])], dtype=np.float64))
            reasons.append("oracle")
        ev_cnt, fb_cnt = 0, 0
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
            req = ctrl.decide(cur_obs_1m, dt_min=env.decision_minutes)
            cmd5_list.append(np.asarray(req, dtype=np.float64).copy())
            reasons.append(str(getattr(ctrl, "last_action_reason", "step")))
            _, r_k, _, _, s_info = env.step(req)
            for o1 in s_info["obs_1min_seq"]:
                ctrl.observe_minute(o1)
            cur_obs_1m = s_info["obs_1min"]
            obs_ret += float(r_k)
            cmd_deltas.append(float(s_info["cmd_delta_m3h"]))
        diag_kept = env.get_diagnostics()
        ev_cnt = int(getattr(ctrl, "event_ff_count", 0))
        fb_cnt = int(getattr(ctrl, "periodic_fb_count", 0))

    cmd5 = np.asarray(cmd5_list, dtype=np.float64)
    kpis = evaluate_5min_episode_metrics(
        diag_kept, obs_ret, cmd_deltas,
        fa_min_m3h=pc.fa_min_m3h, fa_max_m3h=pc.fa_max_m3h,
        fa1_bounds_m3h=pc.fa1_bounds_m3h, fa2_bounds_m3h=pc.fa2_bounds_m3h,
    )
    vstats = _valve_stats(cmd5[:, 0], cmd5[:, 1])

    ph_arr = np.array([float(d["pH3_true"]) for d in diag_kept], dtype=np.float64)
    reg_arr = np.array([int(d["regime_id"]) for d in diag_kept], dtype=np.int32)
    per_regime: dict[str, dict[str, float]] = {}
    for rid in (1, 2, 3, 4, 5):
        rname = REGIME_ID_TO_NAME[rid]
        m = reg_arr == rid
        cnt = int(np.sum(m))
        if cnt > 0:
            phr = ph_arr[m]
            per_regime[rname] = {
                "hours": cnt / 60.0,
                "oob_pct": float(100.0 * np.mean((phr < 3.0) | (phr > 3.5))),
                "oar_pct": float(100.0 * np.mean(phr < 3.0)),
                "uar_pct": float(100.0 * np.mean(phr > 3.5)),
                "rmse_325": float(np.sqrt(np.mean((phr - 3.25) ** 2))),
            }
        else:
            per_regime[rname] = {"hours": 0.0, "oob_pct": float("nan"), "oar_pct": float("nan"), "uar_pct": float("nan"), "rmse_325": float("nan")}

    return {
        "ctrl_kind": ctrl_kind,
        "pre_diags": pre_diags,
        "diag_kept": diag_kept,
        "cmd5": cmd5,
        "reasons": reasons,
        "event_ff_count": ev_cnt,
        "periodic_fb_count": fb_cnt,
        "kpis": kpis,
        "vstats": vstats,
        "per_regime": per_regime,
        "t4_state": snap_state,
        "t4_obs": snap_obs,
        "t4_cmd0": snap_cmd0,
    }


def _verify_crn(runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ref = runs[METHODS[0][0]]
    max_err = 0.0
    for k, _, _, _, _ in METHODS[1:]:
        cur = runs[k]
        max_err = max(
            max_err,
            float(np.max(np.abs(cur["t4_state"] - ref["t4_state"]))),
            float(np.max(np.abs(cur["t4_obs"] - ref["t4_obs"]))),
            float(np.max(np.abs(cur["t4_cmd0"] - ref["t4_cmd0"]))),
        )
        for ek in EXO_KEYS:
            a = np.array([float(d[ek]) for d in ref["diag_kept"]])
            b = np.array([float(d[ek]) for d in cur["diag_kept"]])
            max_err = max(max_err, float(np.max(np.abs(a - b))))
    return {"passed": max_err == 0.0, "max_abs_err": max_err}


def _shade_regimes(ax, t_hr: np.ndarray, reg_ids: np.ndarray, *, label_top: bool = False):
    i = 0
    n = len(reg_ids)
    while i < n:
        j = i + 1
        while j < n and reg_ids[j] == reg_ids[i]:
            j += 1
        rid = int(reg_ids[i])
        ax.axvspan(t_hr[i], t_hr[j - 1], color=REGIME_COLORS[rid], alpha=0.34, lw=0)
        if label_top and (t_hr[j - 1] - t_hr[i]) >= 2.2:
            ax.text(
                0.5 * (t_hr[i] + t_hr[j - 1]), 0.96, REGIME_ID_TO_NAME[rid],
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=7.6, fontweight="bold", color="#334155",
            )
        i = j


def _plot_overview(runs: dict[str, dict[str, Any]], seed: int, out_path: Path):
    ref = runs[METHODS[0][0]]
    pre = ref["pre_diags"]
    kept = ref["diag_kept"]
    n_pre = len(pre)
    t_all = np.arange(1, n_pre + len(kept) + 1, dtype=np.float64) / 60.0
    t_kept = t_all[n_pre:]
    t_cmd5 = 4.0 + (np.arange(len(ref["cmd5"])) * 5.0) / 60.0
    reg_kept = np.array([int(d["regime_id"]) for d in kept], dtype=np.int32)

    sk = runs["SkilledManualEventFF_5m"]
    ev_mask = np.array([r == "event_m_tot_ff" for r in sk["reasons"]], dtype=bool)
    fb_mask = np.array([r == "periodic_fb" for r in sk["reasons"]], dtype=bool)

    fig, axes = plt.subplots(
        6, 1, figsize=(18.5, 19.5), sharex=True,
        gridspec_kw={"height_ratios": [1.75, 1.30, 1.15, 0.95, 0.95, 0.95], "hspace": 0.14},
    )

    # Panel 1: Tank-3 pH
    ax = axes[0]
    _shade_regimes(ax, t_kept, reg_kept, label_top=True)
    ax.axvspan(0.0, 4.0, facecolor="#e2e8f0", hatch="///", edgecolor="#94a3b8", alpha=0.55)
    ax.axvline(4.0, color="#0f172a", ls="--", lw=1.2)
    ax.axhspan(3.0, 3.5, color="#86efac", alpha=0.14, lw=0)
    ax.axhline(3.0, color="#dc2626", ls="--", lw=0.95, alpha=0.8)
    ax.axhline(3.5, color="#dc2626", ls="--", lw=0.95, alpha=0.8)
    ax.axhline(3.25, color="#475569", ls=":", lw=0.85, alpha=0.7)
    ax.axhline(3.07, color="#7c3aed", ls=":", lw=0.85, alpha=0.65, label="新人工死区 [3.07, 3.43] (±0.18)")
    ax.axhline(3.43, color="#7c3aed", ls=":", lw=0.85, alpha=0.65)

    for k, zh, col, ls, lw in METHODS:
        r = runs[k]
        ph_pre = np.array([float(d["pH3_true"]) for d in r["pre_diags"]])
        ph_k = np.array([float(d["pH3_true"]) for d in r["diag_kept"]])
        ph_full = np.concatenate([ph_pre, ph_k])
        oob = r["kpis"]["OOB_pct"]
        rm = r["kpis"]["RMSE_325"]
        sr = r["kpis"]["Avg_Step_Return"]
        ax.plot(t_all, ph_full, color=col, ls=ls, lw=lw, zorder=5 if k == "SkilledManualEventFF_5m" else 3,
                label=f"{zh} | OOB={oob:.1f}% | RMSE={rm:.3f} | 步均回报={sr:+.3f}")
    ax.set_ylabel("3# 出口真实 pH3", fontsize=10, fontweight="bold")
    ax.set_ylim(2.48, 3.92)
    ax.grid(alpha=0.22)

    reg_patches = [Patch(facecolor=REGIME_COLORS[i], alpha=0.5, label=REGIME_ZH[i]) for i in (1, 2, 3, 4, 5)]
    h0, l0 = ax.get_legend_handles_labels()
    ax.legend(h0 + reg_patches, l0 + [p.get_label() for p in reg_patches],
              loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=3, fontsize=8.4, framealpha=0.95)

    # Panel 2: Total Acid Fa1+Fa2 + Event-FF & Periodic-FB markers for SkilledManual
    ax = axes[1]
    _shade_regimes(ax, t_kept, reg_kept)
    ax.axvspan(0.0, 4.0, facecolor="#e2e8f0", hatch="///", edgecolor="#94a3b8", alpha=0.55)
    ax.axvline(4.0, color="#0f172a", ls="--", lw=1.2)
    for k, zh, col, ls, lw in METHODS:
        r = runs[k]
        f_pre = np.array([float(d["fa1_cmd_m3h"]) + float(d["fa2_cmd_m3h"]) for d in r["pre_diags"]])
        f_k = np.array([float(d["fa1_cmd_m3h"]) + float(d["fa2_cmd_m3h"]) for d in r["diag_kept"]])
        ax.plot(t_all, np.concatenate([f_pre, f_k]), color=col, ls=ls, lw=lw,
                zorder=5 if k == "SkilledManualEventFF_5m" else 3,
                label=f"{k.replace('_5m','')} (均步变 ΔFa={r['kpis']['Mean_step_dFa_cmd']:.2f} m³/h)")
    # Mark event-triggered FF and periodic FB on SkilledManual
    sk_tot = sk["cmd5"][:, 0] + sk["cmd5"][:, 1]
    if np.any(ev_mask):
        ax.scatter(t_cmd5[ev_mask], sk_tot[ev_mask], marker="*", s=115, color="#f59e0b", edgecolor="#78350f",
                   zorder=8, label=f"★ 总矿换档立刻触发前馈 (|ΔM_tot|≥3.8, 共 {int(ev_mask.sum())} 次)")
    if np.any(fb_mask):
        ax.scatter(t_cmd5[fb_mask], sk_tot[fb_mask], marker="D", s=26, color="#7c3aed", edgecolor="white", lw=0.4,
                   zorder=7, label=f"◆ 15-25m 巡检反馈调阀 (共 {int(fb_mask.sum())} 次)")
    ax.set_ylabel("总废酸指令 Fa1+Fa2\n(m³/h)", fontsize=9.8, fontweight="bold")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.92)

    # Panel 3: SkilledManual Fa1 & Fa2 split vs Poor/Medium/Good Fa2
    ax = axes[2]
    _shade_regimes(ax, t_kept, reg_kept)
    ax.axvspan(0.0, 4.0, facecolor="#e2e8f0", hatch="///", edgecolor="#94a3b8", alpha=0.55)
    ax.axvline(4.0, color="#0f172a", ls="--", lw=1.2)
    sk_f1 = np.concatenate([np.array([float(d["fa1_cmd_m3h"]) for d in sk["pre_diags"]]),
                            np.array([float(d["fa1_cmd_m3h"]) for d in sk["diag_kept"]])])
    sk_f2 = np.concatenate([np.array([float(d["fa2_cmd_m3h"]) for d in sk["pre_diags"]]),
                            np.array([float(d["fa2_cmd_m3h"]) for d in sk["diag_kept"]])])
    ax.plot(t_all, sk_f1, color="#5b21b6", lw=1.75, label=f"新人工 Fa1 (1#主阀, 均值占比={100*sk['kpis']['Fa1_Share_mean']:.1f}%)")
    ax.plot(t_all, sk_f2, color="#a855f7", lw=1.75, ls="-", label=f"新人工 Fa2 (2#快阀, 零关断={sk['kpis']['Fa2_Zero_pct']:.1f}%)")
    for k, lbl, col in [("PoorStepLag_5m", "原人工 Fa2", "#dc2626"), ("GoodSpatialFF_5m", "Good Fa2", "#16a34a")]:
        r = runs[k]
        f2 = np.concatenate([np.array([float(d["fa2_cmd_m3h"]) for d in r["pre_diags"]]),
                             np.array([float(d["fa2_cmd_m3h"]) for d in r["diag_kept"]])])
        ax.plot(t_all, f2, color=col, lw=1.05, alpha=0.75, ls="--", label=lbl)
    ax.set_ylabel("双阀分配 Fa1 / Fa2\n(m³/h)", fontsize=9.8, fontweight="bold")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=8.2, ncol=3, framealpha=0.92)

    # Panel 4: Calcine M1/M2/M3/M_tot + vertical dashed lines at Event-FF triggers
    ax = axes[3]
    _shade_regimes(ax, t_kept, reg_kept)
    ax.axvspan(0.0, 4.0, facecolor="#e2e8f0", hatch="///", edgecolor="#94a3b8", alpha=0.55)
    ax.axvline(4.0, color="#0f172a", ls="--", lw=1.2)
    m1 = np.array([float(d["m1_true_th"]) for d in pre + kept])
    m2 = np.array([float(d["m2_true_th"]) for d in pre + kept])
    m3 = np.array([float(d["m3_true_th"]) for d in pre + kept])
    mt = m1 + m2 + m3
    ax.plot(t_all, mt, color="#0f172a", ls="--", lw=1.35, label="总焙砂 M_tot = M1+M2+M3")
    ax.plot(t_all, m1, color="#92400e", lw=1.15, label="1# 焙砂 M1")
    ax.plot(t_all, m2, color="#15803d", lw=1.15, label="2# 焙砂 M2")
    ax.fill_between(t_all, 0, m3, color="#9333ea", alpha=0.20)
    ax.plot(t_all, m3, color="#7e22ce", lw=1.15, label="3# 直投焙砂 M3")
    for te in t_cmd5[ev_mask]:
        ax.axvline(te, color="#f59e0b", ls=":", lw=1.0, alpha=0.75)
    ax.set_ylabel("共享外生焙砂\n(t/h)", fontsize=9.8, fontweight="bold")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=8.2, ncol=4, framealpha=0.92)

    # Panel 5: Fsup & Fmix
    ax = axes[4]
    _shade_regimes(ax, t_kept, reg_kept)
    ax.axvspan(0.0, 4.0, facecolor="#e2e8f0", hatch="///", edgecolor="#94a3b8", alpha=0.55)
    ax.axvline(4.0, color="#0f172a", ls="--", lw=1.2)
    fs = np.array([float(d["fsup_true_m3h"]) for d in pre + kept])
    fm = np.array([float(d["fmix_true_m3h"]) for d in pre + kept])
    ax.plot(t_all, fs, color="#0284c7", lw=1.25, label="酸浸上清液 Fsup (m³/h)")
    ax.plot(t_all, fm, color="#ea580c", lw=1.25, label="混合液 Fmix (m³/h, R4b停泵归零)")
    ax.set_ylabel("共享外生液路\n(m³/h)", fontsize=9.8, fontweight="bold")
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=8.2, ncol=2, framealpha=0.92)

    # Panel 6: Latent Cf & beta_sol
    ax = axes[5]
    _shade_regimes(ax, t_kept, reg_kept)
    ax.axvspan(0.0, 4.0, facecolor="#e2e8f0", hatch="///", edgecolor="#94a3b8", alpha=0.55)
    ax.axvline(4.0, color="#0f172a", ls="--", lw=1.2)
    cf = np.array([float(d["cf_true_gl"]) for d in pre + kept])
    bt = 100.0 * np.array([float(d["beta_sol_true"]) for d in pre + kept])
    l1, = ax.plot(t_all, cf, color="#7c3aed", lw=1.35, label="废酸游离酸浓度 Cf (g/L, 左轴)")
    ax.set_ylabel("废酸浓度 Cf\n(g/L)", fontsize=9.8, fontweight="bold", color="#6d28d9")
    ax.set_ylim(140, 200)
    ax.grid(alpha=0.22)
    ax_r = ax.twinx()
    l2, = ax_r.plot(t_all, bt, color="#b45309", ls="--", lw=1.25, label="焙砂可溶锌率 β_sol (%, 右轴)")
    ax_r.set_ylabel("可溶锌率 β_sol\n(%)", fontsize=9.8, fontweight="bold", color="#92400e")
    ax_r.set_ylim(85.5, 95.5)
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="upper right", fontsize=8.2, ncol=2, framealpha=0.92)
    ax.set_xlabel("总仿真时间 Time (hours; 0–4h 固定切头起点 | 4–124h 为 120h 正式五工况闭环对比)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, 124)
    ax.set_xticks(np.arange(0, 125, 8))

    oob_sk = sk["kpis"]["OOB_pct"]
    oob_p = runs["PoorStepLag_5m"]["kpis"]["OOB_pct"]
    oob_m = runs["MediumStaticFF_5m"]["kpis"]["OOB_pct"]
    oob_g = runs["GoodSpatialFF_5m"]["kpis"]["OOB_pct"]
    oob_o = runs["OracleFFPID_5m"]["kpis"]["OOB_pct"]
    fig.suptitle(
        f"V2.2-2D 五工况全周期闭环对比（Seed {seed}）— 新熟练事件触发人工 vs 原三档策略与 Oracle\n"
        f"OOB%: 原人工 Poor={oob_p:.1f}% | 静态前馈 Medium={oob_m:.1f}% | ★新熟练人工={oob_sk:.1f}% "
        f"(触发总矿前馈 {int(ev_mask.sum())} 次 / 巡检反馈 {int(fb_mask.sum())} 次) | 空间前馈 Good={oob_g:.1f}% | Oracle={oob_o:.2f}%",
        fontsize=12.8, fontweight="bold", y=0.985,
    )
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _plot_key_events(runs: dict[str, dict[str, Any]], seed: int, out_path: Path):
    ref = runs["SkilledManualEventFF_5m"]
    kept = ref["diag_kept"]
    t_kept = 4.0 + np.arange(1, len(kept) + 1, dtype=np.float64) / 60.0
    t_cmd5 = 4.0 + (np.arange(len(ref["cmd5"])) * 5.0) / 60.0
    ev_mask = np.array([r == "event_m_tot_ff" for r in ref["reasons"]], dtype=bool)
    fb_mask = np.array([r == "periodic_fb" for r in ref["reasons"]], dtype=bool)
    reg_kept = np.array([int(d["regime_id"]) for d in kept], dtype=np.int32)

    # Three revealing windows on Seed 40069 covering all 5 regimes + event triggers:
    # A: 42..52h (Cf drop 172->150 + R2->R1 major M_tot upshift triggering immediate Event-FF!)
    # B: 19..29h (R4a iso-total cross-tank shift -> M_tot constant, then R4a->R2 major M_tot drop!)
    # C: 58..72h (R4b pump-off -> R1 -> R3 high-load major M_tot upshift!)
    windows = [
        ("事件 A：R2→R1 总矿大换档 + Cf 换批 (42–52h)", 42.0, 52.0),
        ("事件 B：R4a 等量切槽 + R4a→R2 降负荷 (19–29h)", 19.0, 29.0),
        ("事件 C：R4b 停泵 + R3 高负荷三槽全开 (58–72h)", 58.0, 72.0),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(18.5, 11.2), dpi=150, gridspec_kw={"hspace": 0.28, "wspace": 0.16})

    m1 = np.array([float(d["m1_true_th"]) for d in kept])
    m2 = np.array([float(d["m2_true_th"]) for d in kept])
    m3 = np.array([float(d["m3_true_th"]) for d in kept])
    mt = m1 + m2 + m3
    fm = np.array([float(d["fmix_true_m3h"]) for d in kept])

    for col_i, (title, t0, t1) in enumerate(windows):
        sl = (t_kept >= t0) & (t_kept <= t1)
        sl5 = (t_cmd5 >= t0) & (t_cmd5 <= t1)

        # Row 0: pH3
        ax = axes[0, col_i]
        _shade_regimes(ax, t_kept[sl], reg_kept[sl], label_top=True)
        ax.axhspan(3.0, 3.5, color="#86efac", alpha=0.14, lw=0)
        ax.axhline(3.0, color="#dc2626", ls="--", lw=0.9)
        ax.axhline(3.5, color="#dc2626", ls="--", lw=0.9)
        ax.axhline(3.07, color="#7c3aed", ls=":", lw=0.8, alpha=0.65)
        ax.axhline(3.43, color="#7c3aed", ls=":", lw=0.8, alpha=0.65)
        for k, _, col, ls, lw in METHODS:
            ph = np.array([float(d["pH3_true"]) for d in runs[k]["diag_kept"]])[sl]
            oob_w = 100.0 * float(np.mean((ph < 3.0) | (ph > 3.5)))
            short_n = {"SkilledManualEventFF_5m": "新人工", "PoorStepLag_5m": "Poor", "MediumStaticFF_5m": "Med", "GoodSpatialFF_5m": "Good", "OracleFFPID_5m": "Oracle"}[k]
            ax.plot(t_kept[sl], ph, color=col, ls=ls, lw=lw, zorder=5 if k == "SkilledManualEventFF_5m" else 3,
                    label=f"{short_n} ({oob_w:.1f}%)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylim(2.50, 3.85)
        ax.set_xlim(t0, t1)
        ax.grid(alpha=0.22)
        if col_i == 0:
            ax.set_ylabel("3# 出口真实 pH3", fontsize=9.8, fontweight="bold")
        ax.legend(loc="lower right", fontsize=7.8, ncol=2, framealpha=0.92)

        # Row 1: Fa_tot + Event-FF stars
        ax = axes[1, col_i]
        _shade_regimes(ax, t_kept[sl], reg_kept[sl])
        for k, _, col, ls, lw in METHODS:
            ft = np.array([float(d["fa1_cmd_m3h"]) + float(d["fa2_cmd_m3h"]) for d in runs[k]["diag_kept"]])[sl]
            ax.plot(t_kept[sl], ft, color=col, ls=ls, lw=lw, zorder=5 if k == "SkilledManualEventFF_5m" else 3)
        sk_tot5 = ref["cmd5"][:, 0] + ref["cmd5"][:, 1]
        ev_w = sl5 & ev_mask
        fb_w = sl5 & fb_mask
        if np.any(ev_w):
            ax.scatter(t_cmd5[ev_w], sk_tot5[ev_w], marker="*", s=135, color="#f59e0b", edgecolor="#78350f", zorder=8, label="★ 总矿换档前馈")
        if np.any(fb_w):
            ax.scatter(t_cmd5[fb_w], sk_tot5[fb_w], marker="D", s=30, color="#7c3aed", edgecolor="white", lw=0.4, zorder=7, label="◆ 巡检反馈")
        ax.set_xlim(t0, t1)
        ax.grid(alpha=0.22)
        if col_i == 0:
            ax.set_ylabel("总废酸指令 Fa1+Fa2\n(m³/h)", fontsize=9.8, fontweight="bold")
        if np.any(ev_w) or np.any(fb_w):
            ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

        # Row 2: Driving exogenous variables (M_tot, M1, M2, M3; plus Fmix on col 2)
        ax = axes[2, col_i]
        _shade_regimes(ax, t_kept[sl], reg_kept[sl])
        ax.plot(t_kept[sl], mt[sl], color="#0f172a", ls="--", lw=1.45, label="总矿 M_tot")
        ax.plot(t_kept[sl], m1[sl], color="#92400e", lw=1.15, label="M1")
        ax.plot(t_kept[sl], m2[sl], color="#15803d", lw=1.15, label="M2")
        ax.plot(t_kept[sl], m3[sl], color="#7e22ce", lw=1.2, label="M3")
        for te in t_cmd5[sl5 & ev_mask]:
            ax.axvline(te, color="#f59e0b", ls=":", lw=1.25)
        ax.set_xlim(t0, t1)
        ax.set_xlabel("仿真时间 Time (hours)", fontsize=9.5)
        ax.grid(alpha=0.22)
        if col_i == 0:
            ax.set_ylabel("焙砂给料 (t/h)", fontsize=9.8, fontweight="bold")
        if col_i == 2:
            axr = ax.twinx()
            axr.plot(t_kept[sl], fm[sl], color="#ea580c", lw=1.1, ls="-.", alpha=0.8, label="混合液 Fmix (右)")
            axr.set_ylabel("Fmix (m³/h)", fontsize=8.8, color="#c2410c")
            axr.set_ylim(-10, 220)
        ax.legend(loc="upper left", fontsize=7.8, ncol=2, framealpha=0.9)

    fig.suptitle(f"新熟练事件触发人工策略（SkilledManualEventFF）关键五工况局部响应对比（Seed {seed}）", fontsize=13.0, fontweight="bold", y=0.98)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=40069, help="All-regime 5-regime seed (default 40069)")
    args = parser.parse_args()
    seed = int(args.seed)

    out_dir = ROOT_V22 / "figs" / f"v2_2_skilled_manual_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: dict[str, dict[str, Any]] = {}
    for k, zh, _, _, _ in METHODS:
        print(f"[Run] seed={seed} | {k:24s} ({zh}) ...", flush=True)
        runs[k] = _run_method(seed, k)

    crn = _verify_crn(runs)
    print(f"[Check] CRN alignment PASSED={crn['passed']} (max_abs_err={crn['max_abs_err']})", flush=True)

    # Save 5-regime trajectory .npz for SkilledManualEventFF
    sk = runs["SkilledManualEventFF_5m"]
    dg = sk["diag_kept"]
    npz_out = out_dir / f"skilled_manual_seed{seed}_trajectory.npz"
    np.savez_compressed(
        npz_out,
        time_hr_1m=4.0 + np.arange(1, len(dg) + 1, dtype=np.float64) / 60.0,
        regime_id_1m=np.array([int(d["regime_id"]) for d in dg], dtype=np.int8),
        pH3_true_1m=np.array([float(d["pH3_true"]) for d in dg], dtype=np.float32),
        pH3_meas_1m=np.array([float(d["pH3_meas"]) for d in dg], dtype=np.float32),
        fa1_cmd_5m=sk["cmd5"][:, 0].astype(np.float32),
        fa2_cmd_5m=sk["cmd5"][:, 1].astype(np.float32),
        action_reason_5m=np.array(sk["reasons"]),
        m1_true_1m=np.array([float(d["m1_true_th"]) for d in dg], dtype=np.float32),
        m2_true_1m=np.array([float(d["m2_true_th"]) for d in dg], dtype=np.float32),
        m3_true_1m=np.array([float(d["m3_true_th"]) for d in dg], dtype=np.float32),
        fsup_true_1m=np.array([float(d["fsup_true_m3h"]) for d in dg], dtype=np.float32),
        fmix_true_1m=np.array([float(d["fmix_true_m3h"]) for d in dg], dtype=np.float32),
        cf_true_1m=np.array([float(d["cf_true_gl"]) for d in dg], dtype=np.float32),
        beta_sol_true_1m=np.array([float(d["beta_sol_true"]) for d in dg], dtype=np.float32),
    )

    # Print & save CSV table
    hrs = {rn: round(sk["per_regime"][rn]["hours"], 2) for rn in ("R1", "R2", "R3", "R4a", "R4b")}
    print(f"\n=== 5-Regime Hours (Total 120h) === {hrs}", flush=True)
    header = (
        f"{'Controller':24s} | {'AllOOB%':>7s} | {'OAR%':>5s} | {'UAR%':>5s} | {'RMSE':>6s} | {'StepR':>6s} | "
        f"{'dFa':>5s} | {'Hold%':>5s} | {'revT%':>5s} | {'spk8':>4s} | "
        f"{'R1%':>5s} | {'R2%':>5s} | {'R3%':>5s} | {'R4a%':>5s} | {'R4b%':>5s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    csv_rows: list[dict[str, Any]] = []
    for k, _, _, _, _ in METHODS:
        r = runs[k]
        kp, vs, pr = r["kpis"], r["vstats"], r["per_regime"]
        print(
            f"{k:24s} | {kp['OOB_pct']:7.2f} | {kp['OAR_below30_pct']:5.1f} | {kp['UAR_above35_pct']:5.1f} | "
            f"{kp['RMSE_325']:6.3f} | {kp['Avg_Step_Return']:+6.3f} | {kp['Mean_step_dFa_cmd']:5.2f} | "
            f"{vs['hold_pct']:5.1f} | {vs['revT_gt2_pct']:5.1f} | {vs['spk8_tot']:4.0f} | "
            f"{pr['R1']['oob_pct']:5.1f} | {pr['R2']['oob_pct']:5.1f} | {pr['R3']['oob_pct']:5.1f} | "
            f"{pr['R4a']['oob_pct']:5.1f} | {pr['R4b']['oob_pct']:5.1f}",
            flush=True,
        )
        csv_rows.append({
            "controller": k, "All_OOB_pct": round(kp["OOB_pct"], 2),
            "OAR_pct": round(kp["OAR_below30_pct"], 2), "UAR_pct": round(kp["UAR_above35_pct"], 2),
            "RMSE_325": round(kp["RMSE_325"], 4), "Avg_Step_Return": round(kp["Avg_Step_Return"], 4),
            "Mean_step_dFa_cmd": round(kp["Mean_step_dFa_cmd"], 3),
            "Hold_pct": round(vs["hold_pct"], 2), "revT_gt2_pct": round(vs["revT_gt2_pct"], 2),
            "anti_gt2_pct": round(vs["anti_gt2_pct"], 2), "spk8_tot": vs["spk8_tot"], "spk8_fa2": vs["spk8_fa2"],
            "EventFF_count": r["event_ff_count"], "PeriodicFB_count": r["periodic_fb_count"],
            "R1_OOB_pct": round(pr["R1"]["oob_pct"], 2), "R2_OOB_pct": round(pr["R2"]["oob_pct"], 2),
            "R3_OOB_pct": round(pr["R3"]["oob_pct"], 2), "R4a_OOB_pct": round(pr["R4a"]["oob_pct"], 2),
            "R4b_OOB_pct": round(pr["R4b"]["oob_pct"], 2),
        })

    print(
        f"\n[SkilledManualEventFF_5m Action Breakdown] Event-FF triggers (|dM_tot|>=3.8) = {sk['event_ff_count']}, "
        f"Periodic 15-25m FB steps = {sk['periodic_fb_count']}, Hold steps = {int(np.sum(np.array(sk['reasons'])=='hold'))}/1440 "
        f"({sk['vstats']['hold_pct']:.1f}%), max|dFa_tot| = {sk['vstats']['max_dFa_tot']:.1f} m3/h",
        flush=True,
    )

    csv_path = out_dir / f"skilled_manual_seed{seed}_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    json_path = out_dir / f"skilled_manual_seed{seed}_summary.json"
    json_path.write_text(json.dumps({"seed": seed, "crn": crn, "regime_hours": hrs, "metrics": csv_rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    fig1 = out_dir / f"fig_skilled_manual_seed{seed}_120h_overview.png"
    fig2 = out_dir / f"fig_skilled_manual_seed{seed}_key_events.png"
    _plot_overview(runs, seed, fig1)
    _plot_key_events(runs, seed, fig2)
    print(f"\nSaved:\n  {fig1}\n  {fig2}\n  {csv_path}\n  {npz_out}\n  {json_path}", flush=True)


if __name__ == "__main__":
    main()
