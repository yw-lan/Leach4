"""Generate 10 representative 120h (124h with 0-4h cut-head) campaign preview figures for V2.2-2D.

Selects 10 diverse weeks from `seed_manifest.json` (`train_60`) spanning all 3 natural archetypes:
  - 2 Calm Weeks (`平稳周`, pure R1 macro operation with minor/zero abnormal events)
  - 5 Partial-Regime Weeks (`部分工况周`, diverse subsets: R1+R2, R1+R3, R1+R2+R4a, R1+R3+R4b, 4-regime)
  - 3 All-Regime Weeks (`全工况周`, all 5 regimes R1+R2+R3+R4a+R4b in different temporal orders)

Each figure compares `WorkshopBehaviorSchedulerV22` (3-tier 8h crew rotation) against `OracleFFPID_5m`
across 6 synchronized panels over `0..124h` (shading `0..4h` noise-free `medium_static_ff` cut-head).
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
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

from baseline_controllers import GoodSpatialFF2DController, WorkshopBehaviorSchedulerV22
from closed_loop_eval import run_oracle_2d_episode_loop
from config import make_v22_2d_config
from disturbances import REGIME_ID_TO_NAME
from multi_rate_env import MultiRateLeachEnv, evaluate_5min_episode_metrics
from seed_manifest import load_seed_manifest

REGIME_ZH: dict[int, str] = {
    1: "R1 常规双槽",
    2: "R2 低负荷大滞后",
    3: "R3 高负荷三槽溢流",
    4: "R4a 等量切槽(+105m尾迹)",
    5: "R4b 混合液停泵(+95m尾迹)",
}
REGIME_COLORS: dict[int, str] = {
    1: "#d9f0d3",
    2: "#bae6fd",
    3: "#ddd6fe",
    4: "#fde047",
    5: "#fecaca",
}
ROLE_SPECS: dict[str, tuple[str, str]] = {
    "poor_step_lag": ("滞后大步人工 (35%)", "#dc2626"),
    "medium_static_ff": ("标称静态前馈 (40%)", "#2563eb"),
    "good_spatial_ff": ("空间快调前馈 (25%)", "#16a34a"),
}


def select_10_representative_weeks() -> list[dict[str, Any]]:
    """Deterministically select 10 diverse weeks (2 calm, 5 partial, 3 all-regime) from `train_60`."""
    manifest = load_seed_manifest()
    details = manifest["week_details"]["train_60"]

    calm_wks = [w for w in details if w["archetype"] == "calm"]
    partial_wks = [w for w in details if w["archetype"] == "partial"]
    all_wks = [w for w in details[:30] if w["archetype"] == "all_regime"]

    selected: list[dict[str, Any]] = []
    seen_seeds: set[int] = set()
    seen_sigs: set[tuple[str, ...]] = set()

    def _add(w: dict[str, Any], category_zh: str) -> None:
        s = int(w["seed"])
        if s not in seen_seeds:
            seen_seeds.add(s)
            seen_sigs.add(tuple(w["present_regimes"]))
            selected.append({**w, "category_zh": category_zh})

    # 1) 2 Calm weeks (sorted by fewest regimes first so pure-R1 / simplest week comes first)
    for w in sorted(calm_wks, key=lambda x: len(x["present_regimes"]))[:2]:
        _add(w, "平稳周")

    # 2) 5 Partial-regime weeks with mutually DISTINCT present_regimes combinations!
    for w in sorted(partial_wks, key=lambda x: (len(x["present_regimes"]), int(x["seed"]))):
        if len([x for x in selected if x["category_zh"] == "部分工况周"]) >= 5:
            break
        sig = tuple(w["present_regimes"])
        if sig not in seen_sigs:
            _add(w, "部分工况周")
    for w in partial_wks:
        if len([x for x in selected if x["category_zh"] == "部分工况周"]) >= 5:
            break
        _add(w, "部分工况周")

    # 3) 3 All-regime weeks from Train-30
    for w in all_wks[:3]:
        _add(w, "全工况周")

    # Fallback pad to exact 10 if needed
    for w in details:
        if len(selected) >= 10:
            break
        _add(w, "代表周")

    return selected[:10]


def _simulate_week_pair(w_entry: dict[str, Any]) -> dict[str, Any]:
    seed = int(w_entry["seed"])
    cfg = make_v22_2d_config(enable_secondary_disturbances=True)
    pc = cfg.plant

    # 1. Behavior Pool rollout
    env_b = MultiRateLeachEnv(cfg)
    _, r_info_b = env_b.reset(seed=seed)
    cut_steps = env_b.cut_head_steps
    kept_steps = env_b.episode_steps

    pre_diags = r_info_b["pre_cut_diagnostics"]
    pre_fa1_5m = np.array([pre_diags[k * 5]["fa1_cmd_m3h"] for k in range(cut_steps)], dtype=np.float64)
    pre_fa2_5m = np.array([pre_diags[k * 5]["fa2_cmd_m3h"] for k in range(cut_steps)], dtype=np.float64)

    sched = WorkshopBehaviorSchedulerV22(cfg, seed=seed, exploration=True)
    sched.bumpless_init(r_info_b["fa2d_cmd0"], r_info_b["obs_1min"], r_info_b["warmup_obs_1min_seq"])

    cur_obs_1m = r_info_b["obs_1min"]
    step_roles: list[str] = []
    fa1_cmds: list[float] = []
    fa2_cmds: list[float] = []
    rews_b: list[float] = []
    cmd_deltas_b: list[float] = []
    obs_ret_b = 0.0

    for _ in range(kept_steps):
        role_now = sched.active_role
        fa2d_req = sched.decide(cur_obs_1m, dt_min=env_b.decision_minutes)
        _, r_k, _, _, s_info = env_b.step(fa2d_req)
        for o1 in s_info["obs_1min_seq"]:
            sched.observe_minute(o1)
        cur_obs_1m = s_info["obs_1min"]

        exec2d = s_info["fa2d_cmd_m3h"]
        step_roles.append(role_now)
        fa1_cmds.append(float(exec2d[0]))
        fa2_cmds.append(float(exec2d[1]))
        rews_b.append(float(r_k))
        cmd_deltas_b.append(float(s_info["cmd_delta_m3h"]))
        obs_ret_b += float(r_k)

    diag_b_kept = env_b.get_diagnostics()
    kpis_b = evaluate_5min_episode_metrics(
        diag_b_kept,
        obs_ret_b,
        cmd_deltas_b,
        fa_min_m3h=pc.fa_min_m3h,
        fa_max_m3h=pc.fa_max_m3h,
        fa1_bounds_m3h=pc.fa1_bounds_m3h,
        fa2_bounds_m3h=pc.fa2_bounds_m3h,
    )

    # 2. Same-sensor True-Latent Spatial FF+PID (knows ONLY Cf_true & beta_sol_true, uses noisy 3# pH_meas & 98m lag)
    env_tl = MultiRateLeachEnv(cfg)
    _, r_info_tl = env_tl.reset(seed=seed)
    ctrl_tl = GoodSpatialFF2DController(cfg, crew_bias_m3h=52.0, k_m3_bias=-2.95)
    ctrl_tl.reset(seed=seed * 31 + 17)
    ctrl_tl.bumpless_init(r_info_tl["fa2d_cmd0"], r_info_tl["obs_1min"], r_info_tl["warmup_obs_1min_seq"], dt_min_ref=5)
    cur_1m_tl = r_info_tl["obs_1min"]
    obs_ret_tl = 0.0
    cmd_deltas_tl: list[float] = []
    c_res = 0.81
    csup_eff = pc.csup_nom_gl + pc.csup_fe_hydrolysis_equiv_gl
    for _ in range(kept_steps):
        ex_tl = env_tl.base_env._cur_exo
        assert ex_tl is not None
        fa_ff_nom = ctrl_tl.inner._compute_fa_ff(1.0)
        fsup_al = ctrl_tl.inner._fsup_aligned
        fmix_al = ctrl_tl.inner._fmix_aligned
        liq_acid = fsup_al * (csup_eff - c_res) + fmix_al * (pc.cmix_nom_gl - c_res)
        solid_acid_nom = fa_ff_nom * (pc.cf_nom_gl - c_res) + liq_acid
        true_fa_ff = (solid_acid_nom * (ex_tl.beta_sol_true / pc.beta_sol_nom) - liq_acid) / max(50.0, ex_tl.cf_true_gl - c_res)
        fa2d_nom = ctrl_tl.decide(cur_1m_tl, dt_min=5)
        tot_tl = float(np.sum(fa2d_nom)) + (true_fa_ff - fa_ff_nom)
        f1_tl, f2_tl = ctrl_tl.splitter.split(tot_tl, dt_min=5, b_ext=ctrl_tl._err_fa2_bias(cur_1m_tl))
        ctrl_tl.inner._prev_cmd = float(f1_tl + f2_tl)
        _, rk_tl, _, _, s_info_tl = env_tl.step(np.array([f1_tl, f2_tl], dtype=np.float32))
        for o1_tl in s_info_tl["obs_1min_seq"]:
            ctrl_tl.observe_minute(o1_tl)
        cur_1m_tl = s_info_tl["obs_1min"]
        obs_ret_tl += float(rk_tl)
        cmd_deltas_tl.append(float(s_info_tl["cmd_delta_m3h"]))
    diag_tl_kept = env_tl.get_diagnostics()
    kpis_tl = evaluate_5min_episode_metrics(
        diag_tl_kept,
        obs_ret_tl,
        cmd_deltas_tl,
        fa_min_m3h=pc.fa_min_m3h,
        fa_max_m3h=pc.fa_max_m3h,
        fa1_bounds_m3h=pc.fa1_bounds_m3h,
        fa2_bounds_m3h=pc.fa2_bounds_m3h,
    )

    # 3. Omniscient Cascade Oracle 2D rollout on exact same seed & cut-head
    env_o = MultiRateLeachEnv(cfg)
    env_o.reset(seed=seed)
    diag_o_kept, obs_ret_o, cmd_deltas_o = run_oracle_2d_episode_loop(env_o, cfg)
    kpis_o = evaluate_5min_episode_metrics(
        diag_o_kept,
        obs_ret_o,
        cmd_deltas_o,
        fa_min_m3h=pc.fa_min_m3h,
        fa_max_m3h=pc.fa_max_m3h,
        fa1_bounds_m3h=pc.fa1_bounds_m3h,
        fa2_bounds_m3h=pc.fa2_bounds_m3h,
    )

    # Assemble continuous 0..124h timeline
    raw_b: list[dict[str, Any]] = []
    for idx_m, dp in enumerate(pre_diags, start=1):
        d = dict(dp)
        d["time_hr"] = float(idx_m) / 60.0
        raw_b.append(d)
    for idx_m, dk in enumerate(diag_b_kept, start=1):
        d = dict(dk)
        d["time_hr"] = 4.0 + float(idx_m) / 60.0
        raw_b.append(d)

    return {
        "meta": w_entry,
        "seed": seed,
        "raw_b": raw_b,
        "diag_b_kept": diag_b_kept,
        "diag_tl_kept": diag_tl_kept,
        "diag_o_kept": diag_o_kept,
        "pre_fa1_5m": pre_fa1_5m,
        "pre_fa2_5m": pre_fa2_5m,
        "step_roles": step_roles,
        "step_fa1": np.array(fa1_cmds, dtype=np.float64),
        "step_fa2": np.array(fa2_cmds, dtype=np.float64),
        "step_rews": np.array(rews_b, dtype=np.float64),
        "kpis_b": kpis_b,
        "kpis_tl": kpis_tl,
        "kpis_o": kpis_o,
    }


def _plot_v22_120h_figure(sim: dict[str, Any], fig_idx: int, out_path: Path) -> None:
    cut_hr = 4.0
    cut_min = 240
    cut_steps = 48

    meta = sim["meta"]
    seed = int(sim["seed"])
    raw_b = sim["raw_b"]
    d_b_kept = sim["diag_b_kept"]
    d_tl_kept = sim["diag_tl_kept"]
    d_o_kept = sim["diag_o_kept"]
    kb = sim["kpis_b"]
    ktl = sim["kpis_tl"]
    ko = sim["kpis_o"]

    t_all = np.array([float(d["time_hr"]) for d in raw_b], dtype=np.float64)
    t_pre = t_all[: cut_min + 1]
    t_kept = t_all[cut_min:]
    reg_kept = np.array([int(d["regime_id"]) for d in d_b_kept], dtype=np.int32)

    # Contiguous regime spans over 4..124h
    spans: list[tuple[float, float, int]] = []
    cur_r, s_i = int(reg_kept[0]), 0
    for i in range(1, len(reg_kept)):
        if int(reg_kept[i]) != cur_r:
            spans.append((float(t_kept[s_i]), float(t_kept[i - 1]), cur_r))
            cur_r, s_i = int(reg_kept[i]), i
    spans.append((float(t_kept[s_i]), float(t_kept[-1]), cur_r))

    fig, axs = plt.subplots(
        6,
        1,
        figsize=(17.2, 17.8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.15, 1.75, 1.65, 1.18, 1.15, 0.95]},
    )

    start_ph = float(d_b_kept[0]["pH3_true"])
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
            label="0–4h 固定无探索 medium_static_ff 切头段 (不入库)" if idx_ax == 0 else None,
        )
        ax.axvline(
            cut_hr,
            color="#dc2626",
            lw=2.2,
            ls="--",
            zorder=12,
            label=f"t=4h 无扰接管起点 (pH3={start_ph:.2f})" if idx_ax == 0 else None,
        )
        if idx_ax in (0, 2, 3):
            for t0_s, t1_s, rid in spans:
                if rid in (4, 5):
                    ax.axvspan(
                        t0_s,
                        t1_s,
                        facecolor=REGIME_COLORS[rid],
                        alpha=0.30,
                        edgecolor="#d97706" if rid == 4 else "#dc2626",
                        lw=0.9,
                        ls="-.",
                        zorder=1,
                    )

    # ---- Panel 1: pH3_true + Regime Ribbons + Post-Event Hydraulic Wake Hatching + Oracle ----
    ax0 = axs[0]
    present_rids: list[int] = []
    for t0_s, t1_s, rid in spans:
        ax0.axvspan(t0_s, t1_s, color=REGIME_COLORS[rid], alpha=0.48, zorder=0)
        if rid not in present_rids:
            present_rids.append(rid)
        if (t1_s - t0_s) >= 2.2:
            ax0.text(
                0.5 * (t0_s + t1_s),
                3.88,
                REGIME_ID_TO_NAME[rid],
                ha="center",
                va="top",
                fontsize=8.3,
                fontweight="bold",
                color="#1e293b",
            )
    wake_kept = np.array(
        [bool(d.get("iso_wake_active", False) or d.get("fmix_wake_active", False)) for d in d_b_kept],
        dtype=np.bool_,
    )
    if np.any(wake_kept):
        w_i = 0
        while w_i < len(wake_kept):
            if wake_kept[w_i]:
                w_j = w_i + 1
                while w_j < len(wake_kept) and wake_kept[w_j]:
                    w_j += 1
                ax0.axvspan(
                    float(t_kept[w_i]),
                    float(t_kept[w_j - 1]),
                    facecolor="none",
                    edgecolor="#64748b",
                    hatch="..",
                    alpha=0.35,
                    lw=0.0,
                    zorder=0.5,
                )
                w_i = w_j
            else:
                w_i += 1
    ax0.axhline(3.00, color="#dc2626", ls="--", lw=1.05)
    ax0.axhline(3.50, color="#ea580c", ls="--", lw=1.05)
    ax0.axhline(3.25, color="#334155", ls=":", lw=0.85, alpha=0.75)

    ax0.plot(t_pre, [d["pH3_true"] for d in raw_b[: cut_min + 1]], color="#475569", lw=1.25, alpha=0.80, zorder=4)
    ax0.plot(
        t_kept,
        [d["pH3_true"] for d in d_b_kept],
        color="#1d4ed8",
        lw=1.45,
        zorder=5,
        label=(
            f"三档轮班行为池 Behavior_Pool (总OOB={kb['OOB_pct']:.1f}% | "
            f"OAR={kb['OAR_below30_pct']:.1f}% | UAR={kb['UAR_above35_pct']:.1f}% | 步均回报={kb['Avg_Step_Return']:+.3f})"
        ),
    )
    ax0.plot(
        t_kept,
        [d["pH3_true"] for d in d_tl_kept],
        color="#059669",
        lw=1.25,
        ls="--",
        alpha=0.92,
        zorder=5.5,
        label=f"同传感器真值前馈 TrueLatent_FF (仅知Cf/β | OOB={ktl['OOB_pct']:.1f}% | 步均回报={ktl['Avg_Step_Return']:+.3f})",
    )
    ax0.plot(
        t_kept,
        [d["pH3_true"] for d in d_o_kept],
        color="#0f172a",
        lw=1.05,
        ls=":",
        alpha=0.82,
        zorder=6,
        label=f"全状态级联极限 OracleFFPID_5m (含槽内状态 | OOB={ko['OOB_pct']:.2f}% | 步均回报={ko['Avg_Step_Return']:+.3f})",
    )
    for sh in range(1, 15):
        ax0.axvline(cut_hr + sh * 8.0, color="#64748b", ls=":", lw=0.55, alpha=0.40)

    ph_min_b = min(float(d["pH3_true"]) for d in raw_b)
    ph_max_b = max(float(d["pH3_true"]) for d in raw_b)
    ax0.set_ylabel("3# 出口真实 pH3")
    ax0.set_ylim(min(2.35, max(1.75, ph_min_b - 0.12)), max(3.94, min(4.35, ph_max_b + 0.12)))
    reg_list_str = "+".join(meta["present_regimes"])
    ax0.set_title(
        f"V2.2-2D 预览图 #{fig_idx:02d}/10 · 【{meta['category_zh']}】 Seed {seed}（出现工况: {reg_list_str}）"
        f" | OOB={kb['OOB_pct']:.1f}% | 1#主阀占比={100*kb['Fa1_Share_mean']:.1f}% | 2#零位关断={kb['Fa2_Zero_pct']:.1f}%",
        fontsize=11.2,
        fontweight="bold",
        pad=10,
    )
    reg_patches = [
        Patch(facecolor=REGIME_COLORS[r], edgecolor="#64748b", alpha=0.72, label=REGIME_ZH[r])
        for r in sorted(present_rids)
    ]
    h0, l0 = ax0.get_legend_handles_labels()
    ax0.legend(h0 + reg_patches, l0 + [p.get_label() for p in reg_patches], loc="lower left", ncol=4, fontsize=7.6, framealpha=0.92)
    ax0.grid(alpha=0.22)

    # ---- Panel 2: Dual-Valve Commands Fa1 & Fa2 + 8h Crew Role Ribbon ----
    ax1 = axs[1]
    t5_pre = np.arange(cut_steps + 1) * 5.0 / 60.0
    t5 = cut_hr + np.arange(len(sim["step_fa1"])) * 5.0 / 60.0
    fa1_k = sim["step_fa1"]
    fa2_k = sim["step_fa2"]

    ax1.plot(t5_pre, np.append(sim["pre_fa1_5m"], fa1_k[0]), color="#64748b", lw=1.15, alpha=0.75)
    ax1.plot(t5_pre, np.append(sim["pre_fa2_5m"], fa2_k[0]), color="#94a3b8", lw=1.10, alpha=0.75)
    ax1.plot(t5, fa1_k + fa2_k, color="#475569", lw=1.05, ls="--", alpha=0.65, label="总废酸指令 Fa1+Fa2 (m³/h)")
    ax1.plot(t5, fa1_k, color="#1d4ed8", lw=1.55, zorder=5, label="1#主浸出慢阀 Fa1_cmd [20~175] (护栏 ≥1.95·M1)")
    ax1.plot(t5, fa2_k, color="#e11d48", lw=1.50, zorder=6, label="2#空间快调阀 Fa2_cmd [0~105] (<0.5零关断, 舒适比≤0.46)")
    ax1.plot(t_kept, [d["fa1_cmd_m3h"] for d in d_o_kept], color="#1e3a8a", lw=0.90, ls=":", alpha=0.60, label="Oracle Fa1")
    ax1.plot(t_kept, [d["fa2_cmd_m3h"] for d in d_o_kept], color="#9f1239", lw=0.90, ls=":", alpha=0.60, label="Oracle Fa2")
    ax1.axhline(0.0, color="#94a3b8", lw=0.7, ls=":")

    roles_5m = sim["step_roles"]
    seen_r: set[str] = set()
    r_patches: list[Patch] = []
    for s_idx in range(15):
        t_s0 = cut_hr + s_idx * 8.0
        t_s1 = cut_hr + (s_idx + 1) * 8.0
        rn = roles_5m[s_idx * 96]
        rlbl, rcol = ROLE_SPECS[rn]
        ax1.fill_between([t_s0, t_s1], 272.0, 286.0, color=rcol, alpha=0.82, zorder=7)
        ax1.axvline(t_s0, color="#64748b", ls=":", lw=0.55, alpha=0.40)
        if rn not in seen_r:
            seen_r.add(rn)
            r_patches.append(Patch(facecolor=rcol, alpha=0.82, label=f"8h轮班: {rlbl}"))

    ax1.set_ylabel("双阀废酸指令 (m³/h)")
    ax1.set_ylim(-8.0, 292.0)
    h1, l1 = ax1.get_legend_handles_labels()
    ax1.legend(h1 + r_patches, l1 + [p.get_label() for p in r_patches], loc="upper right", bbox_to_anchor=(0.996, 0.91), ncol=4, fontsize=7.5, framealpha=0.92)
    ax1.grid(alpha=0.24)

    # ---- Panel 3: 3-Tank Calcine M1, M2, M3 & M_tot ----
    ax2 = axs[2]
    m1_all = np.array([d["m1_true_th"] for d in raw_b], dtype=np.float64)
    m2_all = np.array([d["m2_true_th"] for d in raw_b], dtype=np.float64)
    m3_all = np.array([d["m3_true_th"] for d in raw_b], dtype=np.float64)
    mtot_all = m1_all + m2_all + m3_all
    m3_on_pct = 100.0 * float(np.mean(m3_all[cut_min:] > 0.5))

    ax2.plot(t_all, mtot_all, color="#0f172a", lw=1.35, ls="--", zorder=6, label="总焙砂 M_tot = M1+M2+M3 (实测档位单台异步阶梯 + 自然微波动)")
    ax2.plot(t_all, m1_all, color="#8c564b", lw=1.50, zorder=5, label="1#焙砂给料 M1 (t/h, 主档 20/25/26)")
    ax2.plot(t_all, m2_all, color="#16a34a", lw=1.45, zorder=5, label="2#焙砂给料 M2 (t/h, 主档 15/20/25, 错峰45–105m)")
    ax2.fill_between(t_all, 0.0, m3_all, color="#9333ea", alpha=0.18, zorder=3)
    ax2.plot(t_all, m3_all, color="#9333ea", lw=1.70, zorder=7, label=f"3#直投焙砂 M3 (开启占比={m3_on_pct:.1f}%: M1+M2≥50溢流联动 + R4a等量切槽)")
    ax2.set_ylabel("各槽及总焙砂 (t/h)")
    ax2.set_ylim(-1.5, 68.0)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.8, framealpha=0.92)
    ax2.grid(alpha=0.24)

    # ---- Panel 4: Fsup, Fmix (R4b pump-off) & Total Residence Time tau ----
    ax3 = axs[3]
    fsup_all = np.array([d["fsup_true_m3h"] for d in raw_b], dtype=np.float64)
    fmix_all = np.array([d["fmix_true_m3h"] for d in raw_b], dtype=np.float64)
    q_all = np.maximum(150.0, np.array([d["fa_true_m3h"] for d in raw_b]) + fsup_all + fmix_all)
    tau_all = 900.0 / (q_all / 60.0)

    l3a = ax3.plot(t_all, fsup_all, color="#0284c7", lw=1.35, label="酸浸上清液 Fsup (m³/h, 左轴)")
    l3b = ax3.plot(t_all, fmix_all, color="#ea580c", lw=1.35, label="混合液 Fmix (m³/h, R4b停泵归零, 左轴)")
    ax3.set_ylabel("液路流量 (m³/h)")
    ax3.set_ylim(-12.0, 420.0)
    ax3.grid(alpha=0.24)
    ax3_r = ax3.twinx()
    l3c = ax3_r.plot(t_all, tau_all, color="#6366f1", lw=1.20, ls="--", label="三槽总名义停留时间 τ (min, 右轴)")
    ax3_r.set_ylabel("停留时间 τ (min)", color="#6366f1")
    ax3_r.set_ylim(65.0, 195.0)
    lns3 = l3a + l3b + l3c
    ax3.legend(lns3, [x.get_label() for x in lns3], loc="upper right", ncol=3, fontsize=7.8, framealpha=0.90)

    # ---- Panel 5: Primary Unmeasured Latent Batches Cf(t) & beta_sol(t) ----
    ax4 = axs[4]
    cf_all = [float(d["cf_true_gl"]) for d in raw_b]
    beta_all = [float(d["beta_sol_true"]) * 100.0 for d in raw_b]
    l4a = ax4.plot(t_all, cf_all, color="#7e22ce", lw=1.50, label="主隐变量: 废酸游离酸浓度 Cf(t) ∈ [145, 195] g/L (12–26h换批)")
    ax4.set_ylabel("废酸浓度 Cf (g/L)", color="#7e22ce")
    ax4.set_ylim(138.0, 204.0)
    ax4.grid(alpha=0.24)
    ax4_r = ax4.twinx()
    l4b = ax4_r.plot(t_all, beta_all, color="#b45309", lw=1.35, ls="--", label="主隐变量: 焙砂可溶锌率 β_sol(t) ∈ [86.5%, 94.5%]")
    ax4_r.set_ylabel("可溶锌率 β_sol (%)", color="#b45309")
    ax4_r.set_ylim(85.0, 96.2)
    ax4.legend(l4a + l4b, [x.get_label() for x in (l4a + l4b)], loc="upper right", ncol=2, fontsize=7.9, framealpha=0.90)

    # ---- Panel 6: Bounded [-1, +1] Zero-Crossing Step Reward & Tank-1# Unreacted ZnO ----
    ax5 = axs[5]
    l5a = ax5.plot(
        t5,
        sim["step_rews"],
        color="#0284c7",
        lw=1.15,
        label=f"可观测步奖励 r_k ∈ [-1, +1] (3.0/3.5零分线, 均值={kb['Avg_Step_Return']:+.3f})",
    )
    ax5.axhline(0.0, color="#475569", ls="--", lw=0.85)
    ax5.set_ylabel("步奖励 r_k")
    ax5.set_ylim(-1.12, 1.12)
    ax5.grid(alpha=0.24)

    ax5_r = ax5.twinx()
    sz1_all = [float(d["s_zno_1_gl"]) for d in raw_b]
    l5b = ax5_r.plot(
        t_all,
        sz1_all,
        color="#b91c1c",
        lw=1.0,
        alpha=0.72,
        ls="-.",
        label=f"1#槽未溶ZnO固含 (酸败红线6g/L, 越限={kb['Sludge1_pct']:.2f}%)",
    )
    ax5_r.axhline(6.0, color="#b91c1c", lw=0.8, ls=":", alpha=0.6)
    ax5_r.set_ylabel("1#未溶ZnO (g/L)", color="#b91c1c")
    ax5_r.set_ylim(0.0, max(8.5, max(sz1_all) + 1.0))

    ax5.legend(l5a + l5b, [x.get_label() for x in (l5a + l5b)], loc="lower right", ncol=2, fontsize=7.8, framealpha=0.90)
    ax5.set_xlabel("总仿真时间 Time (hours：0–4h 固定切头舍弃 ｜ 4–124h 为正式入库的 120h = 1,440 步连续运行周)")
    ax5.set_xlim(0.0, 124.0)
    ax5.set_xticks([0, 4] + list(range(12, 125, 8)))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=155)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    selected = select_10_representative_weeks()
    out_dir = ROOT_V22 / "figs/v2_2_2d_60ep/campaigns_120h"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Simulating & rendering 10 representative 120h V2.2-2D campaigns -> {out_dir}...", flush=True)
    with ProcessPoolExecutor(max_workers=10, mp_context=mp.get_context("spawn")) as pool:
        sims = list(pool.map(_simulate_week_pair, selected))

    summary_rows: list[dict[str, Any]] = []
    for idx, sim in enumerate(sims, start=1):
        meta = sim["meta"]
        seed = int(sim["seed"])
        arch = str(meta["archetype"])
        fname = f"v22_campaign_{idx:02d}_{arch}_seed{seed}.png"
        fpath = out_dir / fname
        _plot_v22_120h_figure(sim, idx, fpath)
        kb = sim["kpis_b"]
        ktl = sim["kpis_tl"]
        ko = sim["kpis_o"]
        row = {
            "fig_index": idx,
            "file_name": fname,
            "file_path": str(fpath),
            "seed": seed,
            "archetype": arch,
            "category_zh": meta["category_zh"],
            "present_regimes": meta["present_regimes"],
            "shares": meta["shares"],
            "behav_oob_pct": round(kb["OOB_pct"], 2),
            "true_latent_oob_pct": round(ktl["OOB_pct"], 2),
            "oracle_oob_pct": round(ko["OOB_pct"], 2),
            "behav_step_ret": round(kb["Avg_Step_Return"], 3),
            "true_latent_step_ret": round(ktl["Avg_Step_Return"], 3),
            "fa1_share_pct": round(100.0 * kb["Fa1_Share_mean"], 1),
            "fa2_zero_pct": round(kb["Fa2_Zero_pct"], 1),
            "sludge1_pct": round(kb["Sludge1_pct"], 2),
        }
        summary_rows.append(row)
        print(
            f"  [#{idx:02d} {meta['category_zh']:5s} | Seed {seed}] regimes={'+'.join(meta['present_regimes']):18s} | "
            f"Behav={kb['OOB_pct']:5.1f}% | TrueLatent={ktl['OOB_pct']:4.1f}% | Oracle={ko['OOB_pct']:4.2f}% -> {fname}",
            flush=True,
        )

    idx_json = out_dir / "preview_10_campaigns_index.json"
    idx_json.write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done! Rendered 10 x 120h figures in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
