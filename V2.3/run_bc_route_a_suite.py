"""Route A Suite: 10ep BC Refinement (MSE + Matched Early-Stopping) & 10ep -> 30ep -> 60ep Scaling.

WINDOWS MULTIPROCESSING GUARDRAIL:
    Never import `torch` or `bc_torch_trainer` at top-level so spawned CPU closed-loop workers
    always satisfy `"torch" not in sys.modules`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any
import numpy as np

ROOT_V22 = Path(__file__).resolve().parent
if str(ROOT_V22) not in sys.path:
    sys.path.insert(0, str(ROOT_V22))

from bc_features import (
    PREVIEW_10_SEEDS,
    TRAIN_8_SEEDS,
    VAL_2_SEEDS,
    VAL_4_OFFICIAL_SEEDS,
    compute_delayed_advantage_cv,
    eval_bc_numpy_episode_worker,
    get_v22_nominal_ff_coeffs,
    score_delayed_advantage_with_frozen_ridge,
)
from closed_loop_eval import eval_baseline_worker, summarize_episode_records
from config import make_v22_2d_config

OFFICIAL_60EP_NPZ = ROOT_V22 / "datasets" / "v2_2_2d_60ep" / "zhuye_v22_2d_60ep.npz"
MANIFEST_JSON = ROOT_V22 / "seed_manifest.json"
ROUND1_REPORT_JSON = ROOT_V22 / "results" / "bc_10ep_suite" / "bc_10ep_full_report.json"
ROUND1_E5_NPZ = ROOT_V22 / "results" / "bc_10ep_suite" / "policies" / "E5_mix_delay_tcn_delta_mse_w1.npz"

OUT_DIR = ROOT_V22 / "results" / "bc_route_a"
POLICY_DIR = OUT_DIR / "policies"

VAL3_IN_P30: tuple[int, ...] = (10301, 10018, 10186)
VAL6_IN_P60: tuple[int, ...] = (10301, 10075, 10018, 10186, 10252, 10249)


def load_full_60ep() -> dict[str, np.ndarray]:
    with np.load(OFFICIAL_60EP_NPZ, allow_pickle=False) as d:
        return {k: d[k].copy() for k in d.files}


def slice_by_seeds(full_data: dict[str, np.ndarray], seeds: list[int] | tuple[int, ...]) -> dict[str, np.ndarray]:
    mask = np.isin(full_data["collect_seed"], seeds)
    return {k: v[mask] for k, v in full_data.items()}


def posthoc_adv_by_regime(
    tr_data: dict[str, np.ndarray],
    adv: np.ndarray,
    beta_list: tuple[float, ...] = (1.5, 3.0),
) -> dict[str, Any]:
    """Post-hoc diagnostic ONLY (never used in training): Role2 share overall and inside R4a/R2."""
    pid = tr_data["policy_id"]
    reg = tr_data["regime_id"]
    a_z = (adv - adv.mean()) / (adv.std() + 1e-8)

    out: dict[str, Any] = {}
    for label, sub_m in [("All", np.ones(len(adv), dtype=bool)), ("R4a", reg == 4), ("R2", reg == 2)]:
        res_sub: dict[str, Any] = {}
        # Baseline role shares
        res_sub["base_role2_pct"] = float(100.0 * np.mean(pid[sub_m] == 2))
        thr = float(np.quantile(adv, 0.65))
        top_m = sub_m & (adv >= thr)
        res_sub["top35_role2_pct"] = float(100.0 * np.mean(pid[top_m] == 2)) if top_m.any() else float("nan")
        for b in beta_list:
            w_min, w_max = (0.05, 15.0) if b >= 2.5 else (0.15, 8.0)
            w = np.clip(np.exp(b * np.clip(a_z, -4.0, 4.0)), w_min, w_max)
            w_s = w[sub_m]
            res_sub[f"awbc_b{b:.1f}_role2_pct"] = float(100.0 * np.sum(w_s[pid[sub_m] == 2]) / (np.sum(w_s) + 1e-12))
            res_sub[f"awbc_b{b:.1f}_role0_pct"] = float(100.0 * np.sum(w_s[pid[sub_m] == 0]) / (np.sum(w_s) + 1e-12))
        out[label] = res_sub
    return out


def aggregate_cl_records(records: list[dict[str, Any]]) -> dict[str, float]:
    agg = summarize_episode_records(records)
    for k in ("Rev2_Fa1_pct", "Rev2_Fa2_pct", "Spk8_Fa1_cnt", "Spk8_Fa2_cnt", "AntiPhase_pct"):
        vals = [r[k] for r in records if k in r]
        agg[k] = float(np.mean(vals)) if vals else float("nan")
    return agg


def make_route_a_plots(
    rows: list[dict[str, Any]],
    round1_oobs: dict[str, float],
    ref_val4: dict[str, dict[str, float]],
    traces_20152: dict[str, list[dict[str, Any]]],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    by_id = {r["id"]: r for r in rows}

    # ------------------------------------------------------------------
    # Fig 1: 4-Panel Route A Refinement & 10 -> 30 -> 60ep Scaling Dashboard
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=150)

    # Panel A: 10ep Round-1 vs Route-A Refinement (MSE + Matched Early Stopping)
    ax = axes[0, 0]
    pairs = [
        ("E3 -> A1\n(Plain BC)", round1_oobs.get("E3", np.nan), by_id["A1"]["Val4_OOB_pct"]),
        ("E5 -> A1\n(MSE Reg)", round1_oobs.get("E5", np.nan), by_id["A1"]["Val4_OOB_pct"]),
        ("E4 -> A2\n(w_act=2)", round1_oobs.get("E4", np.nan), by_id["A2"]["Val4_OOB_pct"]),
        ("E6 -> A3\n(Top35Adv)", round1_oobs.get("E6", np.nan), by_id["A3"]["Val4_OOB_pct"]),
        ("E7 -> A4\n(AWBC 1.5)", round1_oobs.get("E7", np.nan), by_id["A4"]["Val4_OOB_pct"]),
        ("E7 -> A5\n(AWBC 3.0)", round1_oobs.get("E7", np.nan), by_id["A5"]["Val4_OOB_pct"]),
    ]
    xp = np.arange(len(pairs))
    wb = 0.36
    b1 = ax.bar(xp - wb / 2, [p[1] for p in pairs], width=wb, label="Round-1 (Huber / Unmatched ES)", color="#bdbdbd", edgecolor="black", linewidth=0.7)
    b2 = ax.bar(xp + wb / 2, [p[2] for p in pairs], width=wb, label="Route-A (MSE + Matched ES + Reg)", color="#1f77b4", edgecolor="black", linewidth=0.7)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.axhline(ref_val4["Behavior_Pool"]["All_OOB_pct"], color="#ff7f0e", linestyle="-.", linewidth=1.4, label=f"Behavior_Pool ({ref_val4['Behavior_Pool']['All_OOB_pct']:.1f}%)")
    ax.axhline(ref_val4["GoodSpatialFF_5m"]["All_OOB_pct"], color="#2ca02c", linestyle="--", linewidth=1.4, label=f"GoodSpatialFF ({ref_val4['GoodSpatialFF_5m']['All_OOB_pct']:.1f}%)")
    ax.set_xticks(xp)
    ax.set_xticklabels([p[0] for p in pairs], fontsize=8.5)
    ax.set_ylabel("Held-out Val-4 120h OOB% (lower is better)")
    ax.set_title("(A) 10-Week BC Refinement: Fixing Huber Shrinkage & Mismatched Early-Stop")
    ax.set_ylim(0, 56)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # Panel B: 10ep -> 30ep -> 60ep Scaling Curves
    ax = axes[0, 1]
    scales = [10, 30, 60]
    curves = [
        ("Plain BC-MSE", [by_id["A1"]["Val4_OOB_pct"], by_id["S30_BC"]["Val4_OOB_pct"], by_id["S60_BC"]["Val4_OOB_pct"]], "#1f77b4", "o-"),
        ("AWBC-MSE (beta=1.5)", [by_id["A4"]["Val4_OOB_pct"], by_id["S30_AW15"]["Val4_OOB_pct"], by_id["S60_AW15"]["Val4_OOB_pct"]], "#ff7f0e", "s-"),
        ("AWBC-MSE (beta=3.0)", [by_id["A5"]["Val4_OOB_pct"], by_id["S30_AW30"]["Val4_OOB_pct"], by_id["S60_AW30"]["Val4_OOB_pct"]], "#9467bd", "^-"),
    ]
    for cname, ys, col, fmt in curves:
        ax.plot(scales, ys, fmt, color=col, linewidth=2.2, markersize=7, label=cname)
        for sx, sy in zip(scales, ys):
            ax.annotate(f"{sy:.1f}%", (sx, sy), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color=col, fontweight="bold")
    ax.axhline(ref_val4["Behavior_Pool"]["All_OOB_pct"], color="#7f7f7f", linestyle="-.", linewidth=1.4, label=f"Behavior_Pool ({ref_val4['Behavior_Pool']['All_OOB_pct']:.1f}%)")
    ax.axhline(ref_val4["GoodSpatialFF_5m"]["All_OOB_pct"], color="#2ca02c", linestyle="--", linewidth=1.4, label=f"GoodSpatialFF ({ref_val4['GoodSpatialFF_5m']['All_OOB_pct']:.1f}%)")
    ax.set_xticks(scales)
    ax.set_xticklabels(["10 weeks\n(14.4k)", "30 weeks\n(43.2k)", "60 weeks\n(86.4k)"], fontsize=9)
    ax.set_ylabel("Held-out Val-4 120h OOB%")
    ax.set_title("(B) Dataset Scaling Curve (10ep -> 30ep -> 60ep) on Official Val-4")
    ax.set_ylim(14, max(max(c[1]) for c in curves) + 6)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel C: Per-Regime OOB% Heatmap across Scaling & Methods
    ax = axes[1, 0]
    regimes = ["R1", "R2", "R3", "R4a", "R4b"]
    pick_ids = ["A1", "A4", "A5", "S30_BC", "S30_AW15", "S60_BC", "S60_AW15", "S60_AW30"]
    picked = [by_id[i] for i in pick_ids]
    mat = np.array([[r[f"Val4_{rk}_OOB"] for rk in regimes] for r in picked], dtype=float)
    row_labels = [f"{r['id']} ({r['Val4_OOB_pct']:.1f}%)" for r in picked]
    mat = np.vstack([
        mat,
        [[ref_val4["Behavior_Pool"][f"{rk}_OOB_pct"] for rk in regimes]],
        [[ref_val4["GoodSpatialFF_5m"][f"{rk}_OOB_pct"] for rk in regimes]],
    ])
    row_labels += [
        f"Ref: BehavPool ({ref_val4['Behavior_Pool']['All_OOB_pct']:.1f}%)",
        f"Ref: GoodSpat ({ref_val4['GoodSpatialFF_5m']['All_OOB_pct']:.1f}%)",
    ]
    im = ax.imshow(mat, cmap="RdYlGn_r", aspect="auto", vmin=8, vmax=52)
    ax.set_xticks(np.arange(len(regimes)))
    ax.set_xticklabels(regimes, fontsize=9.5)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8,
                    color="white" if v > 38 or v < 14 else "black", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="OOB%")
    ax.set_title("(C) Val-4 Per-Regime OOB% Heatmap (10ep / 30ep / 60ep)")

    # Panel D: Val-4 Step Return vs R4a OOB% Scatter
    ax = axes[1, 1]
    sc_colors = {"10ep": "#1f77b4", "30ep": "#ff7f0e", "60ep": "#2ca02c"}
    for r in rows:
        c = sc_colors.get(r["scale"], "#9467bd")
        ax.scatter(r["Val4_R4a_OOB"], r["Val4_Step_Ret"], s=95, color=c, edgecolor="black", zorder=4)
        ax.annotate(r["id"], (r["Val4_R4a_OOB"], r["Val4_Step_Ret"]), textcoords="offset points", xytext=(5, 4), fontsize=8, fontweight="bold")
    for rk, mk, col in [("Behavior_Pool", "D", "#7f7f7f"), ("GoodSpatialFF_5m", "*", "#d62728")]:
        ax.scatter(ref_val4[rk]["R4a_OOB_pct"], ref_val4[rk]["Avg_Step_Return"], s=150 if mk == "*" else 90, marker=mk, color=col, edgecolor="black", zorder=5, label=rk)
    for sk, col in sc_colors.items():
        ax.scatter([], [], s=75, color=col, edgecolor="black", label=f"BC {sk}")
    ax.set_xlabel("Val-4 R4a Iso-Shift OOB% (lower is better)")
    ax.set_ylabel("Val-4 Avg Step Return (higher is better)")
    ax.set_title("(D) Val-4 Step Return vs R4a OOB% (All Route-A Models)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower left")

    fig.suptitle("V2.2-2D Route A: BC Refinement (MSE + Matched Early-Stop) & 10->30->60ep Scaling", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT_DIR / "fig_ra1_refinement_and_scaling.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: 120h Closed-Loop Overlay on Val-4 Seed 20152
    # ------------------------------------------------------------------
    if traces_20152:
        d0 = next(iter(traces_20152.values()))
        t_h = np.arange(len(d0), dtype=np.float64) / 60.0
        m1 = np.array([r["m1_true_th"] for r in d0])
        m2 = np.array([r["m2_true_th"] for r in d0])
        m3 = np.array([r["m3_true_th"] for r in d0])
        fmix = np.array([r["fmix_true_m3h"] for r in d0])
        reg_id = np.array([r.get("regime_id", 1) for r in d0])

        fig2, axs = plt.subplots(4, 1, figsize=(16, 11.2), sharex=True, dpi=150,
                                 gridspec_kw={"height_ratios": [1.35, 1.0, 1.0, 0.95]})
        reg_colors = {2: "#cce5ff", 3: "#ffe5cc", 4: "#f3d6ff", 5: "#ffd6d6"}
        for rid, rc in reg_colors.items():
            in_r = (reg_id == rid).astype(int)
            diff_r = np.diff(np.concatenate([[0], in_r, [0]]))
            for st, en in zip(np.where(diff_r == 1)[0], np.where(diff_r == -1)[0]):
                for a_i in axs:
                    a_i.axvspan(t_h[st], t_h[min(en, len(t_h) - 1)], color=rc, alpha=0.22, linewidth=0)

        axs[0].axhspan(3.0, 3.5, color="#d9f2d9", alpha=0.35, label="Target Band [3.0, 3.5]")
        axs[0].axhline(3.25, color="#2ca02c", linestyle=":", linewidth=1.0, alpha=0.6)

        styles = [
            ("#2ca02c", "-", 1.7, 0.90),
            ("#7f7f7f", "--", 1.25, 0.72),
            ("#9467bd", ":", 1.4, 0.85),
            ("#1f77b4", "-", 1.5, 0.90),
            ("#ff7f0e", "-", 1.6, 0.92),
            ("#d62728", "-", 1.8, 0.95),
        ]
        for (label, diag), (col, ls, lw, alp) in zip(traces_20152.items(), styles):
            ph_t = np.array([r["pH3_true"] for r in diag])
            fa1_c = np.array([r["fa1_cmd_m3h"] for r in diag])
            fa2_c = np.array([r["fa2_cmd_m3h"] for r in diag])
            oob = float(np.mean((ph_t < 3.0) | (ph_t > 3.5)) * 100.0)
            axs[0].plot(t_h, ph_t, color=col, linestyle=ls, linewidth=lw, alpha=alp, label=f"{label} (OOB {oob:.1f}%)")
            axs[1].plot(t_h, fa1_c, color=col, linestyle=ls, linewidth=lw, alpha=alp)
            axs[2].plot(t_h, fa2_c, color=col, linestyle=ls, linewidth=lw, alpha=alp)

        axs[0].set_ylabel("Tank 3# pH3_true")
        axs[0].set_ylim(2.4, 4.1)
        axs[0].grid(alpha=0.25)
        axs[0].legend(loc="upper right", ncol=3, fontsize=8.5)
        axs[1].set_ylabel("Fa1_cmd (m3/h)")
        axs[1].grid(alpha=0.25)
        axs[2].set_ylabel("Fa2_cmd (m3/h)")
        axs[2].grid(alpha=0.25)

        axs[3].plot(t_h, m1, label="M1 (t/h)", color="#1f77b4", linewidth=1.2)
        axs[3].plot(t_h, m2, label="M2 (t/h)", color="#ff7f0e", linewidth=1.2)
        axs[3].plot(t_h, m3, label="M3 (t/h)", color="#9467bd", linewidth=1.4)
        ax3r = axs[3].twinx()
        ax3r.plot(t_h, fmix, label="Fmix (m3/h)", color="#d62728", linestyle="--", linewidth=1.0, alpha=0.65)
        axs[3].set_ylabel("Calcine M1/M2/M3 (t/h)")
        ax3r.set_ylabel("Fmix (m3/h)", color="#d62728")
        axs[3].set_xlabel("Time (hours) | Shaded: Blue=R2, Orange=R3, Purple=R4a, Red=R4b")
        axs[3].grid(alpha=0.25)
        h1, l1 = axs[3].get_legend_handles_labels()
        h2, l2 = ax3r.get_legend_handles_labels()
        axs[3].legend(h1 + h2, l1 + l2, loc="upper right", ncol=4, fontsize=8.5)

        fig2.suptitle("Route A 120h Closed-Loop Overlay — Held-Out Val-4 Seed 20152 (10ep vs 30ep vs 60ep)", fontsize=13, fontweight="bold")
        fig2.tight_layout(rect=(0, 0, 1, 0.965))
        fig2.savefig(OUT_DIR / "fig_ra2_val4_seed20152_overlay.png", dpi=150)
        plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    gamma_m, k_sup, k_mix = get_v22_nominal_ff_coeffs()

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    p30_seeds = list(manifest["train_prefixes"]["prefix_30"]["seeds"])
    p60_seeds = list(manifest["train_prefixes"]["prefix_60"]["seeds"])

    full_60 = load_full_60ep()
    assert full_60["observations"].shape == (60 * 1440, 160)

    # Build strictly whole-week Train / Offline-Val splits for 10ep, 30ep, 60ep
    splits: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {
        "10ep": (slice_by_seeds(full_60, TRAIN_8_SEEDS), slice_by_seeds(full_60, VAL_2_SEEDS)),
        "30ep": (
            slice_by_seeds(full_60, [s for s in p30_seeds if s not in VAL3_IN_P30]),
            slice_by_seeds(full_60, VAL3_IN_P30),
        ),
        "60ep": (
            slice_by_seeds(full_60, [s for s in p60_seeds if s not in VAL6_IN_P60]),
            slice_by_seeds(full_60, VAL6_IN_P60),
        ),
    }

    # Compute zero-leakage delayed advantage Â_[12:36] on Train AND score Offline-Val with frozen Train Ridge
    adv_by_scale: dict[str, dict[str, Any]] = {}
    posthoc_by_scale: dict[str, Any] = {}
    print("=" * 86)
    print("Route A: Computing Zero-Leakage Delayed Advantage Â_[12:36] across 10ep / 30ep / 60ep")
    print("=" * 86)
    for sk in ("10ep", "30ep", "60ep"):
        tr_d, va_d = splits[sk]
        adv_tr = compute_delayed_advantage_cv(
            tr_d["observations"],
            tr_d["rewards"],
            tr_d["collect_seed"],
            gamma_m=gamma_m,
            k_sup=k_sup,
            k_mix=k_mix,
            h_start=12,
            h_end=36,
            gamma=0.97,
            ridge_lambda=100.0,
        )
        adv_va = score_delayed_advantage_with_frozen_ridge(
            va_d["observations"],
            va_d["rewards"],
            va_d["collect_seed"],
            ridge_mu=adv_tr["ridge_full_mu"],
            ridge_sd=adv_tr["ridge_full_sd"],
            ridge_w=adv_tr["ridge_full_w"],
            gamma_m=gamma_m,
            k_sup=k_sup,
            k_mix=k_mix,
            h_start=12,
            h_end=36,
            gamma=0.97,
        )
        adv_by_scale[sk] = {"train": adv_tr["advantage"], "val": adv_va, "v_cv_r2": adv_tr["v_cv_r2"]}
        ph = posthoc_adv_by_regime(tr_d, adv_tr["advantage"])
        posthoc_by_scale[sk] = {"v_cv_r2": adv_tr["v_cv_r2"], "n_train": int(len(tr_d["rewards"])), "by_regime": ph}
        print(
            f"[{sk}] N_tr={len(tr_d['rewards']):5d}, N_va={len(va_d['rewards']):4d}, CV Ridge R2={adv_tr['v_cv_r2']:.3f} | "
            f"Post-hoc Role2% All: base={ph['All']['base_role2_pct']:.1f}% -> AW1.5={ph['All']['awbc_b1.5_role2_pct']:.1f}%, AW3.0={ph['All']['awbc_b3.0_role2_pct']:.1f}% | "
            f"Inside R4a: base={ph['R4a']['base_role2_pct']:.1f}% -> AW1.5={ph['R4a']['awbc_b1.5_role2_pct']:.1f}%, AW3.0={ph['R4a']['awbc_b3.0_role2_pct']:.1f}%"
        )

    # Lazy import PyTorch trainer inside main() ONLY
    from bc_torch_trainer import BCTrainConfig, train_bc_model

    def _cfg(
        name: str,
        *,
        active_weight: float = 1.0,
        filter_mode: str = "none",
        awbc_beta: float = 1.5,
        awbc_w_min: float = 0.15,
        awbc_w_max: float = 8.0,
        batch_size: int = 256,
        epochs: int = 100,
    ) -> BCTrainConfig:
        return BCTrainConfig(
            name=name,
            arch="delay_tcn",
            action_type="delta",
            loss_type="mse",
            active_weight=active_weight,
            filter_mode=filter_mode,
            awbc_beta=awbc_beta,
            awbc_w_min=awbc_w_min,
            awbc_w_max=awbc_w_max,
            fa_input_noise_fa1=0.6,
            fa_input_noise_fa2=0.4,
            dropout=0.10,
            lr=5e-4,
            weight_decay=5e-3,
            batch_size=batch_size,
            epochs=epochs,
            min_epoch=3,
            match_val_weights=True,
            seed=args.seed,
        )

    experiments: list[tuple[str, str, str, BCTrainConfig]] = [
        # Part 1: 10ep Refinement (direct fix for Round-1 E3/E4/E5/E6/E7)
        ("A1", "10ep", "10ep BC-MSE", _cfg("A1_10ep_bc_mse_reg", batch_size=256, epochs=100)),
        ("A2", "10ep", "10ep MSE w=2", _cfg("A2_10ep_mse_w2", active_weight=2.0, batch_size=256, epochs=100)),
        ("A3", "10ep", "10ep Top35-MSE", _cfg("A3_10ep_top35_adv_mse", filter_mode="top_adv_35", batch_size=128, epochs=110)),
        ("A4", "10ep", "10ep AWBC1.5", _cfg("A4_10ep_awbc15_mse", filter_mode="awbc_adv", awbc_beta=1.5, batch_size=256, epochs=100)),
        ("A5", "10ep", "10ep AWBC3.0", _cfg("A5_10ep_awbc30_mse", filter_mode="awbc_adv", awbc_beta=3.0, awbc_w_min=0.05, awbc_w_max=15.0, batch_size=256, epochs=100)),
        # Part 2: 30ep Scaling
        ("S30_BC", "30ep", "30ep BC-MSE", _cfg("S30_30ep_bc_mse_reg", batch_size=512, epochs=80)),
        ("S30_AW15", "30ep", "30ep AWBC1.5", _cfg("S30_30ep_awbc15_mse", filter_mode="awbc_adv", awbc_beta=1.5, batch_size=512, epochs=80)),
        ("S30_AW30", "30ep", "30ep AWBC3.0", _cfg("S30_30ep_awbc30_mse", filter_mode="awbc_adv", awbc_beta=3.0, awbc_w_min=0.05, awbc_w_max=15.0, batch_size=512, epochs=80)),
        # Part 3: 60ep Scaling
        ("S60_BC", "60ep", "60ep BC-MSE", _cfg("S60_60ep_bc_mse_reg", batch_size=512, epochs=70)),
        ("S60_AW15", "60ep", "60ep AWBC1.5", _cfg("S60_60ep_awbc15_mse", filter_mode="awbc_adv", awbc_beta=1.5, batch_size=512, epochs=70)),
        ("S60_AW30", "60ep", "60ep AWBC3.0", _cfg("S60_60ep_awbc30_mse", filter_mode="awbc_adv", awbc_beta=3.0, awbc_w_min=0.05, awbc_w_max=15.0, batch_size=512, epochs=70)),
    ]

    train_reports: dict[str, dict[str, Any]] = {}
    print("\n--- Training 11 Route-A Models on RTX 5050 GPU ---")
    for eid, scale, tag, bcfg in experiments:
        tr_d, va_d = splits[scale]
        adv_tr_arg = adv_by_scale[scale]["train"] if bcfg.filter_mode != "none" else None
        adv_va_arg = adv_by_scale[scale]["val"] if bcfg.filter_mode != "none" else None
        npz_out = POLICY_DIR / f"{bcfg.name}.npz"
        res = train_bc_model(
            bcfg,
            obs_train=tr_d["observations"],
            act_train=tr_d["actions"],
            obs_val=va_d["observations"],
            act_val=va_d["actions"],
            gamma_m=gamma_m,
            k_sup=k_sup,
            k_mix=k_mix,
            sample_advantage_train=adv_tr_arg,
            sample_advantage_val=adv_va_arg,
            save_npz_path=npz_out,
        )
        rc = {k: v for k, v in res.items() if k not in ("keep_mask", "sample_weights")}
        rc["id"] = eid
        rc["scale"] = scale
        rc["tag"] = tag
        train_reports[eid] = rc
        om = rc["offline_val2"]
        print(
            f"[{eid:8s} {scale}] {rc['train_time_sec']:5.1f}s ep={rc['best_epoch']:2d} parity={rc['export_parity_max_err']:.1e} | "
            f"dFa_R2(F1/F2/Tot)={om['dFa_R2_Fa1']:+.3f}/{om['dFa_R2_Fa2']:+.3f}/{om['dFa_R2_Tot']:+.3f} | "
            f"DirAcc={om['Active_DirAcc_Tot_pct']:5.1f}% MagR={om['Active_MagRatio_Tot']:.2f}"
        )

    # ------------------------------------------------------------------
    # Parallel 120h Closed-Loop Evaluation on Official Val-4 (ZERO torch in workers!)
    # ------------------------------------------------------------------
    print(f"\n--- Running Official Val-4 120h Closed-Loop Evaluations (workers={args.workers}) ---")
    t_eval = time.time()
    bc_jobs: list[tuple[str, int, bool]] = []
    bc_meta: list[tuple[str, int]] = []
    for eid, _scale, _tag, _bcfg in experiments:
        npz_p = train_reports[eid]["npz_path"]
        for s in VAL_4_OFFICIAL_SEEDS:
            bc_jobs.append((npz_p, int(s), int(s) == 20152))
            bc_meta.append((eid, int(s)))

    # Also grab Round-1 E5 trace on 20152 for direct overlay comparison
    e5_has_npz = ROUND1_E5_NPZ.exists()
    if e5_has_npz:
        bc_jobs.append((str(ROUND1_E5_NPZ), 20152, True))
        bc_meta.append(("R1_E5", 20152))

    base_cfg = make_v22_2d_config()
    ref_kinds = ("GoodSpatialFF_5m", "Behavior_Pool", "SkilledManualEventFF_5m", "StaticFFPID_5m")
    ref_jobs: list[tuple[Any, str, str, int, bool]] = []
    ref_meta: list[tuple[str, int]] = []
    for rk in ref_kinds:
        for s in VAL_4_OFFICIAL_SEEDS:
            ref_jobs.append((base_cfg, rk, "S3_multi_ou_drift", int(s), (int(s) == 20152 and rk in ("GoodSpatialFF_5m", "Behavior_Pool"))))
            ref_meta.append((rk, int(s)))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        bc_raw = list(ex.map(eval_bc_numpy_episode_worker, bc_jobs))
        ref_raw = list(ex.map(eval_baseline_worker, ref_jobs))
    print(f"[Closed-Loop Eval] Completed {len(bc_raw) + len(ref_raw)} x 120h episodes in {time.time() - t_eval:.1f}s")

    bc_va_recs: dict[str, list[dict[str, Any]]] = {eid: [] for eid, _, _, _ in experiments}
    traces_20152_all: dict[str, list[dict[str, Any]]] = {}
    for (eid, s), rec in zip(bc_meta, bc_raw):
        tr = rec.pop("diagnostics", None)
        if eid == "R1_E5":
            if tr is not None:
                traces_20152_all["R1_E5 (10ep)"] = tr
            continue
        bc_va_recs[eid].append(rec)
        if s == 20152 and tr is not None:
            traces_20152_all[eid] = tr

    ref_va_recs: dict[str, list[dict[str, Any]]] = {rk: [] for rk in ref_kinds}
    for (rk, s), rec in zip(ref_meta, ref_raw):
        tr = rec.pop("diagnostics", None)
        ref_va_recs[rk].append(rec)
        if s == 20152 and tr is not None:
            traces_20152_all[rk] = tr

    ref_val4_agg = {rk: summarize_episode_records(recs) for rk, recs in ref_va_recs.items()}

    # Load Round-1 OOBs for side-by-side comparison plot
    round1_oobs: dict[str, float] = {}
    if ROUND1_REPORT_JSON.exists():
        r1 = json.loads(ROUND1_REPORT_JSON.read_text(encoding="utf-8"))
        for k, v in r1.get("experiments", {}).items():
            round1_oobs[k] = float(v["val4_summary"]["All_OOB_pct"])

    rows: list[dict[str, Any]] = []
    full_out: dict[str, Any] = {
        "posthoc_advantage_audit": posthoc_by_scale,
        "ref_val4_baselines": ref_val4_agg,
        "round1_val4_oobs": round1_oobs,
        "experiments": {},
    }

    print("\n" + "=" * 120)
    print(
        f"{'ID':9s} {'Scale':5s} {'ep':>2s} | {'OffR2':>6s} {'Dir%':>5s} {'MagR':>4s} | "
        f"{'Val4_OOB':>8s} {'Worst':>6s} {'R1':>5s} {'R2':>5s} {'R3':>5s} {'R4a':>5s} {'R4b':>5s} | "
        f"{'OAR/UAR':>9s} {'RMSE':>5s} {'Ret':>6s} {'dFa':>4s} {'Rev1':>4s} {'Fa2Z':>4s}"
    )
    print("-" * 120)

    for eid, scale, tag, _bcfg in experiments:
        va_agg = aggregate_cl_records(bc_va_recs[eid])
        om = train_reports[eid]["offline_val2"]
        row = {
            "id": eid,
            "scale": scale,
            "tag": tag,
            "best_epoch": train_reports[eid]["best_epoch"],
            "train_time_sec": train_reports[eid]["train_time_sec"],
            "Off_dFa_R2_Tot": om["dFa_R2_Tot"],
            "Off_DirAcc_Tot": om["Active_DirAcc_Tot_pct"],
            "Off_MagRatio_Tot": om["Active_MagRatio_Tot"],
            "Val4_OOB_pct": va_agg["All_OOB_pct"],
            "Val4_WorstEp_OOB": va_agg["Worst_Week_OOB_pct"],
            "Val4_R1_OOB": va_agg["R1_OOB_pct"],
            "Val4_R2_OOB": va_agg["R2_OOB_pct"],
            "Val4_R3_OOB": va_agg["R3_OOB_pct"],
            "Val4_R4a_OOB": va_agg["R4a_OOB_pct"],
            "Val4_R4b_OOB": va_agg["R4b_OOB_pct"],
            "Val4_OAR_pct": va_agg["OAR_below30_pct"],
            "Val4_UAR_pct": va_agg["UAR_above35_pct"],
            "Val4_RMSE_325": va_agg["RMSE_325"],
            "Val4_Step_Ret": va_agg["Avg_Step_Return"],
            "Val4_Mean_dFa": va_agg["Mean_step_dFa_cmd"],
            "Val4_Rev2_Fa1": va_agg["Rev2_Fa1_pct"],
            "Val4_Spk8_Fa1": va_agg["Spk8_Fa1_cnt"],
            "Val4_AntiPhase_pct": va_agg["AntiPhase_pct"],
            "Val4_Sludge1_pct": va_agg["Sludge1_pct"],
            "Val4_Fa1_Share_pct": va_agg["Fa1_Share_mean"] * 100.0,
            "Val4_Fa2_Zero_pct": va_agg["Fa2_Zero_pct"],
        }
        rows.append(row)
        full_out["experiments"][eid] = {
            "train_report": train_reports[eid],
            "val4_summary": va_agg,
            "val4_episodes": bc_va_recs[eid],
        }
        print(
            f"{eid:9s} {scale:5s} {train_reports[eid]['best_epoch']:2d} | "
            f"{om['dFa_R2_Tot']:+6.3f} {om['Active_DirAcc_Tot_pct']:5.1f} {om['Active_MagRatio_Tot']:4.2f} | "
            f"{va_agg['All_OOB_pct']:7.2f}% {va_agg['Worst_Week_OOB_pct']:5.1f}% "
            f"{va_agg['R1_OOB_pct']:5.1f} {va_agg['R2_OOB_pct']:5.1f} {va_agg['R3_OOB_pct']:5.1f} "
            f"{va_agg['R4a_OOB_pct']:5.1f} {va_agg['R4b_OOB_pct']:5.1f} | "
            f"{va_agg['OAR_below30_pct']:4.1f}/{va_agg['UAR_above35_pct']:4.1f} "
            f"{va_agg['RMSE_325']:.3f} {va_agg['Avg_Step_Return']:+6.3f} {va_agg['Mean_step_dFa_cmd']:4.2f} "
            f"{va_agg['Rev2_Fa1_pct']:4.1f} {va_agg['Fa2_Zero_pct']:4.1f}"
        )

    print("-" * 120)
    for rk in ref_kinds:
        ra = ref_val4_agg[rk]
        print(
            f"REF_{rk[:5]:5s} {'--':5s} {'--':>2s} | {'--':>6s} {'--':>5s} {'--':>4s} | "
            f"{ra['All_OOB_pct']:7.2f}% {ra['Worst_Week_OOB_pct']:5.1f}% "
            f"{ra['R1_OOB_pct']:5.1f} {ra['R2_OOB_pct']:5.1f} {ra['R3_OOB_pct']:5.1f} "
            f"{ra['R4a_OOB_pct']:5.1f} {ra['R4b_OOB_pct']:5.1f} | "
            f"{ra['OAR_below30_pct']:4.1f}/{ra['UAR_above35_pct']:4.1f} "
            f"{ra['RMSE_325']:.3f} {ra['Avg_Step_Return']:+6.3f} {ra['Mean_step_dFa_cmd']:4.2f} "
            f"{'--':>4s} {ra['Fa2_Zero_pct']:4.1f}"
        )
    print("=" * 120)

    csv_path = OUT_DIR / "bc_route_a_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (OUT_DIR / "bc_route_a_full_report.json").write_text(
        json.dumps(full_out, indent=2, default=str), encoding="utf-8"
    )

    # Select best model at each scale for 120h overlay plot on Seed 20152
    best_10 = min([r for r in rows if r["scale"] == "10ep"], key=lambda r: r["Val4_OOB_pct"])["id"]
    best_30 = min([r for r in rows if r["scale"] == "30ep"], key=lambda r: r["Val4_OOB_pct"])["id"]
    best_60 = min([r for r in rows if r["scale"] == "60ep"], key=lambda r: r["Val4_OOB_pct"])["id"]

    overlay_dict: dict[str, list[dict[str, Any]]] = {
        "GoodSpatialFF_5m": traces_20152_all["GoodSpatialFF_5m"],
        "Behavior_Pool": traces_20152_all["Behavior_Pool"],
    }
    if "R1_E5 (10ep)" in traces_20152_all:
        overlay_dict["R1_E5 (10ep)"] = traces_20152_all["R1_E5 (10ep)"]
    overlay_dict[f"Best10 ({best_10})"] = traces_20152_all[best_10]
    overlay_dict[f"Best30 ({best_30})"] = traces_20152_all[best_30]
    overlay_dict[f"Best60 ({best_60})"] = traces_20152_all[best_60]

    make_route_a_plots(rows, round1_oobs, ref_val4_agg, overlay_dict)
    print(f"\n[Done] Route A reports & plots saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
