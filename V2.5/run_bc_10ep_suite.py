"""End-to-end runner for V2.2-2D 10-week Behavior Cloning suite (E0-E7).

IMPORTANT WINDOWS MULTIPROCESSING GUARDRAIL:
    Do NOT import `torch` or `bc_torch_trainer` at top-level of this file!
    Child processes spawned by `ProcessPoolExecutor` re-import `__main__` on Windows.
    Keeping `bc_torch_trainer` lazily imported inside `if __name__ == "__main__":` guarantees
    `"torch" not in sys.modules` in every CPU closed-loop worker.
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
    TRAIN_CL_REP_SEEDS,
    VAL_2_SEEDS,
    VAL_4_OFFICIAL_SEEDS,
    collect_clean_good_episode_worker,
    compute_delayed_advantage_cv,
    eval_bc_numpy_episode_worker,
    get_v22_nominal_ff_coeffs,
    run_causal_alignment_tests,
)
from closed_loop_eval import eval_baseline_worker, summarize_episode_records
from config import make_v22_2d_config

OFFICIAL_60EP_NPZ = ROOT_V22 / "datasets" / "v2_2_2d_60ep" / "zhuye_v22_2d_60ep.npz"
OUT_DIR = ROOT_V22 / "results" / "bc_10ep_suite"
POLICY_DIR = OUT_DIR / "policies"
TRACK_B_CACHE = OUT_DIR / "trackB_clean_good_10ep.npz"


def load_track_a_10ep() -> dict[str, np.ndarray]:
    with np.load(OFFICIAL_60EP_NPZ, allow_pickle=False) as d:
        seeds_all = d["collect_seed"]
        mask = np.isin(seeds_all, PREVIEW_10_SEEDS)
        data = {k: d[k][mask].copy() for k in d.files}
    assert data["observations"].shape == (10 * 1440, 160), f"Unexpected shape: {data['observations'].shape}"
    return data


def load_or_collect_track_b_10ep(max_workers: int = 8) -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if TRACK_B_CACHE.exists():
        with np.load(TRACK_B_CACHE, allow_pickle=False) as d:
            data = {k: d[k].copy() for k in d.files}
        if data["observations"].shape == (10 * 1440, 160):
            print(f"[Track B] Loaded cached clean GoodSpatialFF 10ep dataset from {TRACK_B_CACHE.name}")
            return data

    print(f"[Track B] Collecting clean single-role GoodSpatialFF_5m on 10 preview seeds (workers={max_workers})...")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        ep_results = list(ex.map(collect_clean_good_episode_worker, list(PREVIEW_10_SEEDS)))

    keys = ("observations", "next_observations", "actions", "rewards", "step_in_episode", "collect_seed", "regime_id", "policy_id")
    merged = {k: np.concatenate([ep[k] for ep in ep_results], axis=0) for k in keys}
    oobs = [ep["oob_pct"] for ep in ep_results]
    print(
        f"[Track B] Collected 10 episodes ({merged['observations'].shape[0]} steps) in {time.time() - t0:.1f}s | "
        f"Mean teacher OOB={np.mean(oobs):.2f}% (min={np.min(oobs):.2f}%, max={np.max(oobs):.2f}%)"
    )
    tmp = TRACK_B_CACHE.with_name(TRACK_B_CACHE.stem + "_tmp.npz")
    np.savez_compressed(tmp, **merged)
    tmp.replace(TRACK_B_CACHE)
    return merged


def split_train8_val2(data: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    tr_m = np.isin(data["collect_seed"], TRAIN_8_SEEDS)
    va_m = np.isin(data["collect_seed"], VAL_2_SEEDS)
    assert int(tr_m.sum()) == 8 * 1440 and int(va_m.sum()) == 2 * 1440
    tr = {k: v[tr_m] for k, v in data.items()}
    va = {k: v[va_m] for k, v in data.items()}
    return tr, va


def audit_posthoc_advantage_selection(
    tr_data: dict[str, np.ndarray],
    adv_info: dict[str, Any],
    beta: float = 1.5,
) -> dict[str, Any]:
    """Post-hoc diagnostic ONLY: inspects role/regime/OOB retention of zero-leakage delayed advantage."""
    adv = np.asarray(adv_info["advantage"], dtype=np.float64)
    pid = tr_data["policy_id"]
    reg = tr_data["regime_id"]
    ph_now = tr_data["observations"].reshape(-1, 20, 8)[:, -1, 0]
    oob_now = (ph_now < 3.0) | (ph_now > 3.5)

    thr = float(np.quantile(adv, 0.65))
    sel = adv >= thr

    a_z = (adv - adv.mean()) / (adv.std() + 1e-8)
    w_awbc = np.clip(np.exp(beta * np.clip(a_z, -4.0, 4.0)), 0.15, 8.0)

    def _stats(mask: np.ndarray | None = None, weights: np.ndarray | None = None) -> dict[str, Any]:
        if weights is None:
            w = np.ones(len(adv), dtype=np.float64) if mask is None else mask.astype(np.float64)
        else:
            w = weights.astype(np.float64)
        w_sum = float(w.sum()) + 1e-12
        return {
            "effective_n": float((w.sum() ** 2) / (np.sum(w ** 2) + 1e-12)),
            "oob_now_share_pct": float(100.0 * np.sum(w[oob_now]) / w_sum),
            "oob_now_retention_pct": float(100.0 * np.sum(w[oob_now]) / (float(oob_now.sum()) + 1e-12)) if weights is None else None,
            "role_shares_pct": {
                "Role0_SkilledManual": float(100.0 * np.sum(w[pid == 0]) / w_sum),
                "Role1_MediumStaticFF": float(100.0 * np.sum(w[pid == 1]) / w_sum),
                "Role2_GoodSpatialFF": float(100.0 * np.sum(w[pid == 2]) / w_sum),
            },
            "regime_shares_pct": {
                f"R{k}" if k <= 3 else ("R4a" if k == 4 else "R4b"): float(100.0 * np.sum(w[reg == k]) / w_sum)
                for k in (1, 2, 3, 4, 5)
            },
        }

    return {
        "v_cv_r2": float(adv_info["v_cv_r2"]),
        "baseline_train8": _stats(None),
        "E6_top35_adv_posthoc": _stats(sel),
        "E7_awbc_weighted_posthoc": _stats(weights=w_awbc),
    }


def aggregate_cl_records(records: list[dict[str, Any]]) -> dict[str, float]:
    agg = summarize_episode_records(records)
    for k in ("Rev2_Fa1_pct", "Rev2_Fa2_pct", "Spk8_Fa1_cnt", "Spk8_Fa2_cnt", "AntiPhase_pct"):
        vals = [r[k] for r in records if k in r]
        agg[k] = float(np.mean(vals)) if vals else float("nan")
    return agg


def make_plots(
    summary_rows: list[dict[str, Any]],
    traces_train10301: dict[str, list[dict[str, Any]]],
    traces_val_rep: dict[str, list[dict[str, Any]]],
    val_rep_seed: int,
    ref_val4: dict[str, dict[str, float]],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # ------------------------------------------------------------------
    # Figure 1: 4-Panel E0-E7 Quantitative Comparison Dashboard
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=150)
    short_names = [r["id"] for r in summary_rows]
    x = np.arange(len(short_names))

    # Panel A: Val-4 All OOB% with Classical Reference Lines
    ax = axes[0, 0]
    val_oobs = [r["Val4_OOB_pct"] for r in summary_rows]
    colors = ["#2ca02c" if r["id"] == "E0" else ("#d62728" if r["id"] == "E1" else "#1f77b4") for r in summary_rows]
    bars = ax.bar(x, val_oobs, color=colors, alpha=0.88, edgecolor="black", linewidth=0.7)
    for b, v in zip(bars, val_oobs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for ref_label, ref_col, ref_ls in [
        ("GoodSpatialFF_5m", "#2ca02c", "--"),
        ("Behavior_Pool", "#ff7f0e", "-."),
        ("StaticFFPID_5m", "#9467bd", ":"),
    ]:
        if ref_label in ref_val4:
            rv = ref_val4[ref_label]["All_OOB_pct"]
            ax.axhline(rv, color=ref_col, linestyle=ref_ls, linewidth=1.6, label=f"{ref_label} ({rv:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['id']}\n{r['tag']}" for r in summary_rows], fontsize=8)
    ax.set_ylabel("Val-4 120h OOB% (lower is better)")
    ax.set_title("(A) Held-out Val-4 Closed-Loop OOB% vs Classical Baselines")
    ax.set_ylim(0, min(105, max(val_oobs) * 1.18 + 5))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel B: Val-4 Per-Regime OOB% Heatmap / Grouped Bars (E0, E2, E3, E4, E6, E7 + GoodSpatialFF)
    ax = axes[0, 1]
    regimes = ["R1", "R2", "R3", "R4a", "R4b"]
    pick_ids = ["E0", "E2", "E3", "E4", "E6", "E7"]
    picked = [r for r in summary_rows if r["id"] in pick_ids]
    mat = np.array([[r[f"Val4_{rk}_OOB"] for rk in regimes] for r in picked], dtype=float)
    row_labels = [f"{r['id']} ({r['tag']})" for r in picked]
    if "GoodSpatialFF_5m" in ref_val4:
        ref_row = np.array([[ref_val4["GoodSpatialFF_5m"][f"{rk}_OOB_pct"] for rk in regimes]])
        mat = np.vstack([mat, ref_row])
        row_labels.append("Ref: GoodSpatialFF")
    im = ax.imshow(mat, cmap="RdYlGn_r", aspect="auto", vmin=5, vmax=55)
    ax.set_xticks(np.arange(len(regimes)))
    ax.set_xticklabels(regimes, fontsize=9.5)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=8.5,
                    color="white" if val > 40 or val < 12 else "black", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="OOB%")
    ax.set_title("(B) Held-out Val-4 Per-Regime OOB% Breakdown")

    # Panel C: Offline Anti-Zero Diagnostics (Active DirAcc & MagRatio)
    ax = axes[1, 0]
    w_bar = 0.36
    dir_tot = [r["Off_DirAcc_Tot"] for r in summary_rows]
    mag_tot_pct = [r["Off_MagRatio_Tot"] * 100.0 for r in summary_rows]
    ax.bar(x - w_bar / 2, dir_tot, width=w_bar, label="Active DirAcc Tot (%)", color="#1f77b4", alpha=0.88)
    ax.bar(x + w_bar / 2, mag_tot_pct, width=w_bar, label="Active MagRatio Tot (%)", color="#ff7f0e", alpha=0.88)
    ax.axhline(75.0, color="#1f77b4", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.axhline(45.0, color="#ff7f0e", linestyle=":", linewidth=1.1, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 118)
    ax.set_title("(C) Offline Val-2 Anti-Zero Diagnostics (|ΔFa_true| > 1.5 m³/h)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel D: Closed-Loop Actuator Health (Mean_step_dFa & Rev2_Fa1)
    ax = axes[1, 1]
    dfa_cl = [r["Val4_Mean_dFa"] for r in summary_rows]
    rev1_cl = [r["Val4_Rev2_Fa1"] for r in summary_rows]
    ax.bar(x - w_bar / 2, dfa_cl, width=w_bar, label="Mean |ΔFa_cmd| (m³/h)", color="#2ca02c", alpha=0.85)
    ax.axhspan(0.6, 2.2, color="#2ca02c", alpha=0.08, label="Healthy ΔFa band [0.6, 2.2]")
    ax2 = ax.twinx()
    ax2.plot(x + w_bar / 2, rev1_cl, "o-", color="#d62728", linewidth=1.8, markersize=5, label="Fa1 Rev>2 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.set_ylabel("Mean step |ΔFa_cmd| (m³/h)", color="#2ca02c")
    ax2.set_ylabel("Fa1 Reversal >2 m³/h (%)", color="#d62728")
    ax.set_title("(D) Val-4 Closed-Loop Valve Texture (Anti-Freeze & Anti-Chatter)")
    ax.grid(axis="y", alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")

    fig.suptitle("V2.2-2D 10-Week Behavior Cloning Suite (E0-E7): Offline + 120h Closed-Loop Verification", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT_DIR / "fig1_bc_e0_e7_dashboard.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Helper for 120h Closed-Loop Overlay Figures (Fig 2 & Fig 3)
    # ------------------------------------------------------------------
    def _plot_120h_overlay(traces: dict[str, list[dict[str, Any]]], title: str, out_path: Path) -> None:
        if not traces:
            return
        ref_key = next(iter(traces.keys()))
        d0 = traces[ref_key]
        t_h = np.arange(len(d0), dtype=np.float64) / 60.0
        m1 = np.array([r["m1_true_th"] for r in d0])
        m2 = np.array([r["m2_true_th"] for r in d0])
        m3 = np.array([r["m3_true_th"] for r in d0])
        fmix = np.array([r["fmix_true_m3h"] for r in d0])
        reg_id = np.array([r.get("regime_id", 1) for r in d0])

        fig_o, axs = plt.subplots(4, 1, figsize=(16, 11.5), sharex=True, dpi=150,
                                  gridspec_kw={"height_ratios": [1.35, 1.0, 1.0, 0.95]})

        # Shade non-R1 regimes lightly on top panel
        reg_colors = {2: ("#cce5ff", "R2"), 3: ("#ffe5cc", "R3"), 4: ("#f3d6ff", "R4a"), 5: ("#ffd6d6", "R4b")}
        for rid, (rc, _rl) in reg_colors.items():
            in_r = (reg_id == rid).astype(int)
            diff_r = np.diff(np.concatenate([[0], in_r, [0]]))
            starts = np.where(diff_r == 1)[0]
            ends = np.where(diff_r == -1)[0]
            for st, en in zip(starts, ends):
                for a_i in axs:
                    a_i.axvspan(t_h[st], t_h[min(en, len(t_h) - 1)], color=rc, alpha=0.22, linewidth=0)

        palette = {
            "GoodSpatialFF_5m": ("#2ca02c", "-", 1.7, 0.90),
            "Behavior_Pool": ("#7f7f7f", "--", 1.3, 0.72),
            "E0": ("#17becf", "-", 1.4, 0.85),
            "E1": ("#d62728", ":", 1.3, 0.78),
            "E3": ("#1f77b4", "-", 1.5, 0.90),
            "BestMix": ("#ff7f0e", "-", 1.7, 0.95),
        }

        axs[0].axhspan(3.0, 3.5, color="#d9f2d9", alpha=0.35, label="Target Band [3.0, 3.5]")
        axs[0].axhline(3.25, color="#2ca02c", linestyle=":", linewidth=1.0, alpha=0.6)

        for label, diag in traces.items():
            base_tag = label.split(" ")[0]
            col, ls, lw, alp = palette.get(base_tag, ("#9467bd", "-", 1.4, 0.85))
            ph_t = np.array([r["pH3_true"] for r in diag])
            fa1_c = np.array([r["fa1_cmd_m3h"] for r in diag])
            fa2_c = np.array([r["fa2_cmd_m3h"] for r in diag])
            oob = float(np.mean((ph_t < 3.0) | (ph_t > 3.5)) * 100.0)
            axs[0].plot(t_h, ph_t, color=col, linestyle=ls, linewidth=lw, alpha=alp, label=f"{label} (OOB {oob:.1f}%)")
            axs[1].plot(t_h, fa1_c, color=col, linestyle=ls, linewidth=lw, alpha=alp, label=label)
            axs[2].plot(t_h, fa2_c, color=col, linestyle=ls, linewidth=lw, alpha=alp)

        axs[0].set_ylabel("Tank 3# pH3_true")
        axs[0].set_ylim(2.2, 4.4)
        axs[0].grid(alpha=0.25)
        axs[0].legend(loc="upper right", ncol=3, fontsize=8.5)

        axs[1].set_ylabel("Fa1_cmd (m³/h)")
        axs[1].grid(alpha=0.25)

        axs[2].set_ylabel("Fa2_cmd (m³/h)")
        axs[2].grid(alpha=0.25)

        axs[3].plot(t_h, m1, label="M1 (t/h)", color="#1f77b4", linewidth=1.2)
        axs[3].plot(t_h, m2, label="M2 (t/h)", color="#ff7f0e", linewidth=1.2)
        axs[3].plot(t_h, m3, label="M3 (t/h)", color="#9467bd", linewidth=1.4)
        ax3r = axs[3].twinx()
        ax3r.plot(t_h, fmix, label="Fmix (m³/h)", color="#d62728", linestyle="--", linewidth=1.0, alpha=0.65)
        axs[3].set_ylabel("Calcine M1/M2/M3 (t/h)")
        ax3r.set_ylabel("Fmix (m³/h)", color="#d62728")
        axs[3].set_xlabel("Time (hours) | Shaded: Blue=R2, Orange=R3, Purple=R4a, Red=R4b")
        axs[3].grid(alpha=0.25)
        h1, l1 = axs[3].get_legend_handles_labels()
        h2, l2 = ax3r.get_legend_handles_labels()
        axs[3].legend(h1 + h2, l1 + l2, loc="upper right", ncol=4, fontsize=8.5)

        fig_o.suptitle(title, fontsize=13, fontweight="bold")
        fig_o.tight_layout(rect=(0, 0, 1, 0.965))
        fig_o.savefig(out_path, dpi=150)
        plt.close(fig_o)

    _plot_120h_overlay(
        traces_train10301,
        "120h Closed-Loop Trajectory Overlay — Train All-Regime Representative Week (Seed 10301)",
        OUT_DIR / "fig2_cl_overlay_train10301.png",
    )
    _plot_120h_overlay(
        traces_val_rep,
        f"120h Closed-Loop Trajectory Overlay — Held-Out Val-4 Representative Week (Seed {val_rep_seed})",
        OUT_DIR / f"fig3_cl_overlay_val4_seed{val_rep_seed}.png",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prep-only", action="store_true", help="Only prepare datasets and run causal alignment unit tests.")
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    gamma_m, k_sup, k_mix = get_v22_nominal_ff_coeffs()

    print("=" * 78)
    print("V2.2-2D 10-Week Behavior Cloning Suite (E0-E7)")
    print(f"Nominal FF coeffs: gamma_m={gamma_m:.4f}, k_sup={k_sup:.4f}, k_mix={k_mix:.4f}")
    print("=" * 78)

    # ------------------------------------------------------------------
    # Step 1: Load Track A (10ep mixed) & Collect/Load Track B (10ep clean Good)
    # ------------------------------------------------------------------
    track_a = load_track_a_10ep()
    track_b = load_or_collect_track_b_10ep(max_workers=args.workers)

    # ------------------------------------------------------------------
    # Step 2: Mandatory 4 Causal Alignment Unit Tests on BOTH Track A & Track B
    # ------------------------------------------------------------------
    audit_a = run_causal_alignment_tests(
        track_a["observations"],
        track_a["next_observations"],
        track_a["actions"],
        track_a["step_in_episode"],
        gamma_m=gamma_m,
        k_sup=k_sup,
        k_mix=k_mix,
    )
    audit_b = run_causal_alignment_tests(
        track_b["observations"],
        track_b["next_observations"],
        track_b["actions"],
        track_b["step_in_episode"],
        gamma_m=gamma_m,
        k_sup=k_sup,
        k_mix=k_mix,
    )
    align_report = {"track_a_mixed_10ep": audit_a, "track_b_clean_good_10ep": audit_b}
    (OUT_DIR / "causal_alignment_audit.json").write_text(json.dumps(align_report, indent=2), encoding="utf-8")
    print(
        f"[Alignment Audit PASS] Track A (jumps={audit_a['n_jump_steps_audited']}): "
        f"cont={audit_a['continuity_max_abs_err']:.1e}, "
        f"base->prev_cmd={audit_a['jump_base_to_prev_cmd_m3h']:.2f}, "
        f"base->cur_cmd={audit_a['jump_base_to_cur_cmd_m3h']:.2f}, "
        f"next->cur_cmd={audit_a['jump_next_to_cur_cmd_m3h']:.2f}, "
        f"roundtrip={audit_a['roundtrip_max_abs_err']:.1e}"
    )
    print(
        f"[Alignment Audit PASS] Track B (jumps={audit_b['n_jump_steps_audited']}): "
        f"cont={audit_b['continuity_max_abs_err']:.1e}, "
        f"roundtrip={audit_b['roundtrip_max_abs_err']:.1e}"
    )

    # ------------------------------------------------------------------
    # Step 3: Split Train-8 / Val-2 & Compute Zero-Leakage Delayed Advantage Â_[12:36]
    # ------------------------------------------------------------------
    tr_a, va_a = split_train8_val2(track_a)
    tr_b, va_b = split_train8_val2(track_b)

    adv_info_a = compute_delayed_advantage_cv(
        tr_a["observations"],
        tr_a["rewards"],
        tr_a["collect_seed"],
        gamma_m=gamma_m,
        k_sup=k_sup,
        k_mix=k_mix,
        h_start=12,
        h_end=36,
        gamma=0.97,
        ridge_lambda=100.0,
    )
    adv_posthoc = audit_posthoc_advantage_selection(tr_a, adv_info_a, beta=1.5)
    (OUT_DIR / "delayed_advantage_audit.json").write_text(json.dumps(adv_posthoc, indent=2), encoding="utf-8")
    print(
        f"[Zero-Leakage Delayed Advantage Â_[12:36]] CV Ridge R2={adv_posthoc['v_cv_r2']:.3f} | "
        f"E6 Top-35% OOB retention={adv_posthoc['E6_top35_adv_posthoc']['oob_now_retention_pct']:.1f}%, "
        f"post-hoc Role2={adv_posthoc['E6_top35_adv_posthoc']['role_shares_pct']['Role2_GoodSpatialFF']:.1f}% | "
        f"E7 AWBC eff_n={adv_posthoc['E7_awbc_weighted_posthoc']['effective_n']:.0f}, "
        f"post-hoc Role2={adv_posthoc['E7_awbc_weighted_posthoc']['role_shares_pct']['Role2_GoodSpatialFF']:.1f}%"
    )

    if args.prep_only:
        print("[Prep-Only] Completed data prep and all alignment/advantage audits successfully.")
        return

    # ------------------------------------------------------------------
    # Step 4: Lazy import PyTorch trainer & Run E0-E7 on GPU
    # ------------------------------------------------------------------
    from bc_torch_trainer import BCTrainConfig, train_bc_model

    experiments: list[tuple[str, str, str, BCTrainConfig]] = [
        (
            "E0",
            "CleanGood",
            "track_b",
            BCTrainConfig(
                name="E0_clean_good_delay_tcn_delta_huber",
                arch="delay_tcn",
                action_type="delta",
                loss_type="huber",
                active_weight=1.0,
                filter_mode="none",
                fa_input_noise_fa1=0.6,
                fa_input_noise_fa2=0.4,
                epochs=100,
                seed=args.seed,
            ),
        ),
        (
            "E1",
            "RawAbs",
            "track_a",
            BCTrainConfig(
                name="E1_mix_raw_mlp_abs_mse",
                arch="raw_mlp",
                action_type="abs",
                loss_type="mse",
                active_weight=1.0,
                filter_mode="none",
                fa_input_noise_fa1=0.0,
                fa_input_noise_fa2=0.0,
                epochs=100,
                seed=args.seed,
            ),
        ),
        (
            "E2",
            "RawDelta",
            "track_a",
            BCTrainConfig(
                name="E2_mix_raw_mlp_delta_huber",
                arch="raw_mlp",
                action_type="delta",
                loss_type="huber",
                active_weight=1.0,
                filter_mode="none",
                fa_input_noise_fa1=0.6,
                fa_input_noise_fa2=0.4,
                epochs=100,
                seed=args.seed,
            ),
        ),
        (
            "E3",
            "TCN+Phys",
            "track_a",
            BCTrainConfig(
                name="E3_mix_delay_tcn_delta_huber_w1",
                arch="delay_tcn",
                action_type="delta",
                loss_type="huber",
                active_weight=1.0,
                filter_mode="none",
                fa_input_noise_fa1=0.6,
                fa_input_noise_fa2=0.4,
                epochs=100,
                seed=args.seed,
            ),
        ),
        (
            "E4",
            "TCN w=2",
            "track_a",
            BCTrainConfig(
                name="E4_mix_delay_tcn_delta_huber_w2",
                arch="delay_tcn",
                action_type="delta",
                loss_type="huber",
                active_weight=2.0,
                filter_mode="none",
                fa_input_noise_fa1=0.6,
                fa_input_noise_fa2=0.4,
                epochs=100,
                seed=args.seed,
            ),
        ),
        (
            "E5",
            "TCN MSE",
            "track_a",
            BCTrainConfig(
                name="E5_mix_delay_tcn_delta_mse_w1",
                arch="delay_tcn",
                action_type="delta",
                loss_type="mse",
                active_weight=1.0,
                filter_mode="none",
                fa_input_noise_fa1=0.6,
                fa_input_noise_fa2=0.4,
                epochs=100,
                seed=args.seed,
            ),
        ),
        (
            "E6",
            "Top35Adv",
            "track_a",
            BCTrainConfig(
                name="E6_mix_delay_tcn_delta_top35_adv",
                arch="delay_tcn",
                action_type="delta",
                loss_type="huber",
                active_weight=1.0,
                filter_mode="top_adv_35",
                fa_input_noise_fa1=0.6,
                fa_input_noise_fa2=0.4,
                batch_size=128,
                epochs=120,
                seed=args.seed,
            ),
        ),
        (
            "E7",
            "AWBC-Adv",
            "track_a",
            BCTrainConfig(
                name="E7_mix_delay_tcn_delta_awbc_adv",
                arch="delay_tcn",
                action_type="delta",
                loss_type="huber",
                active_weight=1.0,
                filter_mode="awbc_adv",
                awbc_beta=1.5,
                fa_input_noise_fa1=0.6,
                fa_input_noise_fa2=0.4,
                epochs=100,
                seed=args.seed,
            ),
        ),
    ]

    train_reports: dict[str, dict[str, Any]] = {}
    print("\n--- Training E0-E7 on PyTorch GPU ---")
    for eid, tag, track_key, bcfg in experiments:
        tr_d, va_d = (tr_b, va_b) if track_key == "track_b" else (tr_a, va_a)
        adv_arg = adv_info_a["advantage"] if bcfg.filter_mode != "none" else None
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
            sample_advantage_train=adv_arg,
            save_npz_path=npz_out,
        )
        # Drop large masks before JSON serialization
        res_clean = {k: v for k, v in res.items() if k not in ("keep_mask", "sample_weights")}
        res_clean["id"] = eid
        res_clean["tag"] = tag
        res_clean["track"] = track_key
        train_reports[eid] = res_clean
        om = res_clean["offline_val2"]
        print(
            f"[{eid} {tag:8s}] {res_clean['device']} {res_clean['train_time_sec']:5.1f}s "
            f"ep={res_clean['best_epoch']:3d} parity={res_clean['export_parity_max_err']:.1e} | "
            f"dFa_R2(F1/F2/Tot)={om['dFa_R2_Fa1']:+.3f}/{om['dFa_R2_Fa2']:+.3f}/{om['dFa_R2_Tot']:+.3f} | "
            f"GainVsZero={om['MAE_Gain_vs_Zero_pct']:+5.1f}% | "
            f"DirAcc={om['Active_DirAcc_Tot_pct']:5.1f}% MagR={om['Active_MagRatio_Tot']:.2f} "
            f"FM1={om['Hold_FalseMove_Fa1_pct']:4.1f}%"
        )

    # ------------------------------------------------------------------
    # Step 5: Parallel 120h Closed-Loop Evaluations (ZERO torch in workers!)
    # ------------------------------------------------------------------
    print(f"\n--- Running 120h Closed-Loop Evaluations (workers={args.workers}) ---")
    t_eval = time.time()
    bc_jobs: list[tuple[str, int, bool]] = []
    bc_meta: list[tuple[str, str, int]] = []  # (eid, split_name, seed)

    for eid, _tag, _track_key, _bcfg in experiments:
        npz_p = train_reports[eid]["npz_path"]
        for s in TRAIN_CL_REP_SEEDS:
            bc_jobs.append((npz_p, int(s), int(s) == 10301))
            bc_meta.append((eid, "train_rep3", int(s)))
        for s in VAL_4_OFFICIAL_SEEDS:
            bc_jobs.append((npz_p, int(s), True))  # keep Val-4 traces briefly to plot best rep seed
            bc_meta.append((eid, "val4", int(s)))

    base_cfg = make_v22_2d_config()
    ref_kinds = ("GoodSpatialFF_5m", "Behavior_Pool", "SkilledManualEventFF_5m", "StaticFFPID_5m")
    ref_jobs: list[tuple[Any, str, str, int, bool]] = []
    ref_meta: list[tuple[str, str, int]] = []
    for rk in ref_kinds:
        ref_jobs.append((base_cfg, rk, "S3_multi_ou_drift", 10301, True))
        ref_meta.append((rk, "train_10301", 10301))
        for s in VAL_4_OFFICIAL_SEEDS:
            ref_jobs.append((base_cfg, rk, "S3_multi_ou_drift", int(s), rk in ("GoodSpatialFF_5m", "Behavior_Pool")))
            ref_meta.append((rk, "val4", int(s)))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        bc_raw = list(ex.map(eval_bc_numpy_episode_worker, bc_jobs))
        ref_raw = list(ex.map(eval_baseline_worker, ref_jobs))
    print(f"[Closed-Loop Eval] Completed {len(bc_raw) + len(ref_raw)} x 120h episodes in {time.time() - t_eval:.1f}s")

    # Organize BC closed-loop results
    bc_tr_recs: dict[str, list[dict[str, Any]]] = {eid: [] for eid, _, _, _ in experiments}
    bc_va_recs: dict[str, list[dict[str, Any]]] = {eid: [] for eid, _, _, _ in experiments}
    bc_tr10301_traces: dict[str, list[dict[str, Any]]] = {}
    bc_val_traces: dict[tuple[str, int], list[dict[str, Any]]] = {}

    for (eid, split_name, s), rec in zip(bc_meta, bc_raw):
        trace = rec.pop("diagnostics", None)
        if split_name == "train_rep3":
            bc_tr_recs[eid].append(rec)
            if s == 10301 and trace is not None:
                bc_tr10301_traces[eid] = trace
        else:
            bc_va_recs[eid].append(rec)
            if trace is not None:
                bc_val_traces[(eid, s)] = trace

    # Organize Reference baseline results
    ref_val_recs: dict[str, list[dict[str, Any]]] = {rk: [] for rk in ref_kinds}
    ref_tr10301_traces: dict[str, list[dict[str, Any]]] = {}
    ref_val_traces: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for (rk, split_name, s), rec in zip(ref_meta, ref_raw):
        trace = rec.pop("diagnostics", None)
        if split_name == "train_10301":
            if trace is not None:
                ref_tr10301_traces[rk] = trace
        else:
            ref_val_recs[rk].append(rec)
            if trace is not None:
                ref_val_traces[(rk, s)] = trace

    ref_val4_agg = {rk: summarize_episode_records(recs) for rk, recs in ref_val_recs.items()}

    # Build unified summary table
    summary_rows: list[dict[str, Any]] = []
    full_json: dict[str, Any] = {
        "alignment_audit": align_report,
        "delayed_advantage_posthoc_audit": adv_posthoc,
        "ref_val4_baselines": ref_val4_agg,
        "experiments": {},
    }

    print("\n" + "=" * 116)
    print(
        f"{'ID':3s} {'Tag':8s} | {'OffR2':>6s} {'Dir%':>5s} {'MagR':>4s} | "
        f"{'Tr3_OOB':>7s} | {'Val4_OOB':>8s} {'R1':>5s} {'R2':>5s} {'R3':>5s} {'R4a':>5s} {'R4b':>5s} | "
        f"{'Ret':>6s} {'dFa':>5s} {'Rev1%':>5s} {'Slg%':>4s} {'Fa2Z%':>5s}"
    )
    print("-" * 116)

    for eid, tag, track_key, _bcfg in experiments:
        tr_agg = aggregate_cl_records(bc_tr_recs[eid])
        va_agg = aggregate_cl_records(bc_va_recs[eid])
        om = train_reports[eid]["offline_val2"]

        row = {
            "id": eid,
            "tag": tag,
            "name": train_reports[eid]["config"]["name"],
            "track": track_key,
            "arch": train_reports[eid]["config"]["arch"],
            "action_type": train_reports[eid]["config"]["action_type"],
            "loss_type": train_reports[eid]["config"]["loss_type"],
            "active_weight": train_reports[eid]["config"]["active_weight"],
            "filter_mode": train_reports[eid]["config"]["filter_mode"],
            "Off_dFa_R2_Tot": om["dFa_R2_Tot"],
            "Off_MAE_Gain_Zero_pct": om["MAE_Gain_vs_Zero_pct"],
            "Off_DirAcc_Tot": om["Active_DirAcc_Tot_pct"],
            "Off_MagRatio_Tot": om["Active_MagRatio_Tot"],
            "Off_FM1_pct": om["Hold_FalseMove_Fa1_pct"],
            "TrainRep3_OOB_pct": tr_agg["All_OOB_pct"],
            "Train10301_OOB_pct": next(r["OOB_pct"] for r in bc_tr_recs[eid] if r["seed"] == 10301),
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
            "Val4_Rev2_Fa2": va_agg["Rev2_Fa2_pct"],
            "Val4_Spk8_Fa1": va_agg["Spk8_Fa1_cnt"],
            "Val4_Spk8_Fa2": va_agg["Spk8_Fa2_cnt"],
            "Val4_AntiPhase_pct": va_agg["AntiPhase_pct"],
            "Val4_Sludge1_pct": va_agg["Sludge1_pct"],
            "Val4_Fa1_Share_pct": va_agg["Fa1_Share_mean"] * 100.0,
            "Val4_Fa2_Zero_pct": va_agg["Fa2_Zero_pct"],
        }
        summary_rows.append(row)
        full_json["experiments"][eid] = {
            "train_report": train_reports[eid],
            "train_rep3_summary": tr_agg,
            "train_rep3_episodes": bc_tr_recs[eid],
            "val4_summary": va_agg,
            "val4_episodes": bc_va_recs[eid],
        }
        print(
            f"{eid:3s} {tag:8s} | {om['dFa_R2_Tot']:+6.3f} {om['Active_DirAcc_Tot_pct']:5.1f} {om['Active_MagRatio_Tot']:4.2f} | "
            f"{tr_agg['All_OOB_pct']:6.2f}% | {va_agg['All_OOB_pct']:7.2f}% "
            f"{va_agg['R1_OOB_pct']:5.1f} {va_agg['R2_OOB_pct']:5.1f} {va_agg['R3_OOB_pct']:5.1f} "
            f"{va_agg['R4a_OOB_pct']:5.1f} {va_agg['R4b_OOB_pct']:5.1f} | "
            f"{va_agg['Avg_Step_Return']:+6.3f} {va_agg['Mean_step_dFa_cmd']:5.2f} "
            f"{va_agg['Rev2_Fa1_pct']:5.1f} {va_agg['Sludge1_pct']:4.1f} {va_agg['Fa2_Zero_pct']:5.1f}"
        )

    print("-" * 116)
    for rk in ref_kinds:
        ra = ref_val4_agg[rk]
        print(
            f"REF {rk[:8]:8s} | {'--':>6s} {'--':>5s} {'--':>4s} | {'--':>7s} | "
            f"{ra['All_OOB_pct']:7.2f}% {ra['R1_OOB_pct']:5.1f} {ra['R2_OOB_pct']:5.1f} {ra['R3_OOB_pct']:5.1f} "
            f"{ra['R4a_OOB_pct']:5.1f} {ra['R4b_OOB_pct']:5.1f} | "
            f"{ra['Avg_Step_Return']:+6.3f} {ra['Mean_step_dFa_cmd']:5.2f} {'--':>5s} "
            f"{ra['Sludge1_pct']:4.1f} {ra['Fa2_Zero_pct']:5.1f}"
        )
    print("=" * 116)

    # Save CSV + JSON
    csv_path = OUT_DIR / "bc_10ep_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    (OUT_DIR / "bc_10ep_full_report.json").write_text(
        json.dumps(full_json, indent=2, default=str), encoding="utf-8"
    )

    # Pick best mixed-track model (E2..E7) by Val-4 OOB for overlay plots
    mix_rows = [r for r in summary_rows if r["track"] == "track_a" and r["id"] != "E1"]
    best_mix = min(mix_rows, key=lambda r: r["Val4_OOB_pct"])
    best_mix_id = best_mix["id"]

    # Pick most informative Val-4 week (most distinct non-R1 regimes)
    def _val_richness(seed: int) -> tuple[int, float]:
        rec_g = next(r for r in ref_val_recs["GoodSpatialFF_5m"] if r["seed"] == seed)
        n_reg = sum(1 for rk in ("R1", "R2", "R3", "R4a", "R4b") if float(rec_g.get(f"{rk}_min", 0.0)) > 0)
        return (n_reg, float(rec_g.get("R4a_min", 0.0)) + float(rec_g.get("R2_min", 0.0)))

    val_rep_seed = max(VAL_4_OFFICIAL_SEEDS, key=_val_richness)

    traces_10301_plot = {
        "GoodSpatialFF_5m": ref_tr10301_traces["GoodSpatialFF_5m"],
        "Behavior_Pool": ref_tr10301_traces["Behavior_Pool"],
        "E0 (CleanGood)": bc_tr10301_traces["E0"],
        "E1 (RawAbs)": bc_tr10301_traces["E1"],
        "E3 (TCN+Phys)": bc_tr10301_traces["E3"],
        f"BestMix ({best_mix_id})": bc_tr10301_traces[best_mix_id],
    }
    traces_val_plot = {
        "GoodSpatialFF_5m": ref_val_traces[("GoodSpatialFF_5m", val_rep_seed)],
        "Behavior_Pool": ref_val_traces[("Behavior_Pool", val_rep_seed)],
        "E0 (CleanGood)": bc_val_traces[("E0", val_rep_seed)],
        "E1 (RawAbs)": bc_val_traces[("E1", val_rep_seed)],
        "E3 (TCN+Phys)": bc_val_traces[("E3", val_rep_seed)],
        f"BestMix ({best_mix_id})": bc_val_traces[(best_mix_id, val_rep_seed)],
    }
    make_plots(summary_rows, traces_10301_plot, traces_val_plot, val_rep_seed, ref_val4_agg)
    print(f"\n[Done] All reports & plots written to {OUT_DIR}")


if __name__ == "__main__":
    main()
