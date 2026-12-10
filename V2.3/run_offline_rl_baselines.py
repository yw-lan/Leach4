"""Unified Stage-1 (1-seed) & Stage-2 (3-seed) runner for V2.2-2D pure classic Offline RL baselines.

Algorithms on strictly identical `42D LayerNorm-MLP(256,256) + Delta(±15 m3/h)` starting line:
    1. BC             (pure standard unweighted MSE, ZERO AWBC/filtering/weighting/custom skip)
    2. IQL            (tau=0.7, beta=3.0)
    3. TD3_BC         (alpha=2.5, noise=0.10/0.25)
    4. CQL            (Lagrange adaptive alpha' + 5k BC warmup)
    5. BCQ            (CVAE + phi=0.05 perturbation + 100-cand Q1 argmax)
Plus 1 vanilla end-to-end ablation:
    6. IQL_RAW160_ABS (raw 160D Z-score + absolute [-1, 1]^2 action)

WINDOWS MULTIPROCESSING GUARDRAIL:
    NEVER import `torch` or `offline_rl_trainers` at top-level so spawned CPU workers satisfy
    `"torch" not in sys.modules`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import Future, ProcessPoolExecutor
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
    VAL_4_OFFICIAL_SEEDS,
    get_v22_nominal_ff_coeffs,
)
from closed_loop_eval import eval_baseline_worker, summarize_episode_records
from config import make_v22_2d_config, make_v23_ood_config
from offline_rl_policy_np import (
    DELTA_RL_MAX_M3H,
    eval_delta_rl_episode_worker,
)
from seed_manifest import load_seed_manifest

OFFICIAL_60EP_NPZ = ROOT_V22 / "datasets" / "v2_2_2d_60ep" / "zhuye_v22_2d_60ep.npz"
BASE_OUT_DIR = ROOT_V22 / "results" / "offline_rl_baselines"

DEFAULT_ALGOS: tuple[str, ...] = ("BC", "IQL", "TD3_BC", "CQL", "BCQ", "IQL_RAW160_ABS")
DEFAULT_CHECKPOINTS: tuple[int, ...] = (5_000, 10_000, 20_000, 30_000, 40_000, 50_000, 65_000, 80_000)


def aggregate_cl_records(records: list[dict[str, Any]]) -> dict[str, float]:
    agg = summarize_episode_records(records)
    for k in ("Rev2_Fa1_pct", "Rev2_Fa2_pct", "Spk8_Fa1_cnt", "Spk8_Fa2_cnt", "AntiPhase_pct"):
        vals = [r[k] for r in records if k in r]
        agg[k] = float(np.mean(vals)) if vals else float("nan")
    return agg


def make_rl_plots(
    out_dir: Path,
    algos: list[str],
    checkpoints: list[int],
    curve_by_algo: dict[str, dict[int, dict[str, float]]],
    best_by_algo: dict[str, dict[str, Any]],
    last_by_algo: dict[str, dict[str, Any]],
    health_by_algo: dict[str, list[dict[str, float]]],
    ref_val4: dict[str, dict[str, float]],
    traces_20152: dict[str, list[dict[str, Any]]],
    run_title: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    colors = {
        "BC": "#7f7f7f",
        "IQL": "#1f77b4",
        "TD3_BC": "#ff7f0e",
        "CQL": "#2ca02c",
        "BCQ": "#9467bd",
        "IQL_RAW160_ABS": "#d62728",
    }
    markers = {
        "BC": "o",
        "IQL": "s",
        "TD3_BC": "^",
        "CQL": "D",
        "BCQ": "v",
        "IQL_RAW160_ABS": "x",
    }

    # ------------------------------------------------------------------
    # Fig 1: 4-Panel Learning Curve, Best-vs-Last, Per-Regime, Q-Health
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.8), dpi=150)

    # Panel A: Val-4 OOB% Learning Curves
    ax = axes[0, 0]
    xs_k = [c / 1000.0 for c in checkpoints]
    for al in algos:
        ys = [curve_by_algo[al][c]["All_OOB_pct"] for c in checkpoints]
        yerr = [curve_by_algo[al][c].get("All_OOB_std", 0.0) for c in checkpoints]
        ls = "--" if al == "IQL_RAW160_ABS" else "-"
        ax.plot(xs_k, ys, marker=markers.get(al, "o"), linestyle=ls, linewidth=2.0, markersize=6,
                color=colors.get(al, "#333333"), label=al)
        if any(e > 0 for e in yerr):
            ax.fill_between(xs_k, np.array(ys) - np.array(yerr), np.array(ys) + np.array(yerr),
                            color=colors.get(al, "#333333"), alpha=0.14)
    ax.axhline(ref_val4["Behavior_Pool"]["All_OOB_pct"], color="#555555", linestyle="-.", linewidth=1.3,
               label=f"Behavior_Pool ({ref_val4['Behavior_Pool']['All_OOB_pct']:.1f}%)")
    ax.axhline(ref_val4["GoodSpatialFF_5m"]["All_OOB_pct"], color="#2ca02c", linestyle=":", linewidth=1.6,
               label=f"GoodSpatialFF ({ref_val4['GoodSpatialFF_5m']['All_OOB_pct']:.1f}%)")
    ax.set_xlabel("Gradient Steps (x1000)")
    ax.set_ylabel("Held-out Val-ID 120h OOB% (lower is better)")
    ax.set_title("(A) Val-ID Closed-Loop Learning Curves")
    ax.set_ylim(0, min(100, max(max(curve_by_algo[al][c]["All_OOB_pct"] for c in checkpoints) for al in algos) * 1.12 + 4))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.2, ncol=2, loc="upper right")

    # Panel B: Best-on-Val4 vs Last-80k Grouped Bars
    ax = axes[0, 1]
    xp = np.arange(len(algos))
    wb = 0.36
    b_best = [best_by_algo[al]["All_OOB_pct"] for al in algos]
    b_last = [last_by_algo[al]["All_OOB_pct"] for al in algos]
    r1 = ax.bar(xp - wb / 2, b_best, width=wb, label="Best-on-Val4", color="#1f77b4", edgecolor="black", linewidth=0.7)
    r2 = ax.bar(xp + wb / 2, b_last, width=wb, label=f"Last ({checkpoints[-1]//1000}k)", color="#aec7e8", edgecolor="black", linewidth=0.7)
    for bars in (r1, r2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.axhline(ref_val4["Behavior_Pool"]["All_OOB_pct"], color="#ff7f0e", linestyle="-.", linewidth=1.3, label="Behavior_Pool")
    ax.axhline(ref_val4["GoodSpatialFF_5m"]["All_OOB_pct"], color="#2ca02c", linestyle="--", linewidth=1.3, label="GoodSpatialFF")
    ax.set_xticks(xp)
    ax.set_xticklabels([f"{al}\n(best@{best_by_algo[al]['best_step']//1000}k)" for al in algos], fontsize=8)
    ax.set_ylabel("Val-4 120h OOB%")
    ax.set_title("(B) Best-on-Val4 vs Final Checkpoint (Detecting Late-Stage Drift)")
    ax.set_ylim(0, min(105, max(max(b_best), max(b_last)) * 1.18 + 5))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel C: Per-Regime OOB% Heatmap (Best-on-Val4)
    ax = axes[1, 0]
    regimes = ["R1", "R2", "R3", "R4a", "R4b"]
    mat = np.array([[best_by_algo[al][f"{rk}_OOB_pct"] for rk in regimes] for al in algos], dtype=float)
    row_labels = [f"{al} ({best_by_algo[al]['All_OOB_pct']:.1f}%)" for al in algos]
    mat = np.vstack([
        mat,
        [[ref_val4["Behavior_Pool"][f"{rk}_OOB_pct"] for rk in regimes]],
        [[ref_val4["GoodSpatialFF_5m"][f"{rk}_OOB_pct"] for rk in regimes]],
    ])
    row_labels += [
        f"Ref: BehavPool ({ref_val4['Behavior_Pool']['All_OOB_pct']:.1f}%)",
        f"Ref: GoodSpat ({ref_val4['GoodSpatialFF_5m']['All_OOB_pct']:.1f}%)",
    ]
    im = ax.imshow(mat, cmap="RdYlGn_r", aspect="auto", vmin=8, vmax=55)
    ax.set_xticks(np.arange(len(regimes)))
    ax.set_xticklabels(regimes, fontsize=9.5)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.3)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.2,
                    color="white" if v > 40 or v < 14 else "black", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="OOB%")
    ax.set_title("(C) Best-on-Val4 Per-Regime OOB% Breakdown")

    # Panel D: Training Health Sentinels (Q_mean solid left axis, |pi - a_data| dashed right axis)
    ax = axes[1, 1]
    ax2 = ax.twinx()
    for al in algos:
        hlist = health_by_algo.get(al, [])
        if not hlist:
            continue
        sx = [h["step"] / 1000.0 for h in hlist]
        if "q_mean" in hlist[0]:
            qm = [h["q_mean"] for h in hlist]
            ax.plot(sx, qm, "-", linewidth=1.8, color=colors.get(al, "#333333"), label=f"{al} Q_mean")
        if "act_diff_l1" in hlist[0]:
            ad = [h["act_diff_l1"] for h in hlist]
            ax2.plot(sx, ad, ":", linewidth=1.4, color=colors.get(al, "#333333"), alpha=0.8)
    ax.axhline(33.3, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.5, label="Theoretical Q_max (+33.3)")
    ax.axhline(-33.3, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.5)
    ax.set_xlabel("Gradient Steps (x1000)")
    ax.set_ylabel("Critic Q1_mean (solid lines)")
    ax2.set_ylabel("mean |pi(s) - a_data| in [-1,1] (dotted lines)", color="#555555")
    ax.set_title("(D) Critic Q Stability (solid) & Policy Action Deviation (dotted)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.8, ncol=2, loc="upper left")

    fig.suptitle(f"V2.3 Classic Offline RL Baselines ({run_title})", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_dir / "fig1_rl_baselines_learning_and_health.png", dpi=150)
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

        fig2, axs = plt.subplots(4, 1, figsize=(16.5, 11.4), sharex=True, dpi=150,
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

        ov_style = {
            "GoodSpatialFF_5m": ("#2ca02c", "--", 1.7, 0.88),
            "BC": ("#7f7f7f", ":", 1.5, 0.85),
            "IQL": ("#1f77b4", "-", 1.7, 0.94),
            "TD3_BC": ("#ff7f0e", "-", 1.6, 0.90),
            "CQL": ("#17becf", "-", 1.6, 0.90),
            "BCQ": ("#9467bd", "-", 1.6, 0.90),
            "IQL_RAW160_ABS": ("#d62728", "-.", 1.3, 0.78),
        }
        for label, diag in traces_20152.items():
            key = label.split(" ")[0]
            col, ls, lw, alp = ov_style.get(key, ("#333333", "-", 1.4, 0.85))
            ph_t = np.array([r["pH3_true"] for r in diag])
            fa1_c = np.array([r["fa1_cmd_m3h"] for r in diag])
            fa2_c = np.array([r["fa2_cmd_m3h"] for r in diag])
            oob = float(np.mean((ph_t < 3.0) | (ph_t > 3.5)) * 100.0)
            axs[0].plot(t_h, ph_t, color=col, linestyle=ls, linewidth=lw, alpha=alp, label=f"{label} (OOB {oob:.1f}%)")
            axs[1].plot(t_h, fa1_c, color=col, linestyle=ls, linewidth=lw, alpha=alp)
            axs[2].plot(t_h, fa2_c, color=col, linestyle=ls, linewidth=lw, alpha=alp)

        axs[0].set_ylabel("Tank 3# pH3_true")
        axs[0].set_ylim(2.3, 4.2)
        axs[0].grid(alpha=0.25)
        axs[0].legend(loc="upper right", ncol=3, fontsize=8.3)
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

        fig2.suptitle(f"Offline RL Baselines 120h Closed-Loop Overlay — Held-Out Val-4 Seed 20152 ({run_title})", fontsize=13, fontweight="bold")
        fig2.tight_layout(rect=(0, 0, 1, 0.965))
        fig2.savefig(out_dir / "fig2_rl_val4_seed20152_overlay.png", dpi=150)
        plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="0", help="Comma-separated training seeds, e.g. '0' or '0,1,2'")
    parser.add_argument("--steps", type=int, default=80_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--algos", type=str, default=",".join(DEFAULT_ALGOS))
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--run-tag", type=str, default="")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(OFFICIAL_60EP_NPZ),
        help="Path to offline dataset .npz (default: 60ep official dataset).",
    )
    parser.add_argument(
        "--feature-mode",
        type=str,
        default="phys42_delta",
        choices=("phys42_delta", "raw160_delta"),
        help="Feature mode for the 5 delta-action baselines (default: phys42_delta).",
    )
    parser.add_argument("--reuse-existing", action="store_true", help="Reuse algos whose all checkpoint .npz files already exist.")
    parser.add_argument("--no-eval-ood", action="store_true", help="Skip Test-OOD closed-loop evaluation.")
    parser.add_argument("--ood-count", type=int, default=4, help="Number of blind_test_14 seeds for Test-OOD (default: 4).")
    parser.add_argument("--self-test", action="store_true", help="Fast 50-step unit & Torch<->NumPy parity test on all 6 algos.")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    algos = [x.strip().upper() for x in args.algos.split(",") if x.strip()]
    run_tag = args.run_tag or (f"stage1_seed{seeds[0]}_60ep_{args.steps//1000}k" if len(seeds) == 1 else f"stage2_seeds{'_'.join(map(str, seeds))}_60ep_{args.steps//1000}k")
    out_dir = BASE_OUT_DIR / ("_self_test" if args.self_test else run_tag)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Lazy import torch & trainers strictly inside main() (zero torch in Windows spawned workers!)
    import torch
    from offline_rl_trainers import (
        DeltaReplayBuffer,
        build_delta_rl_trainer,
        verify_trainer_numpy_parity,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gamma_m, k_sup, k_mix = get_v22_nominal_ff_coeffs()

    print("=" * 96, flush=True)
    print(f"V2.2-2D Pure Classic Offline RL Baselines | tag={run_tag} | mode={args.feature_mode} | device={device} | seeds={seeds}", flush=True)
    print(f"Algos: {algos} | steps={args.steps} | batch={args.batch_size} | delta_max=+/-{DELTA_RL_MAX_M3H} m3/h", flush=True)
    print("=" * 96, flush=True)

    # Load dataset (STRICTLY zero policy_id access!)
    ds_path = Path(args.dataset)
    with np.load(ds_path, allow_pickle=False) as d:
        obs_all = d["observations"].copy()
        next_obs_all = d["next_observations"].copy()
        act_all = d["actions"].copy()
        rew_all = d["rewards"].copy()
        term_all = d["terminals"].copy()
    assert obs_all.ndim == 2 and obs_all.shape[1] == 160 and obs_all.shape[0] % 1440 == 0
    n_eps_loaded = obs_all.shape[0] // 1440
    assert not term_all.any(), "V2.2/V2.3 continuous horizon must have terminals==False everywhere!"
    print(f"[Data] Loaded {n_eps_loaded}ep from {ds_path.name} ({obs_all.shape[0]} transitions) | rewards in [{rew_all.min():.3f}, {rew_all.max():.3f}], mean={rew_all.mean():.4f} | not_done=1.000", flush=True)

    buf_delta = DeltaReplayBuffer(
        obs_all, next_obs_all, act_all, rew_all, term_all,
        feature_mode=args.feature_mode, gamma_m=gamma_m, k_sup=k_sup, k_mix=k_mix,
        delta_max_m3h=DELTA_RL_MAX_M3H, device=device,
    )
    buf_raw160_abs = (
        DeltaReplayBuffer(
            obs_all, next_obs_all, act_all, rew_all, term_all,
            feature_mode="raw160_abs", gamma_m=gamma_m, k_sup=k_sup, k_mix=k_mix,
            delta_max_m3h=DELTA_RL_MAX_M3H, device=device,
        )
        if "IQL_RAW160_ABS" in algos
        else None
    )
    raw_parity_batch = obs_all[::1300][:64].copy()

    # ------------------------------------------------------------------
    # Fast Self-Test Mode (50 steps/algo + parity assertion + 1 worker check)
    # ------------------------------------------------------------------
    if args.self_test:
        print("\n[Self-Test] Running 50 training steps + Torch<->NumPy parity + spawned worker check...", flush=True)
        for al in algos:
            buf = buf_raw160_abs if al == "IQL_RAW160_ABS" else buf_delta
            tr = build_delta_rl_trainer(al, seeds=seeds, buffer=buf, max_steps=100)
            gens = [torch.Generator(device=device).manual_seed(s * 997 + 13) for s in seeds]
            last_m: dict[str, float] = {}
            for st_i in range(50):
                last_m = tr.train_step(buf.sample(args.batch_size, gens), compute_metrics=(st_i == 49))
            err = verify_trainer_numpy_parity(tr, raw_parity_batch, seed_idx=0, tol=1e-4)
            pol = tr.export_numpy_policy(seed_idx=0)
            p_path = ckpt_dir / f"selftest_{al}.npz"
            pol.save_npz(p_path)
            print(f"  [PASS] {al:15s}: parity_max_err={err:.2e} | sample_metrics={ {k: round(v, 4) for k, v in list(last_m.items())[:5]} }", flush=True)
        # Verify 1 spawned CPU worker on first & last algo
        check_algos = [algos[0], algos[-1]] if len(algos) >= 2 else [algos[0]]
        with ProcessPoolExecutor(max_workers=len(check_algos)) as pool:
            futs = [
                (al_c, pool.submit(eval_delta_rl_episode_worker, (str(ckpt_dir / f"selftest_{al_c}.npz"), VAL_4_OFFICIAL_SEEDS[0], 0, 50, False)))
                for al_c in check_algos
            ]
            res_str = ", ".join(f"{al_c} OOB={f.result()['OOB_pct']:.1f}%" for al_c, f in futs)
        print(f"  [PASS] Zero-torch worker check: {res_str}", flush=True)
        print("[Self-Test] ALL PASSED!", flush=True)
        return

    checkpoints = [c for c in DEFAULT_CHECKPOINTS if c <= args.steps]
    if args.steps not in checkpoints:
        checkpoints.append(args.steps)
    log_every = 2_500

    # Open persistent zero-torch CPU pool so Val-4 evaluations overlap asynchronously with GPU training!
    pool = ProcessPoolExecutor(max_workers=args.workers)
    pending_evals: list[tuple[str, int, int, int, Future]] = []  # (algo, train_seed, step, eval_seed, future)
    ref_futures: list[tuple[str, int, Future]] = []

    base_cfg = make_v22_2d_config()
    ood_cfg = make_v23_ood_config()
    manifest = load_seed_manifest()
    test_ood_seeds = [int(s) for s in manifest["blind_test_14_seeds"][: max(1, int(args.ood_count))]]
    eval_ood = not bool(args.no_eval_ood)

    ref_kinds = ("GoodSpatialFF_5m", "Behavior_Pool", "SkilledManualEventFF_5m", "StaticFFPID_5m")
    for rk in ref_kinds:
        for es in VAL_4_OFFICIAL_SEEDS:
            want_tr = (rk == "GoodSpatialFF_5m" and int(es) == 20152)
            ref_futures.append((rk, int(es), pool.submit(eval_baseline_worker, (base_cfg, rk, "S3_multi_ou_drift", int(es), want_tr))))
    ref_ood_futures: list[tuple[str, int, Future]] = []
    if eval_ood:
        for rk in ref_kinds:
            for es in test_ood_seeds:
                ref_ood_futures.append((rk, int(es), pool.submit(eval_baseline_worker, (ood_cfg, rk, "S3_multi_ou_drift", int(es), False))))

    health_by_algo: dict[str, list[dict[str, float]]] = {}
    parity_by_algo: dict[str, float] = {}
    train_times: dict[str, float] = {}
    ckpt_paths: dict[tuple[str, int, int], str] = {}

    t_global = time.time()
    use_cg = (device == "cuda")

    def _capture_step_graph(trainer_obj, buf_obj, gens_obj, n_steps_per_replay: int = 1):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                for _k in range(n_steps_per_replay):
                    trainer_obj.train_step(buf_obj.sample(args.batch_size, gens_obj), compute_metrics=False)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _k in range(n_steps_per_replay):
                trainer_obj.train_step(buf_obj.sample(args.batch_size, gens_obj), compute_metrics=False)
        return g

    for al in algos:
        # Optional reuse of already-completed checkpoint sets (never wastes completed GPU runs!)
        if args.reuse_existing:
            expected_files = [ckpt_dir / f"{al}_s{ts}_step{st}.npz" for ts in seeds for st in checkpoints]
            if all(p.exists() for p in expected_files):
                for ts in seeds:
                    for st in checkpoints:
                        p_path = ckpt_dir / f"{al}_s{ts}_step{st}.npz"
                        ckpt_paths[(al, ts, st)] = str(p_path)
                        for es in VAL_4_OFFICIAL_SEEDS:
                            fut = pool.submit(eval_delta_rl_episode_worker, (str(p_path), int(es), int(ts), int(st), False))
                            pending_evals.append((al, int(ts), int(st), int(es), fut))
                hp = ckpt_dir / f"{al}_health.json"
                health_by_algo[al] = json.loads(hp.read_text(encoding="utf-8")) if hp.exists() else []
                train_times[al] = 0.0
                parity_by_algo[al] = 0.0
                print(f"[Reuse] Loaded all {len(expected_files)} existing checkpoints for [{al}] and queued Val-4 evals.", flush=True)
                continue

        buf = buf_raw160_abs if al == "IQL_RAW160_ABS" else buf_delta
        trainer = build_delta_rl_trainer(al, seeds=seeds, buffer=buf, max_steps=args.steps)
        gens = [torch.Generator(device=device).manual_seed(s * 10007 + 42) for s in seeds]
        h_logs: list[dict[str, float]] = []

        t0 = time.time()
        max_par_err = 0.0
        ckpt_set = set(checkpoints)

        # Run step 1 eagerly for initial health snapshot
        if hasattr(trainer, "update_cosine_lr"):
            trainer.update_cosine_lr(1)
        m0 = trainer.train_step(buf.sample(args.batch_size, gens), compute_metrics=True)
        h_logs.append({"step": 1, **{k: float(v) for k, v in m0.items()}})

        # Prepare CUDAGraph(s) for blazingly fast WDDM-bypass training on RTX 5050
        step_per_replay = 2 if al == "TD3_BC" else 1
        cg_main = None
        cg_warmup = None
        if use_cg:
            if al == "CQL":
                cg_warmup = _capture_step_graph(trainer, buf, gens, n_steps_per_replay=1)
            else:
                # For TD3_BC, align total_it to even before capturing (odd+even) 2-step block
                if al == "TD3_BC" and trainer.total_it % 2 == 1:
                    trainer.train_step(buf.sample(args.batch_size, gens), compute_metrics=False)
                cg_main = _capture_step_graph(trainer, buf, gens, n_steps_per_replay=step_per_replay)

        step = int(trainer.total_it)
        cql_warm_end = getattr(trainer, "bc_warmup_steps", 0) if al == "CQL" else 0

        while step < args.steps:
            # Next boundary where we want logging, checkpointing, LR refresh, or CQL phase transition
            next_targets = [args.steps]
            next_targets.append(((step // log_every) + 1) * log_every)
            for c in checkpoints:
                if c > step:
                    next_targets.append(c)
                    break
            if al == "CQL" and step < cql_warm_end:
                next_targets.append(cql_warm_end)
            if hasattr(trainer, "update_cosine_lr"):
                next_targets.append(((step // 100) + 1) * 100)
            target_step = min(next_targets)

            # Transition CQL from BC-warmup graph to SAC+CQL graph cleanly at step == cql_warm_end
            if use_cg and al == "CQL" and step >= cql_warm_end and cg_main is None:
                trainer.total_it = step
                # Warmup + capture SAC+CQL graph (runs 3 warmup steps inside capture)
                cg_main = _capture_step_graph(trainer, buf, gens, n_steps_per_replay=1)
                step = int(trainer.total_it)
                if step >= target_step:
                    target_step = min(args.steps, ((step // log_every) + 1) * log_every)

            active_cg = cg_warmup if (al == "CQL" and step < cql_warm_end) else cg_main

            # Replay fast CUDAGraph up to `target_step - 1` (leaving final step eager if logging/checkpointing)
            need_eager_end = (target_step % log_every == 0) or (target_step in ckpt_set)
            fast_end = target_step - (1 if need_eager_end else 0)
            if active_cg is not None and fast_end > step:
                n_replays = (fast_end - step) // step_per_replay
                for _ in range(n_replays):
                    active_cg.replay()
                step += n_replays * step_per_replay
                trainer.total_it = step

            # Finish remaining 0..2 steps eagerly (and compute full health metrics at boundaries)
            m = {}
            while step < target_step:
                step += 1
                trainer.total_it = step - 1
                is_last_of_seg = (step == target_step) and need_eager_end
                m = trainer.train_step(buf.sample(args.batch_size, gens), compute_metrics=is_last_of_seg)

            if hasattr(trainer, "update_cosine_lr"):
                trainer.update_cosine_lr(step)

            if m:
                h_logs.append({"step": int(step), **{k: float(v) for k, v in m.items()}})

            if step in ckpt_set:
                if step == checkpoints[0] or step == checkpoints[-1]:
                    for si in range(len(seeds)):
                        perr = verify_trainer_numpy_parity(trainer, raw_parity_batch, seed_idx=si, tol=1e-4)
                        max_par_err = max(max_par_err, perr)

                for si, ts in enumerate(seeds):
                    pol = trainer.export_numpy_policy(seed_idx=si)
                    p_path = ckpt_dir / f"{al}_s{ts}_step{step}.npz"
                    pol.save_npz(p_path)
                    ckpt_paths[(al, ts, step)] = str(p_path)
                    for es in VAL_4_OFFICIAL_SEEDS:
                        fut = pool.submit(eval_delta_rl_episode_worker, (str(p_path), int(es), int(ts), int(step), False))
                        pending_evals.append((al, int(ts), int(step), int(es), fut))

                q_str = f"Q={m.get('q_mean', float('nan')):+5.2f}(max {m.get('q_max', float('nan')):+5.1f})" if "q_mean" in m else "Q=--"
                extra_s = ""
                if al == "CQL":
                    extra_s = f" cql_d={m['cql_diff']:.2f} a'={m['cql_alpha_eff']:.2f} std={m['pi_std']:.2f}"
                elif al == "BCQ":
                    extra_s = f" rec={m['vae_recon']:.4f} kl={m['vae_kl']:.4f} cstd={m['cand_std']:.3f}"
                elif al == "TD3_BC":
                    extra_s = f" lam={m['lmbda']:.2f} qgap={m['q_gap']:+.2f}"
                elif al.startswith("IQL"):
                    extra_s = f" vf={m['vf_loss']:.3f} adv_s={m['adv_std']:.2f} p95w={m['exp_adv_p95']:.1f}"
                print(
                    f"[{al:14s} step={step:6d}/{args.steps}] {time.time()-t0:5.1f}s | "
                    f"{q_str} |pi-a|={m.get('act_diff_l1', 0.0):.3f}{extra_s}",
                    flush=True,
                )

        train_times[al] = round(time.time() - t0, 2)
        health_by_algo[al] = h_logs
        parity_by_algo[al] = float(max_par_err)
        (ckpt_dir / f"{al}_health.json").write_text(json.dumps(h_logs, indent=2), encoding="utf-8")
        print(f"  -> [{al}] GPU training finished in {train_times[al]:.1f}s (max parity err={max_par_err:.2e})", flush=True)

    print(f"\n[Eval] Waiting for {len(pending_evals)} Val-4 120h episodes + {len(ref_futures)} reference episodes...", flush=True)
    # Collect all episode records
    eval_grid: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for al, ts, step, _es, fut in pending_evals:
        rec = fut.result()
        eval_grid.setdefault((al, ts, step), []).append(rec)

    ref_recs: dict[str, list[dict[str, Any]]] = {rk: [] for rk in ref_kinds}
    traces_20152: dict[str, list[dict[str, Any]]] = {}
    for rk, es, fut in ref_futures:
        rec = fut.result()
        tr = rec.pop("diagnostics", None)
        ref_recs[rk].append(rec)
        if rk == "GoodSpatialFF_5m" and es == 20152 and tr is not None:
            traces_20152["GoodSpatialFF_5m"] = tr
    ref_val4_agg = {rk: summarize_episode_records(recs) for rk, recs in ref_recs.items()}

    ref_ood_agg: dict[str, dict[str, float]] = {}
    if eval_ood:
        ref_ood_recs: dict[str, list[dict[str, Any]]] = {rk: [] for rk in ref_kinds}
        for rk, _es, fut in ref_ood_futures:
            ref_ood_recs[rk].append(fut.result())
        ref_ood_agg = {rk: summarize_episode_records(recs) for rk, recs in ref_ood_recs.items()}

    # Aggregate learning curves across seeds
    curve_rows: list[dict[str, Any]] = []
    curve_by_algo: dict[str, dict[int, dict[str, float]]] = {al: {} for al in algos}
    best_by_algo: dict[str, dict[str, Any]] = {}
    last_by_algo: dict[str, dict[str, Any]] = {}

    for al in algos:
        h_map = {int(h["step"]): h for h in health_by_algo[al]}
        for step in checkpoints:
            per_seed_aggs = [aggregate_cl_records(eval_grid[(al, ts, step)]) for ts in seeds]
            # Mean & std across seeds
            agg_mean: dict[str, float] = {}
            for k in per_seed_aggs[0].keys():
                vals = [a[k] for a in per_seed_aggs]
                agg_mean[k] = float(np.mean(vals))
            agg_mean["All_OOB_std"] = float(np.std([a["All_OOB_pct"] for a in per_seed_aggs])) if len(seeds) > 1 else 0.0
            agg_mean["Step_Ret_std"] = float(np.std([a["Avg_Step_Return"] for a in per_seed_aggs])) if len(seeds) > 1 else 0.0
            curve_by_algo[al][step] = agg_mean

            hm = h_map.get(step, {})
            curve_rows.append({
                "algo": al,
                "step": step,
                "Val4_OOB_pct": agg_mean["All_OOB_pct"],
                "Val4_OOB_std": agg_mean["All_OOB_std"],
                "Val4_Worst_OOB": agg_mean["Worst_Week_OOB_pct"],
                "R1_OOB": agg_mean["R1_OOB_pct"],
                "R2_OOB": agg_mean["R2_OOB_pct"],
                "R3_OOB": agg_mean["R3_OOB_pct"],
                "R4a_OOB": agg_mean["R4a_OOB_pct"],
                "R4b_OOB": agg_mean["R4b_OOB_pct"],
                "OAR_below280_pct": agg_mean.get("OAR_below280_pct", float("nan")),
                "OAR_below250_pct": agg_mean.get("OAR_below250_pct", float("nan")),
                "Max_OOB_Run_min": agg_mean.get("Max_OOB_Run_min", float("nan")),
                "Max_OverAcid_Run_min": agg_mean.get("Max_OverAcid_Run_min", float("nan")),
                "Actuator_Track_MAE_m3h": agg_mean.get("Actuator_Track_MAE_m3h", float("nan")),
                "RMSE_325": agg_mean["RMSE_325"],
                "Avg_Step_Return": agg_mean["Avg_Step_Return"],
                "Mean_dFa": agg_mean["Mean_step_dFa_cmd"],
                "Rev2_Fa1": agg_mean["Rev2_Fa1_pct"],
                "AntiPhase_pct": agg_mean["AntiPhase_pct"],
                "Sludge1_pct": agg_mean["Sludge1_pct"],
                "Fa2_Zero_pct": agg_mean["Fa2_Zero_pct"],
                "q_mean": hm.get("q_mean", float("nan")),
                "q_max": hm.get("q_max", float("nan")),
                "act_diff_l1": hm.get("act_diff_l1", float("nan")),
                "q_gap": hm.get("q_gap", float("nan")),
            })

        best_step = min(checkpoints, key=lambda c: curve_by_algo[al][c]["All_OOB_pct"])
        best_by_algo[al] = {**curve_by_algo[al][best_step], "best_step": int(best_step)}
        last_by_algo[al] = {**curve_by_algo[al][checkpoints[-1]], "best_step": int(checkpoints[-1])}

    # Evaluate Last@80k (Primary) AND Best@Val-ID (OracleEarly) on Test-OOD (shifted disturbances/mineralogy/probe/valve)
    ood_by_algo_last: dict[str, dict[str, float]] = {}
    ood_by_algo_best: dict[str, dict[str, float]] = {}
    ood_eval_grid: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    if eval_ood:
        ood_futs: list[tuple[str, int, int, Future]] = []
        queued_keys: set[tuple[str, int, int]] = set()
        for al in algos:
            target_steps = {int(checkpoints[-1]), int(best_by_algo[al]["best_step"])}
            for st in sorted(target_steps):
                for ts in seeds:
                    if (al, ts, st) in queued_keys:
                        continue
                    queued_keys.add((al, ts, st))
                    p_path = ckpt_paths[(al, ts, st)]
                    for es in test_ood_seeds:
                        ood_futs.append((
                            al,
                            int(ts),
                            int(st),
                            pool.submit(eval_delta_rl_episode_worker, (p_path, int(es), int(ts), int(st), False, True)),
                        ))
        print(f"[Eval-OOD] Evaluating {len(ood_futs)} Test-OOD episodes on seeds {test_ood_seeds}...", flush=True)
        for al, ts, st, fut in ood_futs:
            ood_eval_grid.setdefault((al, ts, st), []).append(fut.result())

        for al in algos:
            for st, dst_map in [(int(checkpoints[-1]), ood_by_algo_last), (int(best_by_algo[al]["best_step"]), ood_by_algo_best)]:
                per_seed_ood = [aggregate_cl_records(ood_eval_grid[(al, ts, st)]) for ts in seeds]
                agg_m: dict[str, float] = {k: float(np.mean([a[k] for a in per_seed_ood])) for k in per_seed_ood[0].keys()}
                agg_m["All_OOB_std"] = float(np.std([a["All_OOB_pct"] for a in per_seed_ood])) if len(seeds) > 1 else 0.0
                dst_map[al] = agg_m

    # Re-run seed0 Last@80k trace on Seed 20152 for crisp 120h overlay plot (~1.5s parallel)
    trace_futs: list[tuple[str, Future]] = []
    for al in algos:
        l_step = int(checkpoints[-1])
        p_path = ckpt_paths[(al, seeds[0], l_step)]
        trace_futs.append((f"{al} (@{l_step//1000}k)", pool.submit(eval_delta_rl_episode_worker, (p_path, 20152, seeds[0], l_step, True, False))))
    for label, fut in trace_futs:
        rec = fut.result()
        traces_20152[label] = rec["diagnostics"]
    pool.shutdown(wait=True)

    # Print crisp final summary table: Last@80k PRIMARY first, Best@Oracle second, with Val-ID + Test-OOD + tail risk
    print("\n" + "=" * 158, flush=True)
    print(
        f"{'Algo':14s} {'Ckpt':15s} | {'ValID_OOB':>12s} {'TestOOD_OOB':>12s} {'WorstID':>7s} | "
        f"{'OAR/UAR':>9s} {'<2.8%':>5s} {'<2.5%':>5s} {'MaxRun':>6s} {'MaxOA':>5s} | "
        f"{'R4a':>5s} {'R4b':>5s} {'ActMAE':>6s} {'Slg1':>5s} {'AntiP':>5s} {'Ret':>6s}",
        flush=True,
    )
    print("-" * 158, flush=True)
    summary_rows: list[dict[str, Any]] = []
    for al in algos:
        modes = [
            (f"Last@{checkpoints[-1]//1000}k*", last_by_algo[al], ood_by_algo_last.get(al, {})),
            (f"Oracle@{best_by_algo[al]['best_step']//1000}k", best_by_algo[al], ood_by_algo_best.get(al, {})),
        ]
        for mode_label, d_agg, o_agg in modes:
            val_str = f"{d_agg['All_OOB_pct']:5.2f}+/-{d_agg.get('All_OOB_std', 0.0):4.2f}"
            ood_oob = o_agg.get("All_OOB_pct", float("nan"))
            ood_std = o_agg.get("All_OOB_std", 0.0)
            ood_str = f"{ood_oob:5.2f}+/-{ood_std:4.2f}" if np.isfinite(ood_oob) else f"{'--':>12s}"
            print(
                f"{al:14s} {mode_label:15s} | {val_str:>12s} {ood_str:>12s} {d_agg['Worst_Week_OOB_pct']:6.1f}% | "
                f"{d_agg['OAR_below30_pct']:4.1f}/{d_agg['UAR_above35_pct']:4.1f} "
                f"{d_agg.get('OAR_below280_pct', 0.0):5.2f} {d_agg.get('OAR_below250_pct', 0.0):5.2f} "
                f"{d_agg.get('Max_OOB_Run_min', 0.0):5.0f}m {d_agg.get('Max_OverAcid_Run_min', 0.0):4.0f}m | "
                f"{d_agg['R4a_OOB_pct']:5.1f} {d_agg['R4b_OOB_pct']:5.1f} "
                f"{d_agg.get('Actuator_Track_MAE_m3h', 0.0):6.2f} {d_agg['Sludge1_pct']:5.1f} "
                f"{d_agg['AntiPhase_pct']:5.1f} {d_agg['Avg_Step_Return']:+6.3f}",
                flush=True,
            )
            summary_rows.append({
                "algo": al,
                "ckpt_mode": mode_label,
                "step": d_agg["best_step"],
                "Val4_OOB_pct": d_agg["All_OOB_pct"],
                "Val4_OOB_std": d_agg.get("All_OOB_std", 0.0),
                "TestOOD_OOB_pct": ood_oob,
                "TestOOD_OOB_std": ood_std,
                "TestOOD_OAR_below280_pct": o_agg.get("OAR_below280_pct", float("nan")),
                "TestOOD_OAR_below250_pct": o_agg.get("OAR_below250_pct", float("nan")),
                "TestOOD_Max_OOB_Run_min": o_agg.get("Max_OOB_Run_min", float("nan")),
                "TestOOD_Sludge1_pct": o_agg.get("Sludge1_pct", float("nan")),
                "Val4_Worst_OOB": d_agg["Worst_Week_OOB_pct"],
                "R1_OOB": d_agg["R1_OOB_pct"],
                "R2_OOB": d_agg["R2_OOB_pct"],
                "R3_OOB": d_agg["R3_OOB_pct"],
                "R4a_OOB": d_agg["R4a_OOB_pct"],
                "R4b_OOB": d_agg["R4b_OOB_pct"],
                "OAR_pct": d_agg["OAR_below30_pct"],
                "UAR_pct": d_agg["UAR_above35_pct"],
                "OAR_below280_pct": d_agg.get("OAR_below280_pct", float("nan")),
                "OAR_below250_pct": d_agg.get("OAR_below250_pct", float("nan")),
                "Max_OOB_Run_min": d_agg.get("Max_OOB_Run_min", float("nan")),
                "Max_OverAcid_Run_min": d_agg.get("Max_OverAcid_Run_min", float("nan")),
                "Actuator_Track_MAE_m3h": d_agg.get("Actuator_Track_MAE_m3h", float("nan")),
                "RMSE_325": d_agg["RMSE_325"],
                "Avg_Step_Return": d_agg["Avg_Step_Return"],
                "Mean_dFa": d_agg["Mean_step_dFa_cmd"],
                "Rev2_Fa1": d_agg["Rev2_Fa1_pct"],
                "Rev2_Fa2": d_agg["Rev2_Fa2_pct"],
                "Spk8_Fa1": d_agg["Spk8_Fa1_cnt"],
                "AntiPhase_pct": d_agg["AntiPhase_pct"],
                "Sludge1_pct": d_agg["Sludge1_pct"],
                "Fa1_Share_pct": d_agg["Fa1_Share_mean"] * 100.0,
                "Fa2_Zero_pct": d_agg["Fa2_Zero_pct"],
            })
        print("-" * 158, flush=True)
    for rk in ref_kinds:
        ra = ref_val4_agg[rk]
        ro = ref_ood_agg.get(rk, {})
        val_str = f"{ra['All_OOB_pct']:5.2f}%      "
        ood_oob = ro.get("All_OOB_pct", float("nan"))
        ood_str = f"{ood_oob:5.2f}%      " if np.isfinite(ood_oob) else f"{'--':>12s}"
        print(
            f"REF_{rk[:10]:10s} {'Reference':15s} | {val_str:>12s} {ood_str:>12s} {ra['Worst_Week_OOB_pct']:6.1f}% | "
            f"{ra['OAR_below30_pct']:4.1f}/{ra['UAR_above35_pct']:4.1f} "
            f"{ra.get('OAR_below280_pct', 0.0):5.2f} {ra.get('OAR_below250_pct', 0.0):5.2f} "
            f"{ra.get('Max_OOB_Run_min', 0.0):5.0f}m {ra.get('Max_OverAcid_Run_min', 0.0):4.0f}m | "
            f"{ra['R4a_OOB_pct']:5.1f} {ra['R4b_OOB_pct']:5.1f} "
            f"{ra.get('Actuator_Track_MAE_m3h', 0.0):6.2f} {ra['Sludge1_pct']:5.1f} "
            f"{'--':>5s} {ra['Avg_Step_Return']:+6.3f}",
            flush=True,
        )
    print("=" * 158, flush=True)

    # Save CSVs & full JSON
    with open(out_dir / "summary_last_and_best.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    with open(out_dir / "learning_curves.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        w.writeheader()
        w.writerows(curve_rows)

    full_json = {
        "run_tag": run_tag,
        "feature_mode": args.feature_mode,
        "dataset": str(ds_path),
        "seeds": seeds,
        "steps": args.steps,
        "checkpoints": checkpoints,
        "val_id_seeds": list(VAL_4_OFFICIAL_SEEDS),
        "test_ood_seeds": test_ood_seeds if eval_ood else [],
        "total_wall_sec": round(time.time() - t_global, 2),
        "train_times_sec": train_times,
        "max_parity_err_by_algo": parity_by_algo,
        "ref_val4_baselines": ref_val4_agg,
        "ref_ood_baselines": ref_ood_agg,
        "last_by_algo": last_by_algo,
        "best_by_algo": best_by_algo,
        "ood_by_algo_last": ood_by_algo_last,
        "ood_by_algo_best": ood_by_algo_best,
        "health_logs": health_by_algo,
        "eval_episodes": {f"{al}_s{ts}_step{st}": recs for (al, ts, st), recs in eval_grid.items()},
        "ood_eval_episodes": {f"{al}_s{ts}_step{st}": recs for (al, ts, st), recs in ood_eval_grid.items()},
    }
    (out_dir / "full_report.json").write_text(json.dumps(full_json, indent=2, default=str), encoding="utf-8")

    make_rl_plots(
        out_dir, algos, checkpoints, curve_by_algo, best_by_algo, last_by_algo,
        health_by_algo, ref_val4_agg, traces_20152, run_tag,
    )
    print(f"\n[Done] Total elapsed {time.time()-t_global:.1f}s | Outputs saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
