"""V2.5 Stage-1 Step-3 Fast 1-Seed Closed-Loop Validation & Dual-Valve Gradient Audit.

Supports decoupled GPU training (`--mode train-only --tracks ...`) and zero-Torch 12-worker CPU
Val-4 evaluation + plotting (`--mode eval-and-plot`) so multiple tracks can saturate the RTX GPU
in parallel without Windows CPU-pool contention.

Tracks (40k steps on 30ep = 237 epochs, exact epoch parity with 80k on 60ep):
  Track 1 : `rho00_raw160`   (D_rho00, raw160_delta)          -> BC, IQL, TD3_BC
  Track 2 : `rho10_raw160`   (D_rho10, raw160_delta)          -> BC, IQL, TD3_BC
  Track 3 : `rho10_plus_ut`  (D_rho10, raw160_plus_ut_delta)  -> IQL, TD3_BC
  Track 4a: `rho00_mask_act` (D_rho00, raw160_mask_act_delta) -> BC, IQL, TD3_BC
  Track 4b: `rho10_mask_act` (D_rho10, raw160_mask_act_delta) -> BC, IQL, TD3_BC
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
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT_V25 = Path(__file__).resolve().parent
if str(ROOT_V25) not in sys.path:
    sys.path.insert(0, str(ROOT_V25))

from bc_features import VAL_4_OFFICIAL_SEEDS, get_v22_nominal_ff_coeffs
from closed_loop_eval import summarize_episode_records
from config import make_v25_2d_config
from multi_rate_env import action_to_fa2d_cmd
from offline_rl_policy_np import DELTA_RL_MAX_M3H, eval_v25_delta_rl_episode_worker

DEFAULT_CHECKPOINTS: tuple[int, ...] = (5_000, 10_000, 15_000, 20_000, 30_000, 40_000)

ALL_TRACK_DEFS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("rho00_raw160", "rho00", "raw160_delta", ("BC", "IQL", "TD3_BC")),
    ("rho10_raw160", "rho10", "raw160_delta", ("BC", "IQL", "TD3_BC")),
    ("rho10_plus_ut", "rho10", "raw160_plus_ut_delta", ("IQL", "TD3_BC")),
    ("rho00_mask_act", "rho00", "raw160_mask_act_delta", ("BC", "IQL", "TD3_BC")),
    ("rho10_mask_act", "rho10", "raw160_mask_act_delta", ("BC", "IQL", "TD3_BC")),
)


def _load_v25_dataset(tag: str, n_ep: int = 30) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    d_dir = ROOT_V25 / "datasets" / f"v2_5_{tag}_{n_ep}ep"
    ds = {k: v for k, v in np.load(d_dir / f"zhuye_v25_{tag}_{n_ep}ep.npz", allow_pickle=False).items()}
    dg = {k: v for k, v in np.load(d_dir / f"zhuye_v25_{tag}_{n_ep}ep_diagnostics.npz", allow_pickle=False).items()}
    return ds, dg


def _build_next_ut(u_offlog: np.ndarray, ep_steps: int = 1440) -> np.ndarray:
    n_eps = u_offlog.shape[0] // ep_steps
    u3 = u_offlog.reshape(n_eps, ep_steps, -1)
    nu3 = np.empty_like(u3)
    nu3[:, :-1, :] = u3[:, 1:, :]
    nu3[:, -1, :] = u3[:, -1, :]
    return nu3.reshape(-1, u_offlog.shape[1])


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, float]:
    agg = summarize_episode_records(records)
    for k in (
        "Mean_L1_dFa_m3h",
        "Silence_L1_lt08_pct",
        "Rev2_Fa1_pct",
        "Rev2_Fa2_pct",
        "Spk8_Fa1_cnt",
        "Spk8_Fa2_cnt",
        "AntiPhase_pct",
        "Blind90_OOB_pct",
        "Steady_OOB_pct",
        "BoundaryC34_OOB_pct",
        "OrthoC56_OOB_pct",
    ):
        vals = [float(r[k]) for r in records if k in r and not math.isnan(float(r[k]))]
        agg[k] = float(np.mean(vals)) if vals else float("nan")
    return agg


def _compute_dual_region_critic_gradients(
    trainer,
    buffer,
    dg: dict[str, np.ndarray],
    fa_tot_cmd: np.ndarray,
    *,
    max_per_zone: int = 2000,
) -> dict[str, Any]:
    """Exact PyTorch autograd audit of dQ/d(dFa1), dQ/d(dFa2), dQ/d(dFa_tot) on 4 diagnostic zones."""
    import torch

    ph5 = dg["pH3_true_5m"].astype(np.float64)
    msw = dg["mins_since_switch_5m"].astype(np.int32)
    dfa_star = dg["delta_fa_star_5m"].astype(np.float64)

    zones = {
        "Z1_Latent_OA": (
            (msw >= 15) & (msw <= 90) & (ph5 >= 3.0) & (ph5 <= 3.5) & (dfa_star <= -10.0),
            "pos_wrong",
        ),
        "Z1_Latent_UA": (
            (msw >= 15) & (msw <= 90) & (ph5 >= 3.0) & (ph5 <= 3.5) & (dfa_star >= 10.0),
            "neg_wrong",
        ),
        "Z2_OOB_OA": (
            (ph5 >= 2.7) & (ph5 < 3.0) & (fa_tot_cmd > 45.0),
            "pos_wrong",
        ),
        "Z2_OOB_UA": (
            (ph5 > 3.5) & (ph5 <= 3.7) & (fa_tot_cmd < 245.0),
            "neg_wrong",
        ),
    }

    scale = 1.0 / float(buffer.delta_max_m3h)
    out: dict[str, Any] = {}
    for zname, (mask, wrong_rule) in zones.items():
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            out[zname] = {"n": 0}
            continue
        if idx.size > max_per_zone:
            stride = max(1, idx.size // max_per_zone)
            idx = idx[::stride][:max_per_zone]
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=buffer.device)
        s_b = buffer.obs[idx_t].unsqueeze(0)
        a_b = buffer.actions[idx_t].unsqueeze(0).detach().clone().requires_grad_(True)
        sa = torch.cat([s_b, a_b], dim=-1)
        q_val = 0.5 * (trainer.q1(sa) + trainer.q2(sa))
        grads = torch.autograd.grad(q_val.sum(), a_b, create_graph=False)[0][0].detach().cpu().numpy() * scale
        g1 = grads[:, 0]
        g2 = grads[:, 1]
        gt = g1 + g2
        if wrong_rule == "pos_wrong":
            w1 = float(100.0 * np.mean(g1 > 0.0))
            w2 = float(100.0 * np.mean(g2 > 0.0))
            wt = float(100.0 * np.mean(gt > 0.0))
            wb = float(100.0 * np.mean((g1 > 0.0) & (g2 > 0.0)))
        else:
            w1 = float(100.0 * np.mean(g1 < 0.0))
            w2 = float(100.0 * np.mean(g2 < 0.0))
            wt = float(100.0 * np.mean(gt < 0.0))
            wb = float(100.0 * np.mean((g1 < 0.0) & (g2 < 0.0)))
        out[zname] = {
            "n": int(idx.size),
            "wrong_Fa1_pct": round(w1, 2),
            "wrong_Fa2_pct": round(w2, 2),
            "wrong_FaTot_pct": round(wt, 2),
            "wrong_Both_pct": round(wb, 2),
            "mean_g1": round(float(np.mean(g1)), 5),
            "mean_g2": round(float(np.mean(g2)), 5),
            "mean_gtot": round(float(np.mean(gt)), 5),
        }
    return out


def _run_train_only(track_names: list[str], *, seed: int, steps: int, batch_size: int, latent_scale: float) -> None:
    import torch
    from offline_rl_trainers import DeltaReplayBuffer, IQLDeltaTrainer, PureBCTrainer, TD3BCDeltaTrainer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = make_v25_2d_config(latent_scale=float(latent_scale))
    gamma_m, k_sup, k_mix = get_v22_nominal_ff_coeffs()
    ckpts_run = tuple(c for c in DEFAULT_CHECKPOINTS if c <= int(steps))
    if int(steps) not in ckpts_run:
        ckpts_run = (*ckpts_run, int(steps))

    out_dir = ROOT_V25 / "results" / "stage1_fastcheck"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cache_ds: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]] = {}
    for tname, dtag, fmode, algos in ALL_TRACK_DEFS:
        if tname not in track_names:
            continue
        if dtag not in cache_ds:
            ds_t, dg_t = _load_v25_dataset(dtag, 30)
            fa2d = action_to_fa2d_cmd(ds_t["actions"], cfg.plant.fa1_bounds_m3h, cfg.plant.fa2_bounds_m3h)
            cache_ds[dtag] = (ds_t, dg_t, fa2d[:, 0] + fa2d[:, 1])
        ds, dg, fa_tot = cache_ds[dtag]

        u_arr = dg["u_offlog_8d"].astype(np.float32) if fmode == "raw160_plus_ut_delta" else None
        nu_arr = _build_next_ut(u_arr, ep_steps=cfg.multi_rate.episode_steps) if u_arr is not None else None

        buf = DeltaReplayBuffer(
            ds["observations"],
            ds["next_observations"],
            ds["actions"],
            ds["rewards"],
            ds["terminals"],
            feature_mode=fmode,
            gamma_m=gamma_m,
            k_sup=k_sup,
            k_mix=k_mix,
            delta_max_m3h=DELTA_RL_MAX_M3H,
            device=device,
            u_offlog=u_arr,
            next_u_offlog=nu_arr,
        )
        raw_sample = ds["observations"][:64]
        ut_sample = u_arr[:64] if u_arr is not None else None
        raw_for_torch = np.concatenate([raw_sample, ut_sample], axis=-1) if ut_sample is not None else raw_sample

        track_meta: dict[str, Any] = {
            "track": tname,
            "feature_mode": fmode,
            "seed": int(seed),
            "steps": int(steps),
            "checkpoints": list(ckpts_run),
            "parity_max": {},
            "grad_logs": {},
        }

        for algo in algos:
            t_a = time.perf_counter()
            track_meta["grad_logs"][algo] = {}
            seeds = [int(seed)]
            if algo == "BC":
                trainer = PureBCTrainer(seeds=seeds, buffer=buf, max_steps=int(steps))
            elif algo == "IQL":
                trainer = IQLDeltaTrainer(seeds=seeds, buffer=buf, max_steps=int(steps))
            elif algo == "TD3_BC":
                trainer = TD3BCDeltaTrainer(seeds=seeds, buffer=buf, max_steps=int(steps))
            else:
                raise ValueError(algo)

            g_samp = torch.Generator(device=device)
            g_samp.manual_seed(int(seed) * 10007 + 202625)
            gens = [g_samp]

            pmax = 0.0
            for step in range(1, int(steps) + 1):
                if hasattr(trainer, "update_cosine_lr"):
                    trainer.update_cosine_lr(step)
                batch = buf.sample(int(batch_size), gens)
                trainer.train_step(batch, compute_metrics=False)

                if step in ckpts_run:
                    np_pol = trainer.export_numpy_policy(seed_idx=0)
                    if step in (ckpts_run[0], ckpts_run[-1]):
                        a_th = trainer.act_torch_batch(raw_for_torch, seed_idx=0)
                        s_np = np_pol.encode_state_batch(raw_sample, ut_batch=ut_sample)
                        a_np = np_pol.act_norm_from_state_batch(s_np)
                        p_err = float(np.max(np.abs(a_th - a_np)))
                        pmax = max(pmax, p_err)
                        assert p_err < 1e-4, f"Parity violation on {tname}:{algo}@{step}: {p_err}"

                    npz_p = ckpt_dir / tname / f"{algo}_s{seed}_step{step}.npz"
                    np_pol.save_npz(npz_p)

                    if algo in ("IQL", "TD3_BC"):
                        track_meta["grad_logs"][algo][str(step)] = _compute_dual_region_critic_gradients(
                            trainer, buf, dg, fa_tot
                        )

            track_meta["parity_max"][algo] = pmax
            dt_a = time.perf_counter() - t_a
            print(f"[TrainDone] {tname:15s} | {algo:6s} | {steps} steps in {dt_a:5.1f}s | parity={pmax:.2e}", flush=True)

        (out_dir / f"train_meta_{tname}.json").write_text(json.dumps(track_meta, indent=2), encoding="utf-8")


def _plot_stage1_figures(summary: dict[str, Any], out_figs: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    out_figs.mkdir(parents=True, exist_ok=True)

    ckpts_run = [int(c) for c in summary["checkpoints"]]
    ckpts_k = [c // 1000 for c in ckpts_run]
    tracks = summary["tracks"]
    colors = {"BC": "#6b7280", "IQL": "#2563eb", "TD3_BC": "#ea580c"}
    markers = {"BC": "o", "IQL": "s", "TD3_BC": "^"}

    # ---------------- Figure 1: Learning Curves + Copycat 2x2 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=160)
    fig.suptitle("V2.5 Stage-1 快验（1-Seed, 30ep, Val-4 闭环）：1+4+5 因果链与 Copycat 拆解", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    for algo in ("BC", "IQL", "TD3_BC"):
        ys = [tracks["rho00_raw160"]["curves"][algo][str(c)]["All_OOB_pct"] for c in ckpts_run]
        ax.plot(ckpts_k, ys, label=f"{algo} (Best={min(ys):.1f}%, Last={ys[-1]:.1f}%)", color=colors[algo], marker=markers[algo], lw=2.2)
    ax.axhline(summary["ref"]["Behav_D_rho00_OOB"], color="k", ls="--", lw=1.2, label=f"Behav D_rho00 ({summary['ref']['Behav_D_rho00_OOB']:.1f}%)")
    ax.axhline(summary["ref"]["Causal160DSmithIMC_OOB"], color="#16a34a", ls=":", lw=1.5, label=f"160D SmithIMC ({summary['ref']['Causal160DSmithIMC_OOB']:.1f}%)")
    ax.set_title("(A) 同源无混杂对照 D_rho00 (160D)", fontweight="bold")
    ax.set_xlabel("梯度步数 (×1000)")
    ax.set_ylabel("Val-4 120h 越界率 OOB% (越低越好)")
    ax.set_ylim(0, 65)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[0, 1]
    for algo in ("BC", "IQL", "TD3_BC"):
        ys = [tracks["rho10_raw160"]["curves"][algo][str(c)]["All_OOB_pct"] for c in ckpts_run]
        ax.plot(ckpts_k, ys, label=f"{algo} (Best={min(ys):.1f}%, Last={ys[-1]:.1f}%)", color=colors[algo], marker=markers[algo], lw=2.2)
    ax.axhline(summary["ref"]["Behav_D_rho10_OOB"], color="k", ls="--", lw=1.2, label=f"Behav D_rho10 ({summary['ref']['Behav_D_rho10_OOB']:.1f}%)")
    ax.axhline(summary["ref"]["Causal160DSmithIMC_OOB"], color="#16a34a", ls=":", lw=1.5, label=f"160D SmithIMC ({summary['ref']['Causal160DSmithIMC_OOB']:.1f}%)")
    ax.set_title("(B) 强混杂主基准 D_rho10 (160D)", fontweight="bold")
    ax.set_xlabel("梯度步数 (×1000)")
    ax.set_ylabel("Val-4 120h 越界率 OOB%")
    ax.set_ylim(0, 65)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[1, 0]
    for algo in ("IQL", "TD3_BC"):
        y_ut = [tracks["rho10_plus_ut"]["curves"][algo][str(c)]["All_OOB_pct"] for c in ckpts_run]
        y_10 = [tracks["rho10_raw160"]["curves"][algo][str(c)]["All_OOB_pct"] for c in ckpts_run]
        y_00 = [tracks["rho00_raw160"]["curves"][algo][str(c)]["All_OOB_pct"] for c in ckpts_run]
        ax.plot(ckpts_k, y_ut, color=colors[algo], ls="-", marker=markers[algo], lw=2.4, label=f"{algo} D_rho10+U_t (Best={min(y_ut):.1f}%)")
        ax.plot(ckpts_k, y_00, color=colors[algo], ls="--", alpha=0.75, lw=1.8, label=f"{algo} D_rho00 160D (Best={min(y_00):.1f}%)")
        ax.plot(ckpts_k, y_10, color=colors[algo], ls=":", alpha=0.85, lw=2.0, label=f"{algo} D_rho10 160D (Best={min(y_10):.1f}%)")
    ax.set_title("(C) 同样本信息上界 D_rho10+U_t vs D_rho00 vs D_rho10", fontweight="bold")
    ax.set_xlabel("梯度步数 (×1000)")
    ax.set_ylabel("Val-4 120h 越界率 OOB%")
    ax.set_ylim(0, 55)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1, 1]
    algos_bar = ["BC", "IQL", "TD3_BC"]
    x = np.arange(len(algos_bar))
    w = 0.16
    bar_specs = [
        ("D_rho00 (160D)", "rho00_raw160", "#2563eb"),
        ("D_rho10 (160D)", "rho10_raw160", "#dc2626"),
        ("D_rho00 (MaskAct)", "rho00_mask_act", "#93c5fd"),
        ("D_rho10 (MaskAct)", "rho10_mask_act", "#fca5a5"),
        ("D_rho10 (+U_t)", "rho10_plus_ut", "#16a34a"),
    ]
    for bi, (lbl, tkey, col) in enumerate(bar_specs):
        vals = [tracks[tkey]["summary"][a]["Best_OOB_pct"] if a in tracks[tkey]["summary"] else 0.0 for a in algos_bar]
        bars = ax.bar(x + (bi - 2) * w, vals, width=w, label=lbl, color=col, edgecolor="black", linewidth=0.5)
        for rect, v in zip(bars, vals):
            if v > 0.0:
                ax.text(rect.get_x() + rect.get_width() / 2.0, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(algos_bar, fontsize=10, fontweight="bold")
    ax.set_ylabel("Best@ckpt Val-4 OOB% (越低越好)")
    ax.set_title("(D) Best@ckpt 总对比与 Copycat 2×2 归因拆解", fontweight="bold")
    ax.set_ylim(0, 55)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_figs / "fig_v25_stage1_learning_curves.png", dpi=160)
    plt.close(fig)

    # ---------------- Figure 2: Dual-Region x Dual-Valve Critic Gradient Audit ----------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)
    fig.suptitle("V2.5 Stage-1 双区 × 双阀 (Fa1 / Fa2 / Fa_tot) Critic 反相梯度审计 (Best@ckpt)", fontsize=14, fontweight="bold")
    zone_specs = [
        ("Z1_Latent_OA", "(A) 区1 盲区潜伏过酸态 (15–90m, 带内, ΔFa*≤-10)\n反相: ∂Q/∂ΔFa > 0"),
        ("Z1_Latent_UA", "(B) 区1 盲区潜伏欠酸态 (15–90m, 带内, ΔFa*≥+10)\n反相: ∂Q/∂ΔFa < 0"),
        ("Z2_OOB_OA", "(C) 区2 已越界过酸态 (2.7≤pH3<3.0)\n反相: ∂Q/∂ΔFa > 0"),
        ("Z2_OOB_UA", "(D) 区2 已越界欠酸态 (3.5<pH3≤3.7)\n反相: ∂Q/∂ΔFa < 0"),
    ]
    g_tracks = [
        ("D_rho00 160D", "rho00_raw160", "#2563eb"),
        ("D_rho10 160D", "rho10_raw160", "#dc2626"),
        ("D_rho10 MaskAct", "rho10_mask_act", "#f59e0b"),
        ("D_rho10 + U_t", "rho10_plus_ut", "#16a34a"),
    ]
    groups = [("IQL", "Fa1"), ("IQL", "Fa2"), ("IQL", "FaTot"), ("TD3_BC", "Fa1"), ("TD3_BC", "Fa2"), ("TD3_BC", "FaTot")]
    gx = np.arange(len(groups))
    gw = 0.19

    for ax, (zkey, ztitle) in zip(axes.flat, zone_specs):
        for ti, (tlbl, tkey, col) in enumerate(g_tracks):
            vals = [float(tracks[tkey]["grad_at_best"].get(a, {}).get(zkey, {}).get(f"wrong_{v}_pct", 0.0)) for a, v in groups]
            bars = ax.bar(gx + (ti - 1.5) * gw, vals, width=gw, label=tlbl, color=col, edgecolor="black", lw=0.4)
            for rect, v in zip(bars, vals):
                ax.text(rect.get_x() + rect.get_width() / 2.0, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8)
        ax.axhline(50.0, color="gray", ls="--", lw=0.9)
        ax.set_xticks(gx)
        ax.set_xticklabels([f"{a}\n{v}" for a, v in groups], fontsize=8.5)
        ax.set_ylabel("反物理梯度占比 %")
        ax.set_ylim(0, 105)
        ax.set_title(ztitle, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7.8, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_figs / "fig_v25_stage1_dual_valve_grad_audit.png", dpi=160)
    plt.close(fig)


def _run_eval_and_plot(*, seed: int, steps: int, latent_scale: float, workers: int) -> None:
    assert "torch" not in sys.modules, "eval-and-plot must stay strictly PyTorch-free!"
    t0 = time.perf_counter()
    out_dir = ROOT_V25 / "results" / "stage1_fastcheck"
    ckpt_dir = out_dir / "checkpoints"
    ckpts_run = tuple(c for c in DEFAULT_CHECKPOINTS if c <= int(steps))
    if int(steps) not in ckpts_run:
        ckpts_run = (*ckpts_run, int(steps))

    payloads: list[tuple[str, int, int, int, float, bool]] = []
    keys_order: list[tuple[str, str, int, int]] = []
    train_metas: dict[str, dict[str, Any]] = {}
    for tname, _, _, algos in ALL_TRACK_DEFS:
        tm_p = out_dir / f"train_meta_{tname}.json"
        train_metas[tname] = json.loads(tm_p.read_text(encoding="utf-8"))
        for algo in algos:
            for step in ckpts_run:
                npz_p = ckpt_dir / tname / f"{algo}_s{seed}_step{step}.npz"
                assert npz_p.exists(), f"Missing checkpoint: {npz_p}"
                for ev_s in VAL_4_OFFICIAL_SEEDS:
                    payloads.append((str(npz_p), int(ev_s), int(seed), int(step), float(latent_scale), False))
                    keys_order.append((tname, algo, int(step), int(ev_s)))

    print(f"[CPU Eval] Running {len(payloads)} Val-4 120h closed-loop rollouts with {workers} zero-Torch workers...", flush=True)
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=mp.get_context("spawn")) as pool:
        res_list = list(pool.map(eval_v25_delta_rl_episode_worker, payloads))

    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for (tname, algo, step, _), rec in zip(keys_order, res_list):
        grouped.setdefault((tname, algo, step), []).append(rec)

    a0_p = ROOT_V25 / "results" / "stage1_a0" / "a0_floor_probe_summary.json"
    a0_j = json.loads(a0_p.read_text(encoding="utf-8")) if a0_p.exists() else {}
    k_key = f"{float(latent_scale):.2f}"
    smith_oob = float(a0_j.get("rows", {}).get(k_key, {}).get("Causal160DSmithIMC", {}).get("All_OOB_pct", 12.76))
    oracle_oob = float(a0_j.get("rows", {}).get(k_key, {}).get("Oracle_2D", {}).get("All_OOB_pct", 0.12))

    sta_p = ROOT_V25 / "results" / "stage1_a" / "stage1_a_report.json"
    sta_j = json.loads(sta_p.read_text(encoding="utf-8")) if sta_p.exists() else {}
    beh0_oob = float(sta_j.get("A3_D_rho00", {}).get("All_OOB_1m_pct", 33.61))
    beh1_oob = float(sta_j.get("A3_D_rho10", {}).get("All_OOB_1m_pct", 14.47))

    summary: dict[str, Any] = {
        "seed": int(seed),
        "steps": int(steps),
        "latent_scale": float(latent_scale),
        "checkpoints": list(ckpts_run),
        "ref": {
            "Oracle_2D_OOB": oracle_oob,
            "Causal160DSmithIMC_OOB": smith_oob,
            "Behav_D_rho00_OOB": beh0_oob,
            "Behav_D_rho10_OOB": beh1_oob,
        },
        "tracks": {},
    }

    csv_rows: list[dict[str, Any]] = []
    grad_csv_rows: list[dict[str, Any]] = []

    for tname, _, fmode, algos in ALL_TRACK_DEFS:
        tm = train_metas[tname]
        summary["tracks"][tname] = {
            "feature_mode": fmode,
            "parity_max": tm["parity_max"],
            "curves": {},
            "summary": {},
            "grad_all_ckpts": tm["grad_logs"],
            "grad_at_best": {},
            "grad_at_last": {},
        }
        for algo in algos:
            summary["tracks"][tname]["curves"][algo] = {}
            best_oob = 999.0
            best_step = ckpts_run[0]
            for step in ckpts_run:
                agg = _aggregate_records(grouped[(tname, algo, step)])
                summary["tracks"][tname]["curves"][algo][str(step)] = agg
                if agg["All_OOB_pct"] < best_oob:
                    best_oob = agg["All_OOB_pct"]
                    best_step = step
            b_agg = summary["tracks"][tname]["curves"][algo][str(best_step)]
            l_agg = summary["tracks"][tname]["curves"][algo][str(ckpts_run[-1])]
            s_entry = {
                "Best_Step": int(best_step),
                "Best_OOB_pct": round(b_agg["All_OOB_pct"], 2),
                "Last_OOB_pct": round(l_agg["All_OOB_pct"], 2),
                "Best_Blind90_OOB": round(b_agg["Blind90_OOB_pct"], 2),
                "Best_Steady_OOB": round(b_agg["Steady_OOB_pct"], 2),
                "Best_C34_OOB": round(b_agg["BoundaryC34_OOB_pct"], 2),
                "Best_C56_OOB": round(b_agg["OrthoC56_OOB_pct"], 2),
                "Best_OAR_below285": round(b_agg["OAR_below285_pct"], 2),
                "Best_Avg_Return": round(b_agg["Avg_Step_Return"], 4),
                "Best_dFa_L1": round(b_agg["Mean_L1_dFa_m3h"], 2),
                "Last_dFa_L1": round(l_agg["Mean_L1_dFa_m3h"], 2),
                "Best_Rev2_Fa1": round(b_agg["Rev2_Fa1_pct"], 2),
                "Best_Rev2_Fa2": round(b_agg["Rev2_Fa2_pct"], 2),
                "Best_Sludge1": round(b_agg["Sludge1_pct"], 2),
            }
            summary["tracks"][tname]["summary"][algo] = s_entry
            csv_rows.append({"Track": tname, "Algo": algo, **s_entry})

            if algo in ("IQL", "TD3_BC"):
                gb = tm["grad_logs"][algo][str(best_step)]
                gl = tm["grad_logs"][algo][str(ckpts_run[-1])]
                summary["tracks"][tname]["grad_at_best"][algo] = gb
                summary["tracks"][tname]["grad_at_last"][algo] = gl
                for ck_lbl, ck_s, gdict in (("Best", best_step, gb), ("Last", ckpts_run[-1], gl)):
                    for zk in ("Z1_Latent_OA", "Z1_Latent_UA", "Z2_OOB_OA", "Z2_OOB_UA"):
                        zd = gdict.get(zk, {})
                        grad_csv_rows.append(
                            {
                                "Track": tname,
                                "Algo": algo,
                                "Ckpt": f"{ck_lbl}@{ck_s//1000}k",
                                "Zone": zk,
                                "N": zd.get("n", 0),
                                "Wrong_Fa1_pct": zd.get("wrong_Fa1_pct", float("nan")),
                                "Wrong_Fa2_pct": zd.get("wrong_Fa2_pct", float("nan")),
                                "Wrong_FaTot_pct": zd.get("wrong_FaTot_pct", float("nan")),
                                "Wrong_Both_pct": zd.get("wrong_Both_pct", float("nan")),
                                "Mean_gTot": zd.get("mean_gtot", float("nan")),
                            }
                        )

    (out_dir / "stage1_fastcheck_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out_dir / "stage1_fastcheck_summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        wr.writeheader()
        wr.writerows(csv_rows)
    with open(out_dir / "stage1_critic_gradient_audit.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(grad_csv_rows[0].keys()))
        wr.writeheader()
        wr.writerows(grad_csv_rows)

    _plot_stage1_figures(summary, ROOT_V25 / "figs")

    elapsed = time.perf_counter() - t0
    print(f"\n================ V2.5 STAGE-1 FASTCHECK SUMMARY (eval={elapsed:.1f}s) ================")
    print(f"{'Track':<15s} | {'Algo':<6s} | {'BestOOB':>7s} | {'@Step':>5s} | {'LastOOB':>7s} | {'Blind90':>7s} | {'Steady':>6s} | {'dFa_B':>5s} | {'dFa_L':>5s} | {'Sludg':>5s}")
    print("-" * 98)
    for row in csv_rows:
        print(
            f"{row['Track']:<15s} | {row['Algo']:<6s} | {row['Best_OOB_pct']:7.2f} | {row['Best_Step']//1000:4d}k | "
            f"{row['Last_OOB_pct']:7.2f} | {row['Best_Blind90_OOB']:7.2f} | {row['Best_Steady_OOB']:6.2f} | "
            f"{row['Best_dFa_L1']:5.2f} | {row['Last_dFa_L1']:5.2f} | {row['Best_Sludge1']:5.2f}"
        )

    print("\n--- Full Learning Curves (All_OOB_pct on Val-4) ---")
    print(f"{'Track:Algo':<22s} " + " ".join(f"{c//1000:5d}k" for c in ckpts_run))
    for tname, _, _, algos in ALL_TRACK_DEFS:
        for algo in algos:
            vals = [summary["tracks"][tname]["curves"][algo][str(c)]["All_OOB_pct"] for c in ckpts_run]
            print(f"{tname + ':' + algo:<22s} " + " ".join(f"{v:6.1f}" for v in vals))

    print("\n--- Dual-Region x Dual-Valve Critic Wrong-Sign Gradient % (Best@ckpt) ---")
    print(f"{'Track':<15s} | {'Algo':<6s} | {'Zone':<12s} | {'Fa1%':>5s} | {'Fa2%':>5s} | {'Tot%':>5s} | {'Both%':>5s} | {'Mean_gTot':>9s}")
    print("-" * 82)
    for gr in grad_csv_rows:
        if gr["Ckpt"].startswith("Best@"):
            print(
                f"{gr['Track']:<15s} | {gr['Algo']:<6s} | {gr['Zone']:<12s} | {gr['Wrong_Fa1_pct']:5.1f} | "
                f"{gr['Wrong_Fa2_pct']:5.1f} | {gr['Wrong_FaTot_pct']:5.1f} | {gr['Wrong_Both_pct']:5.1f} | {gr['Mean_gTot']:+9.5f}"
            )
    print(f"\nSaved tables -> {out_dir}")
    print(f"Saved plots  -> {ROOT_V25 / 'figs'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train-only", "eval-and-plot", "all"], default="all")
    parser.add_argument("--tracks", type=str, default=",".join(t[0] for t in ALL_TRACK_DEFS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=40_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--latent-scale", type=float, default=0.45)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = parser.parse_args()

    t_list = [x.strip() for x in args.tracks.split(",") if x.strip()]
    if args.mode in ("train-only", "all"):
        _run_train_only(
            t_list,
            seed=int(args.seed),
            steps=int(args.steps),
            batch_size=int(args.batch_size),
            latent_scale=float(args.latent_scale),
        )
    if args.mode in ("eval-and-plot", "all"):
        if args.mode == "all":
            # Re-invoke eval-and-plot in a clean PyTorch-free subprocess
            import subprocess
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--mode",
                    "eval-and-plot",
                    "--seed",
                    str(args.seed),
                    "--steps",
                    str(args.steps),
                    "--latent-scale",
                    str(args.latent_scale),
                    "--workers",
                    str(args.workers),
                ],
                check=True,
            )
        else:
            _run_eval_and_plot(
                seed=int(args.seed),
                steps=int(args.steps),
                latent_scale=float(args.latent_scale),
                workers=int(args.workers),
            )


if __name__ == "__main__":
    main()
