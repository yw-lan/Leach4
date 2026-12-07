"""Node 2 pilot RL & linear-vs-MLP probe on full V2 (M5) with retuned PID behavior shifts.

Collects a 40-episode (23,040-step, exact 4:3:2:1, 6x8h shift rotation) pilot dataset on full V2,
trains/evaluates Closed-form Ridge Linear-BC, SGD Linear-BC, MLP-BC, Linear-TD3+BC, MLP-TD3+BC,
Lagrange-CQL, and Fixed-CQL across dense checkpoints, and measures Corr(Obs_Return, True OOB%).
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

from concurrent.futures import ProcessPoolExecutor
import copy
import multiprocessing as mp
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any
import numpy as np
import pandas as pd

from closed_loop_eval import (
    CURVE_EVAL_SEEDS,
    eval_baseline_worker,
    eval_numpy_policy_episode_worker,
    summarize_episode_records,
)
from collect_dataset import build_v2_collection_schedule, collect_dataset_in_memory
from config import FINAL_OOD_TEST_SEEDS, make_v2_config
from offline_interface import SCENARIO_NAMES, StateNormalizer, TorchReplayBuffer


def load_retuned_m5_cfg(res_dir: Path):
    cfg = make_v2_config("M5")
    tune_csv = res_dir / "node2_pid_3dof_retuning.csv"
    if tune_csv.exists():
        df = pd.read_csv(tune_csv)
        df5 = df[df["stage"] == "M5"]
        for ctrl_k, pref in (("IndustrialPID_5m", "ind"), ("FeedforwardPID_5m", "ff")):
            sub = df5[df5["controller"] == ctrl_k].sort_values("Obs_Return_tune20", ascending=False)
            if not sub.empty:
                top = sub.iloc[0]
                setattr(cfg.controller, f"{pref}_g_fb", float(top["g_fb"]))
                setattr(cfg.controller, f"{pref}_ki_scale", float(top["ki_scale"]))
                setattr(cfg.controller, f"{pref}_ctrl_deadband_ph", float(top["ctrl_deadband_ph"]))
    return cfg


def main() -> None:
    import torch
    from corl_algorithms import build_trainer
    from corl_algorithms.linear_bc import fit_closed_form_ridge_bc

    torch.set_num_threads(4)
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="zhuye_v2_pilot_"))

    cfg = load_retuned_m5_cfg(res_dir)
    tasks = build_v2_collection_schedule(scale_factor=5)  # 40 independent seeds x 48h = 23,040 steps
    print(f"[Pilot 1/3] Collecting 40-ep V2 shift-mixed pilot dataset ({len(tasks)*576:,} steps)...", flush=True)
    ds, diag_ds, ep_sums = collect_dataset_in_memory(cfg, tasks, max_workers=12)
    norm = StateNormalizer.fit(ds["observations"])
    replay = TorchReplayBuffer(ds, norm, device="cuda:0")

    all_ep_records: list[dict[str, Any]] = []
    pilot_rows: list[dict[str, Any]] = []
    eval_steps = (500, 1000, 2000, 5000, 10000, 20000)

    try:
        with ProcessPoolExecutor(max_workers=10, mp_context=mp.get_context("spawn")) as pool:
            # 1. Traditional retuned baselines on validation (2001-2003 x S1-S4) & OOD S5 (5001-5005)
            for ck in ("Manual_5m", "IndustrialPID_5m", "FeedforwardPID_5m", "FeedforwardPID_1m"):
                recs_id = list(
                    pool.map(eval_baseline_worker, [(cfg, ck, sc, sd, False) for sc in SCENARIO_NAMES for sd in CURVE_EVAL_SEEDS])
                )
                recs_ood = list(
                    pool.map(eval_baseline_worker, [(cfg, ck, "S5_ood_combined", sd, False) for sd in FINAL_OOD_TEST_SEEDS[:5]])
                )
                all_ep_records.extend(recs_id)
                agg_id = summarize_episode_records(recs_id)
                agg_ood = summarize_episode_records(recs_ood)
                pilot_rows.append(
                    {
                        "method": ck,
                        "step": 0,
                        "W4321_OOB_pct": round(agg_id["Weighted4321_OOB_pct"], 2),
                        "S1_OOB": round(agg_id["S1_OOB_pct"], 2),
                        "S2_OOB": round(agg_id["S2_OOB_pct"], 2),
                        "S3_OOB": round(agg_id["S3_OOB_pct"], 2),
                        "S4_OOB": round(agg_id["S4_OOB_pct"], 2),
                        "S5_OOD_OOB": round(agg_ood["All_OOB_pct"], 2),
                        "Obs_Return": round(agg_id["Obs_Return"], 1),
                        "Mean_dFa": round(agg_id["Mean_step_dFa_cmd"], 2),
                    }
                )

            # 2. Closed-form Ridge Linear-BC
            pol_ridge = fit_closed_form_ridge_bc(ds["observations"], ds["actions"], norm, ridge_lambda=10.0)
            p_ridge = pol_ridge.save_npz(tmp_dir / "ridge_lbc.npz")
            r_id = list(
                pool.map(eval_numpy_policy_episode_worker, [(str(p_ridge), cfg, sc, sd, 0, False) for sc in SCENARIO_NAMES for sd in CURVE_EVAL_SEEDS])
            )
            r_ood = list(
                pool.map(eval_numpy_policy_episode_worker, [(str(p_ridge), cfg, "S5_ood_combined", sd, 0, False) for sd in FINAL_OOD_TEST_SEEDS[:5]])
            )
            all_ep_records.extend(r_id)
            a_id, a_ood = summarize_episode_records(r_id), summarize_episode_records(r_ood)
            pilot_rows.append(
                {
                    "method": "Linear_BC_Ridge",
                    "step": 0,
                    "W4321_OOB_pct": round(a_id["Weighted4321_OOB_pct"], 2),
                    "S1_OOB": round(a_id["S1_OOB_pct"], 2),
                    "S2_OOB": round(a_id["S2_OOB_pct"], 2),
                    "S3_OOB": round(a_id["S3_OOB_pct"], 2),
                    "S4_OOB": round(a_id["S4_OOB_pct"], 2),
                    "S5_OOD_OOB": round(a_ood["All_OOB_pct"], 2),
                    "Obs_Return": round(a_id["Obs_Return"], 1),
                    "Mean_dFa": round(a_id["Mean_step_dFa_cmd"], 2),
                }
            )

            # 3. Pilot end-to-end training (seed 0, 20k steps) for Linear vs MLP & Lagrange vs Fixed CQL
            pilot_algos = ("LINEAR_BC", "BC", "LINEAR_TD3_BC", "TD3_BC", "CQL", "CQL_FIXED")
            for algo in pilot_algos:
                tr = build_trainer(algo, seeds=(0,), normalizer=norm, device="cuda:0", max_steps=20_000)
                gen = torch.Generator(device="cuda:0").manual_seed(9001)
                last_m: dict[str, float] = {}
                for st in range(1, 20_001):
                    last_m = tr.train_step(replay.sample_multi_seed(1, 256, generator=gen))
                    if st in eval_steps:
                        p_np = tr.export_numpy_policy(0).save_npz(tmp_dir / f"{algo}_{st}.npz")
                        recs_s = list(
                            pool.map(
                                eval_numpy_policy_episode_worker,
                                [(str(p_np), cfg, sc, sd, 0, False) for sc in SCENARIO_NAMES for sd in CURVE_EVAL_SEEDS],
                            )
                        )
                        recs_s5 = list(
                            pool.map(
                                eval_numpy_policy_episode_worker,
                                [(str(p_np), cfg, "S5_ood_combined", sd, 0, False) for sd in FINAL_OOD_TEST_SEEDS[:5]],
                            )
                        )
                        all_ep_records.extend(recs_s)
                        ag_s = summarize_episode_records(recs_s)
                        ag_s5 = summarize_episode_records(recs_s5)
                        pilot_rows.append(
                            {
                                "method": algo,
                                "step": st,
                                "W4321_OOB_pct": round(ag_s["Weighted4321_OOB_pct"], 2),
                                "S1_OOB": round(ag_s["S1_OOB_pct"], 2),
                                "S2_OOB": round(ag_s["S2_OOB_pct"], 2),
                                "S3_OOB": round(ag_s["S3_OOB_pct"], 2),
                                "S4_OOB": round(ag_s["S4_OOB_pct"], 2),
                                "S5_OOD_OOB": round(ag_s5["All_OOB_pct"], 2),
                                "Obs_Return": round(ag_s["Obs_Return"], 1),
                                "Mean_dFa": round(ag_s["Mean_step_dFa_cmd"], 2),
                                "q_mean": round(last_m.get("q_mean", float("nan")), 2),
                                "cql_alpha_eff": round(last_m.get("cql_alpha_eff", float("nan")), 4),
                            }
                        )
                        print(
                            f"  [{algo:13s} @ {st:5d}] W4321_OOB={ag_s['Weighted4321_OOB_pct']:5.2f}% | "
                            f"S5_OOD={ag_s5['All_OOB_pct']:5.2f}% | Return={ag_s['Obs_Return']:6.1f} | "
                            f"q_mean={last_m.get('q_mean', 0.0):6.2f}",
                            flush=True,
                        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    df_pilot = pd.DataFrame(pilot_rows)
    df_pilot.to_csv(res_dir / "node2_pilot_rl_curves.csv", index=False)

    # Check episode-level & model-level correlation between Obs_Return and True OOB_pct under V2 fouling/HOLD
    ep_rets = np.array([r["Obs_Return"] for r in all_ep_records], dtype=np.float64)
    ep_oobs = np.array([r["OOB_pct"] for r in all_ep_records], dtype=np.float64)
    corr_ep = float(np.corrcoef(ep_rets, ep_oobs)[0, 1])
    corr_mod = float(np.corrcoef(df_pilot["Obs_Return"].to_numpy(), df_pilot["W4321_OOB_pct"].to_numpy())[0, 1])

    ds_oob = float(np.mean([e["OOB_pct"] for e in ep_sums]))
    init_phs = [e["Init_pH3_true"] for e in ep_sums]
    rep = [
        f"=== Node 2 Pilot RL & Selection Audit ({time.perf_counter() - t0:.1f}s) ===",
        f"Pilot 40-ep V2 dataset: mean OOB = {ds_oob:.2f}% | t=0 pH3_true range = [{min(init_phs):.3f}, {max(init_phs):.3f}] (std={np.std(init_phs):.3f})",
        f"Zero-Leakage Selection Alignment: Corr(Obs_Return, True_OOB) = {corr_ep:.4f} (episode-level, n={len(ep_rets)}), {corr_mod:.4f} (model-level, n={len(df_pilot)})",
        "",
        df_pilot.to_string(index=False),
        "",
    ]
    txt = "\n".join(rep)
    (res_dir / "node2_pilot_rl_report.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
