"""Node 2 unified runner: M1/M5 3-DOF PID retuning, M0->M5 + A1/A2 ablations, and Fa*(3.25) linearity probe."""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
import copy
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any
import numpy as np
import pandas as pd

from closed_loop_eval import CURVE_EVAL_SEEDS, eval_baseline_worker, summarize_episode_records
from config import AblationStage, LeachBenchmarkConfig, PID_TUNE_SEEDS, make_v2_config
from leach_plant import ZhuyeThreeTankPlant, solve_tank_ph
from offline_interface import SCENARIO_NAMES


def _build_tune_episodes(seeds: tuple[int, ...]) -> list[tuple[str, int]]:
    """Assign tuning seeds 3000..3019 in exact 4:3:2:1 scenario ratio (S3:8, S2:6, S1:4, S4:2)."""
    n = len(seeds)
    s3, s2, s1 = int(round(0.4 * n)), int(round(0.3 * n)), int(round(0.2 * n))
    out: list[tuple[str, int]] = []
    for i, sd in enumerate(seeds):
        if i < s3:
            sc = "S3_multi_ou_drift"
        elif i < s3 + s2:
            sc = "S2_acid_tank_switch"
        elif i < s3 + s2 + s1:
            sc = "S1_stationary_grade"
        else:
            sc = "S4_compound_stress"
        out.append((sc, int(sd)))
    return out


def retune_3dof_pid(
    pool: ProcessPoolExecutor,
    base_cfg: LeachBenchmarkConfig,
    *,
    g_grid: tuple[float, ...],
    ki_grid: tuple[float, ...],
    db_grid: tuple[float, ...],
) -> tuple[LeachBenchmarkConfig, pd.DataFrame]:
    """Two-stage coarse(10 eps)->fine(20 eps) 3-DOF retuning on orthogonal seeds 3000-3019 (using Obs_Return!)."""
    # Zero oracle leakage: tune strictly by maximizing observable return Obs_Return on seeds 3000-3019!
    coarse_eps = _build_tune_episodes(PID_TUNE_SEEDS[:10])
    fine_eps = _build_tune_episodes(PID_TUNE_SEEDS)
    tuned = copy.deepcopy(base_cfg)
    grid_rows: list[dict[str, Any]] = []

    for ctrl_kind, prefix in (("IndustrialPID_5m", "ind"), ("FeedforwardPID_5m", "ff")):
        combos = [(g, ki, db) for g in g_grid for ki in ki_grid for db in db_grid]
        payloads = []
        for g, ki, db in combos:
            c = copy.deepcopy(tuned)
            setattr(c.controller, f"{prefix}_g_fb", float(g))
            setattr(c.controller, f"{prefix}_ki_scale", float(ki))
            setattr(c.controller, f"{prefix}_ctrl_deadband_ph", float(db))
            for sc, sd in coarse_eps:
                payloads.append((c, ctrl_kind, sc, sd, False))

        recs = list(pool.map(eval_baseline_worker, payloads))
        coarse_scores: list[tuple[float, tuple[float, float, float], dict[str, float]]] = []
        n_c = len(coarse_eps)
        for idx, combo in enumerate(combos):
            sub = recs[idx * n_c : (idx + 1) * n_c]
            agg = summarize_episode_records(sub)
            coarse_scores.append((agg["Obs_Return"], combo, agg))

        coarse_scores.sort(key=lambda t: t[0], reverse=True)
        top_combos = [t[1] for t in coarse_scores[:5]]
        if (1.0, 1.0, 0.0) not in top_combos:
            top_combos.append((1.0, 1.0, 0.0))

        f_payloads = []
        for g, ki, db in top_combos:
            c = copy.deepcopy(tuned)
            setattr(c.controller, f"{prefix}_g_fb", float(g))
            setattr(c.controller, f"{prefix}_ki_scale", float(ki))
            setattr(c.controller, f"{prefix}_ctrl_deadband_ph", float(db))
            for sc, sd in fine_eps:
                f_payloads.append((c, ctrl_kind, sc, sd, False))

        f_recs = list(pool.map(eval_baseline_worker, f_payloads))
        n_f = len(fine_eps)
        best_ret = -1e18
        best_combo = (1.0, 1.0, 0.0)
        for idx, (g, ki, db) in enumerate(top_combos):
            sub = f_recs[idx * n_f : (idx + 1) * n_f]
            agg = summarize_episode_records(sub)
            grid_rows.append(
                {
                    "stage": base_cfg.ablation_stage,
                    "controller": ctrl_kind,
                    "g_fb": g,
                    "ki_scale": ki,
                    "ctrl_deadband_ph": db,
                    "Obs_Return_tune20": round(agg["Obs_Return"], 2),
                    "OOB_pct_tune20": round(agg["All_OOB_pct"], 2),
                    "Mean_step_dFa": round(agg["Mean_step_dFa_cmd"], 2),
                }
            )
            if agg["Obs_Return"] > best_ret:
                best_ret = agg["Obs_Return"]
                best_combo = (g, ki, db)

        setattr(tuned.controller, f"{prefix}_g_fb", float(best_combo[0]))
        setattr(tuned.controller, f"{prefix}_ki_scale", float(best_combo[1]))
        setattr(tuned.controller, f"{prefix}_ctrl_deadband_ph", float(best_combo[2]))

    return tuned, pd.DataFrame(grid_rows)


def _solve_fa_star_worker(payload: tuple[LeachBenchmarkConfig, dict[str, Any]]) -> dict[str, Any]:
    cfg, pt = payload
    plant = ZhuyeThreeTankPlant(cfg.plant)
    plant.set_episode_mismatch(pt["vol_mults"], pt["k_kin_mult"])
    u = plant.nominal_inputs()
    u.fsup_m3h, u.fmix_m3h = pt["fsup"], pt["fmix"]
    u.m1_th = pt["alpha_calc"] * pt["m_tot"]
    u.m2_th = (1.0 - pt["alpha_calc"]) * pt["m_tot"]
    u.m3_th = 0.0
    u.cf_gl, u.csup_gl, u.cmix_gl = pt["cf"], pt["csup"], pt["cmix"]
    u.beta_sol, u.temp_c = pt["beta"], pt["temp"]
    u.theta_fast_zno = pt["theta_fast"]
    u.mult_fast = pt["mult_fast"]
    u.mult_slow = pt["mult_slow"]
    u.f_unmeas_m3h = pt["f_unmeas"]

    def _run_h(fa: float, x0: np.ndarray, h_m: int) -> tuple[float, np.ndarray]:
        u.fa1_m3h = pt["alpha_acid"] * fa
        u.fa2_m3h = (1.0 - pt["alpha_acid"]) * fa
        q_fresh, j_feed = plant._tank_feed_fluxes(u)
        vols = plant.eff_volumes_m3
        dt = plant.dt_sub_min
        x = x0.copy()
        q1, q2 = q_fresh[0], q_fresh[0] + q_fresh[1]
        for _ in range(int(h_m * plant.cfg.ode_substeps)):
            x[0] = plant._rk4_tank_substep(x[0], vols[0], 0.0, None, q_fresh[0], j_feed[0], u.temp_c, dt, u.mult_fast, u.mult_slow)
            x[1] = plant._rk4_tank_substep(x[1], vols[1], q1, x[0], q_fresh[1], j_feed[1], u.temp_c, dt, u.mult_fast, u.mult_slow)
            x[2] = plant._rk4_tank_substep(x[2], vols[2], q2, x[1], q_fresh[2], j_feed[2], u.temp_c, dt, u.mult_fast, u.mult_slow)
        phs, _ = solve_tank_ph(x[:, 4], x[:, 7], x[:, 5], u.temp_c, plant.cfg)
        return float(phs[2]), x

    x_init = plant.compute_steady_state(horizon_min=450)
    lo, hi = 40.0, 260.0
    ph_lo, x_lo = _run_h(lo, x_init, 420)
    ph_hi, x_hi = _run_h(hi, x_lo, 420)
    out = dict(pt)
    if not (ph_lo > 3.25 > ph_hi):
        out["fa_star"] = float("nan")
        out["gain"] = float("nan")
        return out
    x_cur = x_hi
    for _ in range(11):
        mid = 0.5 * (lo + hi)
        ph_m, x_cur = _run_h(mid, x_cur, 240)
        if ph_m > 3.25:
            lo = mid
        else:
            hi = mid
    fa_star = 0.5 * (lo + hi)
    ph_a, x_cur = _run_h(fa_star - 2.5, x_cur, 240)
    ph_b, _ = _run_h(fa_star + 2.5, x_cur, 240)
    out["fa_star"] = fa_star
    out["gain"] = abs(ph_b - ph_a) / 5.0
    return out


def _loo_r2_rmse(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    X1 = np.column_stack([np.ones(len(y)), X])
    preds = np.empty_like(y)
    for i in range(len(y)):
        m = np.ones(len(y), dtype=bool)
        m[i] = False
        w, *_ = np.linalg.lstsq(X1[m], y[m], rcond=None)
        preds[i] = X1[i] @ w
    r2 = 1.0 - float(np.sum((y - preds) ** 2) / np.sum((y - y.mean()) ** 2))
    rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
    return r2, rmse


def run_structure_probe(pool: ProcessPoolExecutor, cfg: LeachBenchmarkConfig, label: str, n_pts: int = 48) -> dict[str, Any]:
    rng = np.random.default_rng(202605)
    dc, pc, ic = cfg.disturbance, cfg.plant, cfg.instrument
    pts = []
    for _ in range(n_pts):
        b_bias = rng.uniform(*ic.belt_bias_bounds)
        pts.append(
            {
                "m_tot": rng.uniform(*dc.m_tot_bounds_th),
                "alpha_calc": rng.uniform(*dc.alpha_calc_bounds),
                "fsup": rng.uniform(*dc.fsup_bounds_m3h),
                "fmix": rng.uniform(*dc.fmix_bounds_m3h),
                "alpha_acid": rng.uniform(*dc.alpha_acid_bounds),
                "cf": rng.uniform(*dc.cf_bounds_gl),
                "csup": rng.uniform(*dc.csup_bounds_gl),
                "cmix": rng.uniform(*dc.cmix_bounds_gl),
                "beta": rng.uniform(*dc.beta_sol_bounds),
                "temp": rng.uniform(*dc.temp_bounds_c),
                "theta_fast": rng.uniform(*dc.theta_fast_batch_bounds) if dc.enable_v2_mineralogy_jumps else pc.theta_fast_zno,
                "mult_fast": rng.uniform(*dc.mult_fast_batch_bounds) if dc.enable_v2_mineralogy_jumps else 1.0,
                "mult_slow": rng.uniform(*dc.mult_slow_batch_bounds) if dc.enable_v2_mineralogy_jumps else 1.0,
                "f_unmeas": rng.uniform(*dc.f_unmeas_bounds_m3h) if dc.enable_v2_unmeasured_water else 0.0,
                "vol_mults": tuple(float(rng.uniform(*dc.vessel_vol_mult_bounds)) for _ in range(3)) if dc.enable_v2_vessel_mismatch else (1.0, 1.0, 1.0),
                "k_kin_mult": float(rng.uniform(*dc.kinetic_prefactor_mult_bounds)) if dc.enable_v2_vessel_mismatch else 1.0,
                "belt_bias": float(b_bias),
            }
        )
    recs = [r for r in pool.map(_solve_fa_star_worker, [(cfg, p) for p in pts]) if np.isfinite(r["fa_star"])]
    y = np.array([r["fa_star"] for r in recs])
    g = np.array([r["gain"] for r in recs])
    m1_m = np.array([r["alpha_calc"] * r["m_tot"] * (1.0 + r["belt_bias"]) for r in recs])
    m2_m = np.array([(1.0 - r["alpha_calc"]) * r["m_tot"] * (1.0 + r["belt_bias"]) for r in recs])
    fsup = np.array([r["fsup"] for r in recs])
    fmix = np.array([r["fmix"] for r in recs])
    X_meas = np.column_stack([m1_m, m2_m, fsup, fmix])
    X_hid = np.column_stack(
        [
            [r["cf"] for r in recs],
            [r["csup"] for r in recs],
            [r["cmix"] for r in recs],
            [r["beta"] for r in recs],
            [r["theta_fast"] for r in recs],
            [r["mult_slow"] for r in recs],
            [r["f_unmeas"] for r in recs],
            [np.mean(r["vol_mults"]) for r in recs],
            [r["k_kin_mult"] for r in recs],
            [r["belt_bias"] for r in recs],
        ]
    )
    # Drop zero-variance hidden columns in M0/M1/M2
    keep = np.std(X_hid, axis=0) > 1e-9
    X_all = np.column_stack([X_meas, X_hid[:, keep]])
    r2_m, rmse_m = _loo_r2_rmse(X_meas, y)
    r2_all, rmse_all = _loo_r2_rmse(X_all, y)
    return {
        "stage_label": label,
        "valid_n": len(y),
        "Fa_star_min": round(float(y.min()), 1),
        "Fa_star_max": round(float(y.max()), 1),
        "Fa_star_std": round(float(y.std()), 2),
        "MeasOnly_Linear_R2": round(r2_m, 4),
        "MeasOnly_RMSE_m3h": round(rmse_m, 2),
        "Hidden_Unexplained_Pct": round(100.0 * max(0.0, 1.0 - r2_m), 1),
        "AllVars_Linear_R2": round(r2_all, 4),
        "AllVars_Linear_RMSE_m3h": round(rmse_all, 2),
        "Gain_ratio_max_min": round(float(g.max() / max(1e-6, g.min())), 2),
        "BandHalfWidth_median_m3h": round(float(np.median(0.25 / np.maximum(g, 1e-5))), 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    res_dir = Path(__file__).resolve().parent / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context("spawn")) as pool:
        print("[1/3] Retuning 3-DOF PID on M1 and M5 (orthogonal seeds 3000-3019)...", flush=True)
        cfg_m1_raw = make_v2_config("M1")
        cfg_m1_tuned, df_tune_m1 = retune_3dof_pid(
            pool, cfg_m1_raw, g_grid=(0.85, 1.00, 1.15), ki_grid=(0.85, 1.00, 1.15), db_grid=(0.00, 0.02)
        )
        cfg_m5_raw = make_v2_config("M5")
        cfg_m5_tuned, df_tune_m5 = retune_3dof_pid(
            pool, cfg_m5_raw, g_grid=(0.55, 0.75, 0.95, 1.10), ki_grid=(0.65, 0.90, 1.15), db_grid=(0.00, 0.025, 0.045)
        )
        df_tune = pd.concat([df_tune_m1, df_tune_m5], ignore_index=True)
        df_tune.to_csv(res_dir / "node2_pid_3dof_retuning.csv", index=False)

        # Lock M1 PID parameters across M1..M5_oldPID to prevent PID-jump confounding
        m1_cc = cfg_m1_tuned.controller

        def _with_m1_pid(c: LeachBenchmarkConfig) -> LeachBenchmarkConfig:
            out = copy.deepcopy(c)
            out.controller.ind_g_fb = m1_cc.ind_g_fb
            out.controller.ind_ki_scale = m1_cc.ind_ki_scale
            out.controller.ind_ctrl_deadband_ph = m1_cc.ind_ctrl_deadband_ph
            out.controller.ff_g_fb = m1_cc.ff_g_fb
            out.controller.ff_ki_scale = m1_cc.ff_ki_scale
            out.controller.ff_ctrl_deadband_ph = m1_cc.ff_ctrl_deadband_ph
            return out

        ablation_configs: list[tuple[str, LeachBenchmarkConfig]] = [
            ("M0_V1_orig", make_v2_config("M0")),
            ("M1_V1.1_kinetics", cfg_m1_tuned),
            ("M2_A1_grade_only", _with_m1_pid(make_v2_config("M2", a1_grade_only=True))),
            ("M2_grade_mineralogy", _with_m1_pid(make_v2_config("M2", a1_grade_only=False))),
            ("M3_vessel_unmeas", _with_m1_pid(make_v2_config("M3"))),
            ("M4_A2_stiction_0.0", _with_m1_pid(make_v2_config("M4", a2_stiction_m3h=0.0))),
            ("M4_stiction_1.2pct", _with_m1_pid(make_v2_config("M4", a2_stiction_m3h=2.0))),
            ("M4_A2_stiction_2.0pct", _with_m1_pid(make_v2_config("M4", a2_stiction_m3h=3.4))),
            ("M5_fullV2_oldPID", _with_m1_pid(make_v2_config("M5"))),
            ("M5_fullV2_retunedPID", cfg_m5_tuned),
        ]

        ablation_seeds = (*CURVE_EVAL_SEEDS, *PID_TUNE_SEEDS[:7])  # 10 paired CRN seeds x S1-S4 = 40 episodes
        print(f"[2/3] Running paired-CRN M0->M5 + A1/A2 ablations on {len(ablation_seeds)} seeds x S1-S4 (40 eps/ctrl)...", flush=True)
        ctrls = [
            "OracleFFPID_5m",
            "ConstantFlow_5m",
            "PureFeedforward_5m",
            "Manual_5m",
            "IndustrialPID_5m",
            "FeedforwardPID_5m",
            "FeedforwardPID_1m",
        ]
        abl_rows: list[dict[str, Any]] = []
        for stage_name, st_cfg in ablation_configs:
            payloads = [
                (st_cfg, ck, sc, sd, False)
                for ck in ctrls
                for sc in SCENARIO_NAMES
                for sd in ablation_seeds
            ]
            recs = list(pool.map(eval_baseline_worker, payloads))
            row: dict[str, Any] = {"stage": stage_name}
            for ck in ctrls:
                sub = [r for r in recs if r["controller"] == ck]
                agg = summarize_episode_records(sub)
                short = (
                    ck.replace("_5m", "")
                    .replace("OracleFFPID", "Oracle")
                    .replace("FeedforwardPID", "FFPID")
                    .replace("IndustrialPID", "IndPID")
                    .replace("PureFeedforward", "PureFF")
                    .replace("ConstantFlow", "Const")
                )
                row[f"{short}_W4321_OOB"] = round(agg["Weighted4321_OOB_pct"], 2)
                row[f"{short}_Return"] = round(agg["Obs_Return"], 1)
                if ck == "FeedforwardPID_5m":
                    row["FFPID_S1"] = round(agg["S1_OOB_pct"], 2)
                    row["FFPID_S2"] = round(agg["S2_OOB_pct"], 2)
                    row["FFPID_S3"] = round(agg["S3_OOB_pct"], 2)
                    row["FFPID_S4"] = round(agg["S4_OOB_pct"], 2)
                    row["FFPID_dFa"] = round(agg["Mean_step_dFa_cmd"], 2)
            abl_rows.append(row)

        df_abl = pd.DataFrame(abl_rows)
        df_abl.to_csv(res_dir / "node2_modular_ablation.csv", index=False)

        # Verify S5_ood_combined controllability (OracleFFPID_5m vs FeedforwardPID_5m across 5001-5010)
        s5_recs = list(
            pool.map(
                eval_baseline_worker,
                [(cfg_m5_tuned, ck, "S5_ood_combined", sd, False) for ck in ("OracleFFPID_5m", "Manual_5m", "IndustrialPID_5m", "FeedforwardPID_5m") for sd in range(5001, 5011)],
            )
        )
        s5_oracle = summarize_episode_records([r for r in s5_recs if r["controller"] == "OracleFFPID_5m"])
        s5_ffpid = summarize_episode_records([r for r in s5_recs if r["controller"] == "FeedforwardPID_5m"])
        s5_ind = summarize_episode_records([r for r in s5_recs if r["controller"] == "IndustrialPID_5m"])
        s5_man = summarize_episode_records([r for r in s5_recs if r["controller"] == "Manual_5m"])

        print("[3/3] Running Fa*(3.25) white-box linearity & variance decomposition...", flush=True)
        struct_rows = [
            run_structure_probe(pool, make_v2_config("M0"), "M0_V1_orig"),
            run_structure_probe(pool, cfg_m1_tuned, "M1_V1.1_kinetics"),
            run_structure_probe(pool, make_v2_config("M2", a1_grade_only=True), "M2_A1_grade_only"),
            run_structure_probe(pool, make_v2_config("M2", a1_grade_only=False), "M2_grade_mineralogy"),
            run_structure_probe(pool, cfg_m5_tuned, "M5_fullV2"),
        ]
        df_struct = pd.DataFrame(struct_rows)
        df_struct.to_csv(res_dir / "node2_structure_decomposition.csv", index=False)

    mc1 = cfg_m1_tuned.controller
    mc5 = cfg_m5_tuned.controller
    summary_lines = [
        f"=== Node 2 Paired-CRN Diagnostics Complete ({time.perf_counter() - t0:.1f}s) ===",
        f"M1 Retuned PID: Ind(g={mc1.ind_g_fb}, ki={mc1.ind_ki_scale}, db={mc1.ind_ctrl_deadband_ph}) | FF(g={mc1.ff_g_fb}, ki={mc1.ff_ki_scale}, db={mc1.ff_ctrl_deadband_ph})",
        f"M5 Retuned PID: Ind(g={mc5.ind_g_fb}, ki={mc5.ind_ki_scale}, db={mc5.ind_ctrl_deadband_ph}) | FF(g={mc5.ff_g_fb}, ki={mc5.ff_ki_scale}, db={mc5.ff_ctrl_deadband_ph})",
        f"S5 OOD Controllability Audit (Seeds 5001-5010): Oracle_OOB={s5_oracle['All_OOB_pct']:.2f}% (Sat={s5_oracle['Sat_pct']:.2f}%) | FFPID_OOB={s5_ffpid['All_OOB_pct']:.2f}% | IndPID_OOB={s5_ind['All_OOB_pct']:.2f}% | Manual_OOB={s5_man['All_OOB_pct']:.2f}%",
        "\n--- Paired-CRN Modular Ablation Table (10 Seeds x S1-S4 = 40 eps/ctrl, W4321 OOB %) ---",
        df_abl.to_string(index=False),
        "\n--- Steady-State Fa*(3.25) Linearity & Variance Decomposition ---",
        df_struct.to_string(index=False),
    ]
    txt = "\n".join(summary_lines) + "\n"
    (res_dir / "node2_ablation_report.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
