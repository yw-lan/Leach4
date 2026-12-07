"""Module 1 + A2 (Stage M6) diagnostics: 3-DOF PID retuning, paired-CRN M5 vs M6 audit, and nonlinearity check."""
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
import numpy as np
import pandas as pd

from closed_loop_eval import CURVE_EVAL_SEEDS, eval_baseline_worker, summarize_episode_records
from config import LeachBenchmarkConfig, PID_TUNE_SEEDS, make_v2_config
from leach_plant import ZhuyeThreeTankPlant, solve_tank_ph
from offline_interface import SCENARIO_NAMES
from run_node2_diagnostics import _loo_r2_rmse, retune_3dof_pid


def _solve_m6_point_worker(payload: tuple[LeachBenchmarkConfig, dict]) -> dict:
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
    u.mult_fast, u.mult_slow = pt["mult_fast"], pt["mult_slow"]
    u.f_unmeas_m3h = pt["f_unmeas"]
    u.fe3_sup_gl = pt["fe3_sup"]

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

    x_init = plant.compute_steady_state(horizon_min=420)
    out = dict(pt)
    targets = {}
    for target_ph in (3.50, 3.25, 3.00):
        lo, hi = 45.0, 255.0
        ph_lo, x_lo = _run_h(lo, x_init, 320)
        ph_hi, x_hi = _run_h(hi, x_lo, 320)
        if not (ph_lo > target_ph > ph_hi):
            targets[target_ph] = float("nan")
            continue
        x_cur = x_hi
        for _ in range(11):
            mid = 0.5 * (lo + hi)
            ph_m, x_cur = _run_h(mid, x_cur, 200)
            if ph_m > target_ph:
                lo = mid
            else:
                hi = mid
        targets[target_ph] = 0.5 * (lo + hi)

    out["fa_350"] = targets[3.50]
    out["fa_325"] = targets[3.25]
    out["fa_300"] = targets[3.00]
    if np.isfinite(out["fa_325"]):
        fa_s = out["fa_325"]
        ph_hi_s, x_c = _run_h(fa_s - 12.0, x_init, 240)
        ph_mid1, x_c = _run_h(fa_s - 3.0, x_c, 200)
        ph_mid2, x_c = _run_h(fa_s + 3.0, x_c, 200)
        ph_lo_s, _ = _run_h(fa_s + 12.0, x_c, 200)
        g_upper = abs(ph_hi_s - ph_mid1) / 9.0
        g_lower = abs(ph_mid2 - ph_lo_s) / 9.0
        out["local_gain_325"] = abs(ph_mid1 - ph_mid2) / 6.0
        out["inband_gain_asym_ratio"] = max(g_lower, g_upper) / max(1e-6, min(g_lower, g_upper))
    else:
        out["local_gain_325"] = float("nan")
        out["inband_gain_asym_ratio"] = float("nan")
    return out


def probe_m5_vs_m6_structure(pool: ProcessPoolExecutor, cfg: LeachBenchmarkConfig, label: str, n_pts: int = 48) -> dict:
    rng = np.random.default_rng(202609)
    dc, pc, ic = cfg.disturbance, cfg.plant, cfg.instrument
    pts = []
    for _ in range(n_pts):
        csup_v = rng.uniform(*dc.csup_bounds_gl)
        fe_v = (
            float(np.clip(pc.fe3_sup_gl + dc.fe3_sup_csup_slope * (csup_v - pc.csup_nom_gl) + rng.uniform(-0.6, 0.6), *dc.fe3_sup_bounds_gl))
            if dc.enable_v2_fe_sup_coupling
            else pc.fe3_sup_gl
        )
        pts.append(
            {
                "m_tot": rng.uniform(*dc.m_tot_bounds_th),
                "alpha_calc": rng.uniform(*dc.alpha_calc_bounds),
                "fsup": rng.uniform(*dc.fsup_bounds_m3h),
                "fmix": rng.uniform(*dc.fmix_bounds_m3h),
                "alpha_acid": rng.uniform(*dc.alpha_acid_bounds),
                "cf": rng.uniform(*dc.cf_bounds_gl),
                "csup": csup_v,
                "fe3_sup": fe_v,
                "cmix": rng.uniform(*dc.cmix_bounds_gl),
                "beta": rng.uniform(*dc.beta_sol_bounds),
                "temp": rng.uniform(*dc.temp_bounds_c),
                "theta_fast": rng.uniform(*dc.theta_fast_batch_bounds),
                "mult_fast": rng.uniform(*dc.mult_fast_batch_bounds),
                "mult_slow": rng.uniform(*dc.mult_slow_batch_bounds),
                "f_unmeas": rng.uniform(*dc.f_unmeas_bounds_m3h),
                "vol_mults": tuple(float(rng.uniform(*dc.vessel_vol_mult_bounds)) for _ in range(3)),
                "k_kin_mult": float(rng.uniform(*dc.kinetic_prefactor_mult_bounds)),
                "belt_bias": float(rng.uniform(*ic.belt_bias_bounds)),
            }
        )
    recs = [r for r in pool.map(_solve_m6_point_worker, [(cfg, p) for p in pts]) if np.isfinite(r["fa_325"])]
    y = np.array([r["fa_325"] for r in recs])
    bw = np.array([r["fa_300"] - r["fa_350"] for r in recs if np.isfinite(r["fa_300"]) and np.isfinite(r["fa_350"])])
    g325 = np.array([r["local_gain_325"] for r in recs])
    asym = np.array([r["inband_gain_asym_ratio"] for r in recs])
    X_meas = np.column_stack(
        [
            [r["alpha_calc"] * r["m_tot"] * (1.0 + r["belt_bias"]) for r in recs],
            [(1.0 - r["alpha_calc"]) * r["m_tot"] * (1.0 + r["belt_bias"]) for r in recs],
            [r["fsup"] for r in recs],
            [r["fmix"] for r in recs],
        ]
    )
    X_hid = np.column_stack(
        [
            [r["cf"] for r in recs],
            [r["csup"] for r in recs],
            [r["fe3_sup"] for r in recs],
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
    keep = np.std(X_hid, axis=0) > 1e-9
    X_all = np.column_stack([X_meas, X_hid[:, keep]])
    r2_m, rmse_m = _loo_r2_rmse(X_meas, y)
    r2_all, rmse_all = _loo_r2_rmse(X_all, y)
    return {
        "stage": label,
        "valid_n": len(y),
        "Fa325_min": round(float(y.min()), 1),
        "Fa325_max": round(float(y.max()), 1),
        "BandWidth_30_35_median_m3h": round(float(np.median(bw)), 2),
        "InBand_SlopeAsym_median": round(float(np.median(asym)), 2),
        "CrossRegime_GainRatio": round(float(g325.max() / max(1e-6, g325.min())), 2),
        "MeasOnly_R2": round(r2_m, 4),
        "AllVars_R2": round(r2_all, 4),
        "AllVars_RMSE_m3h": round(rmse_all, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    res_dir = Path(__file__).resolve().parent / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context("spawn")) as pool:
        print("[1/3] Retuning 3-DOF PID on M6 (Module 1 + A2, seeds 3000-3019, zero leakage)...", flush=True)
        cfg_m6_raw = make_v2_config("M6")
        cfg_m6_tuned, df_tune = retune_3dof_pid(
            pool,
            cfg_m6_raw,
            g_grid=(1.10, 1.50, 1.90, 2.30, 2.70),
            ki_grid=(0.90, 1.20, 1.50),
            db_grid=(0.00, 0.03),
        )
        df_tune.to_csv(res_dir / "m6_pid_3dof_retuning.csv", index=False)

        ablation_seeds = (*CURVE_EVAL_SEEDS, *PID_TUNE_SEEDS[:7])  # 40 paired CRN episodes
        ctrls = ["OracleFFPID_5m", "Manual_5m", "IndustrialPID_5m", "FeedforwardPID_5m", "FeedforwardPID_1m"]
        print("[2/3] Evaluating paired-CRN 40-episode M5 vs M6_oldPID vs M6_retunedPID + S5...", flush=True)
        rows = []
        for lbl, st_cfg in [
            ("M5_no_inband_Fe", make_v2_config("M5")),
            ("M6_Fe_oldPID", cfg_m6_raw),
            ("M6_Fe_retunedPID", cfg_m6_tuned),
        ]:
            payloads = [(st_cfg, ck, sc, sd, False) for ck in ctrls for sc in SCENARIO_NAMES for sd in ablation_seeds]
            payloads += [(st_cfg, ck, "S5_ood_combined", sd, False) for ck in ctrls for sd in range(5001, 5011)]
            recs = list(pool.map(eval_baseline_worker, payloads))
            row: dict = {"stage": lbl}
            for ck in ctrls:
                sub_id = [r for r in recs if r["controller"] == ck and r["scenario"] in SCENARIO_NAMES]
                sub_s5 = [r for r in recs if r["controller"] == ck and r["scenario"] == "S5_ood_combined"]
                agg = summarize_episode_records(sub_id)
                short = ck.replace("_5m", "").replace("OracleFFPID", "Oracle").replace("FeedforwardPID", "FFPID").replace("IndustrialPID", "IndPID")
                row[f"{short}_W4321_OOB"] = round(agg["Weighted4321_OOB_pct"], 2)
                row[f"{short}_S5_OOB"] = round(float(np.mean([r["OOB_pct"] for r in sub_s5])), 2)
                if ck == "FeedforwardPID_5m":
                    row["FFPID_OAR_lt30"] = round(agg["OAR_below30_pct"], 2)
                    row["FFPID_UAR_gt35"] = round(agg["UAR_above35_pct"], 2)
                    row["FFPID_Return"] = round(agg["Obs_Return"], 1)
                if ck == "OracleFFPID_5m":
                    row["Oracle_S5_Sat"] = round(float(np.mean([r["Sat_pct"] for r in sub_s5])), 2)
            rows.append(row)
        df_abl = pd.DataFrame(rows)
        df_abl.to_csv(res_dir / "m6_paired_baseline_comparison.csv", index=False)

        print("[3/3] Probing M5 vs M6 titration bandwidth, asymmetry, and linearity...", flush=True)
        df_st = pd.DataFrame(
            [
                probe_m5_vs_m6_structure(pool, make_v2_config("M5"), "M5_no_inband_Fe"),
                probe_m5_vs_m6_structure(pool, cfg_m6_tuned, "M6_inband_Fe_coupled"),
            ]
        )
        df_st.to_csv(res_dir / "m6_structure_comparison.csv", index=False)

    mc = cfg_m6_tuned.controller
    txt = "\n".join(
        [
            f"=== Module 1 + A2 (M6) Diagnostics Complete ({time.perf_counter() - t0:.1f}s) ===",
            f"M6 Retuned PID: Ind(g={mc.ind_g_fb}, ki={mc.ind_ki_scale}, db={mc.ind_ctrl_deadband_ph}) | FF(g={mc.ff_g_fb}, ki={mc.ff_ki_scale}, db={mc.ff_ctrl_deadband_ph})",
            "\n--- Paired-CRN 40-Episode Baseline & S5 OOD Comparison ---",
            df_abl.to_string(index=False),
            "\n--- Titration Band, Slope Asymmetry & Linearity Comparison ---",
            df_st.to_string(index=False),
            "",
        ]
    )
    (res_dir / "m6_diagnostics_report.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
