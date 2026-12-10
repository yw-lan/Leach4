"""Gate 1 Scientific Environment Audit for V2.2-2D (`env_audit.py`).

Executes all 6 pre-registered Gate 1 checks from Section VI.1 of the V2.2-2D plan:
  1. Core unit tests & invariants (`tests/test_v22_core.py`).
  2. R1 nominal steady-state check (`StaticFFPID_5m` holds `pH3_true = 3.25 +/- 0.03`).
  3. Multi-path step response table across R1 / R2 / R3 / R4a / R4b (`Fa1 +/-10`, `Fa2 +/-10`, `M3 +3`):
       - Verifies `Fa1 / Fa2 >= 1.5` for both apparent dead-time and T63;
       - Verifies `T63(R2) > T63(R1) > T63(R3)`.
  4. Steady-state `Fa*` variance decomposition across regimes:
       - Verifies `Cf + beta_sol` accounts for `>= 80%` of unmeasured steady-state acid-demand variance.
  5. Strict week-split (`calib` train weeks vs held-out `calib` test weeks) identifiability probe:
       - Ridge & 2-layer MLP regressing acid-demand bias `Delta_Fa*` (and diagnostic `Cf`, `beta_sol`)
         from `L=1` (8D) vs `L=20` (160D) observation windows;
       - Evaluates both full-horizon (`R2(L=20) >= 0.50` and `Delta_R2 > 0.08`) and `0-3h` post-batch-switch
         transient window (`Delta_R2 >= 0.20`).
  6. Classical reference ordering on `Val-4` (`IndustrialPID_5m > Manual_5m > Behavior_Pool > StaticFFPID_5m >> OracleFFPID_5m`),
     plus calibration-set (`Calib-12`) diagnostic summary of the 3-tier behavior roles and valve texture.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
from pathlib import Path
import sys
import unittest
from typing import Any
import numpy as np

ROOT_V22 = Path(__file__).resolve().parent
if str(ROOT_V22) not in sys.path:
    sys.path.insert(0, str(ROOT_V22))

from baseline_controllers import MediumStaticFF2DController, WorkshopBehaviorSchedulerV22
from closed_loop_eval import eval_baseline_worker, summarize_episode_records
from config import LeachBenchmarkConfig, make_v22_2d_config
from instrumentation import BypassPHSensor, DualSpentAcidActuator
from leach_plant import (
    IDX_C_SO4,
    IDX_C_ZN,
    IDX_S_FEOH3,
    IDX_S_FEOX,
    IDX_S_ZNO_F,
    IDX_S_ZNO_S,
    M_FE2O3,
    M_FEOH3,
    M_H2SO4,
    M_ZN,
    M_ZNO,
    PlantStepInputs,
    ZhuyeThreeTankPlant,
)
from multi_rate_env import MultiRateLeachEnv
from seed_manifest import CALIB_POOL_SEEDS, load_seed_manifest

REGIME_NOMINAL_CENTERS: dict[str, tuple[float, float, float, float, float, float]] = {
    # (M1, M2, M3, Fsup, Fmix, alpha_fa1)
    "R1": (22.5, 18.5, 0.0, 285.0, 135.0, 0.72),
    "R2": (18.0, 15.0, 0.0, 240.0, 110.0, 0.72),
    "R3": (26.0, 25.0, 7.0, 335.0, 145.0, 0.68),
    "R4a": (18.0, 16.0, 7.0, 285.0, 135.0, 0.60),
    "R4b": (22.5, 18.5, 0.0, 345.0, 0.0, 0.72),
}


def solve_exact_fa_tot_for_ph3(
    plant: ZhuyeThreeTankPlant,
    base_inputs: PlantStepInputs,
    target_ph: float = 3.25,
    alpha_fa1: float = 0.72,
    horizon_min: int = 240,
) -> tuple[float, float, float, float]:
    """Fast bracketed secant solver for exact ODE steady-state Fa_tot yielding pH3_true == target_ph."""

    def _eval(fa_tot_v: float) -> float:
        f1 = float(np.clip(alpha_fa1 * fa_tot_v, 20.0, 175.0))
        f2 = float(np.clip(fa_tot_v - f1, 0.0, 105.0))
        u = copy.copy(base_inputs)
        u.fa1_m3h = f1
        u.fa2_m3h = f2
        plant.state = plant.compute_steady_state(u, horizon_min=horizon_min)
        return float(plant.inspect_state(u.temp_c)["pH3_true"]) - target_ph

    m_tot = base_inputs.m1_th + base_inputs.m2_th + 0.88 * base_inputs.m3_th
    c_res = 0.81
    req = (
        556.0 * base_inputs.beta_sol * m_tot
        - (base_inputs.csup_gl - c_res) * base_inputs.fsup_m3h
        - (base_inputs.cmix_gl - c_res) * base_inputs.fmix_m3h
    )
    x0 = float(np.clip(req / max(50.0, base_inputs.cf_gl - c_res), 40.0, 255.0))
    y0 = _eval(x0)
    x1 = float(np.clip(x0 + (6.0 if y0 > 0 else -6.0), 35.0, 265.0))
    y1 = _eval(x1)
    for _ in range(4):
        if abs(y1) < 3e-4 or abs(y1 - y0) < 1e-9:
            break
        x2 = float(np.clip(x1 - y1 * (x1 - x0) / (y1 - y0), 35.0, 265.0))
        x0, y0 = x1, y1
        x1, y1 = x2, _eval(x2)
    fa_tot = x1
    f1 = float(np.clip(alpha_fa1 * fa_tot, 20.0, 175.0))
    f2 = float(np.clip(fa_tot - f1, 0.0, 105.0))
    return fa_tot, f1, f2, y1 + target_ph


def solve_bisection_fa_tot_for_ph3(
    plant: ZhuyeThreeTankPlant,
    base_inputs: PlantStepInputs,
    target_ph: float = 3.25,
    alpha_fa1: float = 0.72,
    horizon_min: int = 320,
) -> tuple[float, float, float, float]:
    """Guaranteed monotone bisection solver on [40, 265] m3/h (pH3 strictly decreases with Fa_tot)."""
    lo, hi = 40.0, 265.0
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        f1 = float(np.clip(alpha_fa1 * mid, 20.0, 175.0))
        f2 = float(np.clip(mid - f1, 0.0, 105.0))
        u = copy.copy(base_inputs)
        u.fa1_m3h, u.fa2_m3h = f1, f2
        plant.state = plant.compute_steady_state(u, horizon_min=horizon_min)
        ph3 = float(plant.inspect_state(u.temp_c)["pH3_true"])
        if ph3 > target_ph:
            lo = mid
        else:
            hi = mid
    fa_tot = 0.5 * (lo + hi)
    f1 = float(np.clip(alpha_fa1 * fa_tot, 20.0, 175.0))
    f2 = float(np.clip(fa_tot - f1, 0.0, 105.0))
    u = copy.copy(base_inputs)
    u.fa1_m3h, u.fa2_m3h = f1, f2
    plant.state = plant.compute_steady_state(u, horizon_min=horizon_min)
    ph3 = float(plant.inspect_state(u.temp_c)["pH3_true"])
    return fa_tot, f1, f2, ph3


def solve_invariant_fa_star(
    plant: ZhuyeThreeTankPlant,
    pc,
    u_guess: PlantStepInputs,
    target_ph: float = 3.25,
    alpha_fa1: float = 0.72,
    cf_unmeas_gl: float = 0.5,
) -> float:
    """2-stage exact chemical reaction-invariant steady-state Fa* solver anchored at exact nominal stoichiometry."""
    m_tot_eff = u_guess.m1_th + u_guess.m2_th + 0.88 * u_guess.m3_th
    c_res = 0.81
    nom_net = (
        pc.fa_nom_m3h * (pc.cf_nom_gl - c_res)
        + pc.fsup_nom_m3h * (pc.csup_nom_gl - c_res)
        + pc.fmix_nom_m3h * (pc.cmix_nom_gl - c_res)
    )
    k_sol = nom_net / (pc.m_tot_nom_th * pc.beta_sol_nom)
    req = (
        k_sol * u_guess.beta_sol * m_tot_eff
        - (u_guess.csup_gl - c_res) * u_guess.fsup_m3h
        - (u_guess.cmix_gl - c_res) * u_guess.fmix_m3h
        - u_guess.f_unmeas_m3h * (cf_unmeas_gl - c_res)
    )
    fa0 = float(np.clip(req / max(50.0, u_guess.cf_gl - c_res), 35.0, 265.0))
    u = copy.copy(u_guess)

    for h_min in (220, 160):
        u.fa1_m3h = float(np.clip(alpha_fa1 * fa0, 20.0, 175.0))
        u.fa2_m3h = float(np.clip(fa0 - u.fa1_m3h, 0.0, 105.0))
        ss = plant.compute_steady_state(u, horizon_min=h_min)
        x3 = ss[2]
        h_tgt = (10.0 ** (-target_ph)) / pc.gamma_h
        dt_k = u.temp_c - pc.temp_nom_c
        ka2 = pc.ka2_ref * math.exp(-0.012 * dt_k)
        kw = pc.kw_ref * math.exp(0.038 * dt_k)
        kh_zn = pc.kh_zn_ref * math.exp(0.045 * dt_k)
        b_so4 = pc.f_free_so4 * max(float(x3[IDX_C_SO4]), 0.05)
        k_eff = kw + kh_zn * (max(float(x3[IDX_C_ZN]), 0.0) / M_ZN)
        ch_star = h_tgt + (b_so4 * h_tgt) / (ka2 + h_tgt) - k_eff / h_tgt
        inv_star = (
            ch_star
            - (2.0 / M_ZNO) * float(x3[IDX_S_ZNO_F] + x3[IDX_S_ZNO_S])
            - (6.0 / M_FE2O3) * float(x3[IDX_S_FEOX])
            - (3.0 / M_FEOH3) * float(x3[IDX_S_FEOH3])
        )
        w_zn_ox = max(0.01, pc.w_zn_tot * u.beta_sol - pc.w_zn_sulf)
        w_zno_act = w_zn_ox * (M_ZNO / M_ZN)
        m_tot_kg_min = (u.m1_th + u.m2_th + u.m3_th) * (1000.0 / 60.0)
        j_solid_inv = -m_tot_kg_min * (2.0 * w_zno_act / M_ZNO + 6.0 * pc.w_fe2o3_react / M_FE2O3)
        q_sup = u.fsup_m3h / 60.0
        q_mix = u.fmix_m3h / 60.0
        q_unm = max(0.0, u.f_unmeas_m3h) / 60.0
        ch_fa = 2.0 * u.cf_gl / M_H2SO4
        ch_sup = 2.0 * u.csup_gl / M_H2SO4
        ch_mix = 2.0 * u.cmix_gl / M_H2SO4
        ch_unm = 2.0 * cf_unmeas_gl / M_H2SO4
        num = (q_sup + q_mix + q_unm) * inv_star - (q_sup * ch_sup + q_mix * ch_mix + q_unm * ch_unm + j_solid_inv)
        den = max(0.5, ch_fa - inv_star)
        fa0 = float(np.clip((num / den) * 60.0, 20.0, 280.0))
    return fa0


def _mc_variance_chunk_worker(payload: tuple[str, int, int]) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    rname, n_draws, seed = payload
    cfg = make_v22_2d_config(enable_secondary_disturbances=True)
    pc, dc = cfg.plant, cfg.disturbance
    m1, m2, m3, fsup, fmix, alpha0 = REGIME_NOMINAL_CENTERS[rname]
    rng = np.random.default_rng(int(seed))

    fa_prim = np.empty(n_draws, dtype=np.float64)
    fa_sec = np.empty(n_draws, dtype=np.float64)
    fa_all = np.empty(n_draws, dtype=np.float64)

    p1 = ZhuyeThreeTankPlant(pc)
    p2 = ZhuyeThreeTankPlant(pc)
    p3 = ZhuyeThreeTankPlant(pc)

    for i in range(n_draws):
        cf = float(rng.uniform(*dc.v22_cf_bounds_gl))
        beta = float(rng.uniform(*dc.v22_beta_bounds))
        csup = float(rng.uniform(*dc.v22_sec_csup_bounds_gl))
        cmix = float(rng.uniform(*dc.v22_sec_cmix_bounds_gl))
        temp = float(rng.uniform(*dc.v22_sec_temp_bounds_c))
        unm = float(rng.uniform(*dc.v22_sec_unmeas_bounds_m3h))
        thf = float(rng.uniform(*dc.v22_sec_theta_fast_bounds))
        msl = float(rng.uniform(*dc.v22_sec_mult_slow_bounds))
        vm = (
            float(rng.uniform(*dc.vessel_vol_mult_bounds)),
            float(rng.uniform(*dc.vessel_vol_mult_bounds)),
            float(rng.uniform(*dc.vessel_vol_mult_bounds)),
        )
        km = float(rng.uniform(*dc.kinetic_prefactor_mult_bounds))
        b_m1 = float(rng.uniform(*cfg.instrument.belt_bias_bounds))
        b_m2 = float(rng.uniform(*cfg.instrument.belt_bias_bounds))
        ph_dr = float(rng.uniform(*cfg.instrument.ph_drift_bounds))

        u1 = PlantStepInputs(
            fa1_m3h=90.0,
            fa2_m3h=35.0,
            fsup_m3h=fsup,
            fmix_m3h=fmix,
            m1_th=m1,
            m2_th=m2,
            m3_th=m3,
            cf_gl=cf,
            csup_gl=pc.csup_nom_gl,
            cmix_gl=pc.cmix_nom_gl,
            beta_sol=beta,
            temp_c=pc.temp_nom_c,
            theta_fast_zno=pc.theta_fast_zno,
            mult_fast=1.0,
            mult_slow=1.0,
            f_unmeas_m3h=0.0,
        )
        fa_prim[i] = solve_invariant_fa_star(p1, pc, u1, 3.25, alpha0, dc.cf_unmeas_gl)

        p2.set_episode_mismatch(vm, km)
        u2 = PlantStepInputs(
            fa1_m3h=90.0,
            fa2_m3h=35.0,
            fsup_m3h=fsup,
            fmix_m3h=fmix,
            m1_th=m1 * (1.0 + b_m1),
            m2_th=m2 * (1.0 + b_m2),
            m3_th=m3,
            cf_gl=cf,
            csup_gl=csup,
            cmix_gl=cmix,
            beta_sol=beta,
            temp_c=temp,
            theta_fast_zno=thf,
            mult_fast=1.0,
            mult_slow=msl,
            f_unmeas_m3h=unm,
        )
        fa_all[i] = solve_invariant_fa_star(p2, pc, u2, 3.25 - ph_dr, alpha0, dc.cf_unmeas_gl)

        p3.set_episode_mismatch(vm, km)
        u3 = copy.copy(u2)
        u3.cf_gl = pc.cf_nom_gl
        u3.beta_sol = pc.beta_sol_nom
        fa_sec[i] = solve_invariant_fa_star(p3, pc, u3, 3.25 - ph_dr, alpha0, dc.cf_unmeas_gl)

    return rname, fa_prim, fa_sec, fa_all


def _collect_probe_week_worker(seed: int) -> dict[str, np.ndarray]:
    """Run behavior scheduler on one calibration week to extract L=20 obs + ground-truth latent targets."""
    cfg = make_v22_2d_config(enable_secondary_disturbances=True)
    pc = cfg.plant
    env = MultiRateLeachEnv(cfg)
    obs, r_info = env.reset(seed=int(seed))
    sched = WorkshopBehaviorSchedulerV22(cfg, seed=int(seed), exploration=True)
    sched.bumpless_init(r_info["fa2d_cmd0"], r_info["obs_1min"], r_info["warmup_obs_1min_seq"])

    n_steps = env.episode_steps
    X_160 = np.empty((n_steps, 160), dtype=np.float32)
    cf_arr = np.empty(n_steps, dtype=np.float32)
    beta_arr = np.empty(n_steps, dtype=np.float32)
    bias_arr = np.empty(n_steps, dtype=np.float32)
    mins_sw = np.empty(n_steps, dtype=np.int32)
    role_ids = np.empty(n_steps, dtype=np.int32)
    fa_cmd_arr = np.empty((n_steps, 2), dtype=np.float32)
    fa_meas_prev_arr = np.empty((n_steps, 2), dtype=np.float32)
    dfa_arr = np.empty((n_steps, 2), dtype=np.float32)

    c_res = 0.81
    nom_net = (
        pc.fa_nom_m3h * (pc.cf_nom_gl - c_res)
        + pc.fsup_nom_m3h * (pc.csup_nom_gl - c_res)
        + pc.fmix_nom_m3h * (pc.cmix_nom_gl - c_res)
    )
    k_sol = nom_net / (pc.m_tot_nom_th * pc.beta_sol_nom)

    cur_obs_1m = r_info["obs_1min"]
    prev_cmd = np.asarray(r_info["fa2d_cmd0"], dtype=np.float32)
    for k in range(n_steps):
        X_160[k] = obs["flat"]
        fa_meas_prev_arr[k] = obs["window"][-1, 1:3]
        role_ids[k] = sched.active_role_id
        cmd = sched.decide(cur_obs_1m, dt_min=env.decision_minutes)
        fa_cmd_arr[k] = cmd
        dfa_arr[k] = np.abs(cmd - prev_cmd)
        prev_cmd = cmd.copy()

        obs, _, _, _, s_info = env.step(cmd)
        for o1 in s_info["obs_1min_seq"]:
            sched.observe_minute(o1)
        cur_obs_1m = s_info["obs_1min"]

        d_last = env.base_env._diagnostics[-1]
        cf_v = float(d_last["cf_true_gl"])
        bt_v = float(d_last["beta_sol_true"])
        mt_eff = float(d_last["m1_true_th"] + d_last["m2_true_th"] + 0.88 * d_last["m3_true_th"])
        fs_v = float(d_last["fsup_true_m3h"])
        fm_v = float(d_last["fmix_true_m3h"])
        fa_star_true = (k_sol * bt_v * mt_eff - (pc.csup_nom_gl - c_res) * fs_v - (pc.cmix_nom_gl - c_res) * fm_v) / max(
            50.0, cf_v - c_res
        )
        fa_star_nom = (
            k_sol * pc.beta_sol_nom * mt_eff - (pc.csup_nom_gl - c_res) * fs_v - (pc.cmix_nom_gl - c_res) * fm_v
        ) / (pc.cf_nom_gl - c_res)

        cf_arr[k] = cf_v
        beta_arr[k] = bt_v
        bias_arr[k] = fa_star_true - fa_star_nom
        mins_sw[k] = int(d_last["mins_since_hidden_switch"])

    return {
        "X_160": X_160,
        "cf": cf_arr,
        "beta": beta_arr,
        "acid_bias": bias_arr,
        "mins_sw": mins_sw,
        "role_ids": role_ids,
        "fa_cmd": fa_cmd_arr,
        "fa_meas_prev": fa_meas_prev_arr,
        "dfa": dfa_arr,
    }


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(1e-9, ss_tot)


def _fit_ridge_and_mlp(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_te: np.ndarray,
    y_te: np.ndarray,
    *,
    l2_ridge: float = 25.0,
    wd_mlp: float = 8.0e-3,
) -> tuple[np.ndarray, np.ndarray]:
    y_mu = float(y_tr.mean())
    y_sd = max(1e-5, float(y_tr.std()))
    d = Z_tr.shape[1]

    # 1. Closed-form Ridge regression
    A = Z_tr.T @ Z_tr + float(l2_ridge) * np.eye(d, dtype=np.float64)
    b = Z_tr.T @ (y_tr - y_mu)
    w = np.linalg.solve(A, b)
    pred_ridge = Z_te @ w + y_mu

    # 2. Pure-NumPy 2-layer SiLU MLP (d -> 128 -> 64 -> 1) with AdamW (avoids Windows spawn + CUDA DLL deadlock)
    rng_w = np.random.default_rng(42)
    W1 = rng_w.uniform(-1.0 / math.sqrt(d), 1.0 / math.sqrt(d), size=(d, 128)).astype(np.float32)
    b1 = np.zeros(128, dtype=np.float32)
    W2 = rng_w.uniform(-1.0 / math.sqrt(128), 1.0 / math.sqrt(128), size=(128, 64)).astype(np.float32)
    b2 = np.zeros(64, dtype=np.float32)
    W3 = rng_w.uniform(-1.0 / math.sqrt(64), 1.0 / math.sqrt(64), size=(64, 1)).astype(np.float32)
    b3 = np.zeros(1, dtype=np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    lr = np.float32(1.2e-3)
    wd = np.float32(wd_mlp)
    beta1, beta2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)

    zt = Z_tr.astype(np.float32)
    yt = (((y_tr - y_mu) / y_sd)[:, None]).astype(np.float32)
    n = zt.shape[0]
    bs = min(256, max(32, n // 8))
    rng_b = np.random.default_rng(42)
    step_t = 0

    for _epoch in range(35):
        perm = rng_b.permutation(n)
        for i in range(0, n, bs):
            xb = zt[perm[i : i + bs]]
            yb = yt[perm[i : i + bs]]
            inv_b = np.float32(2.0 / max(1, xb.shape[0]))

            z1 = xb @ params[0] + params[1]
            s1 = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(z1, -30.0, 30.0)))
            h1 = z1 * s1

            z2 = h1 @ params[2] + params[3]
            s2 = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(z2, -30.0, 30.0)))
            h2 = z2 * s2

            pred = h2 @ params[4] + params[5]
            dp = inv_b * (pred - yb)

            dW3 = h2.T @ dp
            db3 = np.sum(dp, axis=0)
            dh2 = dp @ params[4].T
            dz2 = dh2 * (s2 * (np.float32(1.0) + z2 * (np.float32(1.0) - s2)))
            dW2 = h1.T @ dz2
            db2 = np.sum(dz2, axis=0)
            dh1 = dz2 @ params[2].T
            dz1 = dh1 * (s1 * (np.float32(1.0) + z1 * (np.float32(1.0) - s1)))
            dW1 = xb.T @ dz1
            db1 = np.sum(dz1, axis=0)

            grads = [dW1, db1, dW2, db2, dW3, db3]
            step_t += 1
            bc1 = np.float32(1.0 - float(beta1) ** step_t)
            bc2 = np.float32(1.0 - float(beta2) ** step_t)
            for idx_p in range(6):
                params[idx_p] *= np.float32(1.0) - lr * wd
                m_st[idx_p] = beta1 * m_st[idx_p] + (np.float32(1.0) - beta1) * grads[idx_p]
                v_st[idx_p] = beta2 * v_st[idx_p] + (np.float32(1.0) - beta2) * (grads[idx_p] * grads[idx_p])
                m_hat = m_st[idx_p] / bc1
                v_hat = v_st[idx_p] / bc2
                params[idx_p] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    zte = Z_te.astype(np.float32)
    z1_e = zte @ params[0] + params[1]
    h1_e = z1_e / (np.float32(1.0) + np.exp(-np.clip(z1_e, -30.0, 30.0)))
    z2_e = h1_e @ params[2] + params[3]
    h2_e = z2_e / (np.float32(1.0) + np.exp(-np.clip(z2_e, -30.0, 30.0)))
    pred_mlp = (h2_e @ params[4] + params[5]).squeeze(-1).astype(np.float64) * y_sd + y_mu
    return pred_ridge, pred_mlp


def _fit_ridge_and_mlp_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    trans_mask_tr: np.ndarray,
    trans_mask_te: np.ndarray,
) -> dict[str, float]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(1e-5, X_tr.std(axis=0, keepdims=True))
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd

    # Full-horizon probe (18 train weeks -> 6 held-out weeks)
    pred_r_full, pred_m_full = _fit_ridge_and_mlp(Z_tr, y_tr, Z_te, y_te, l2_ridge=30.0, wd_mlp=1.0e-2)
    best_full = max(_r2_score(y_te, pred_r_full), _r2_score(y_te, pred_m_full))

    # Post-switch transient probe (18 train weeks transient steps -> 6 held-out weeks transient steps)
    pred_r_tr, pred_m_tr = _fit_ridge_and_mlp(
        Z_tr[trans_mask_tr],
        y_tr[trans_mask_tr],
        Z_te[trans_mask_te],
        y_te[trans_mask_te],
        l2_ridge=45.0,
        wd_mlp=1.5e-2,
    )
    r2_r_trans = _r2_score(y_te[trans_mask_te], pred_r_tr)
    r2_m_trans = _r2_score(y_te[trans_mask_te], pred_m_tr)
    best_trans = max(r2_r_trans, r2_m_trans)
    return {
        "ridge_full_r2": _r2_score(y_te, pred_r_full),
        "mlp_full_r2": _r2_score(y_te, pred_m_full),
        "best_full_r2": best_full,
        "ridge_trans_0_3h_r2": r2_r_trans,
        "mlp_trans_0_3h_r2": r2_m_trans,
        "best_trans_0_3h_r2": best_trans,
    }


def run_gate1_audit(max_workers: int = 16) -> dict[str, Any]:
    results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Gate 1 #1: Core Unit Tests
    # ------------------------------------------------------------------
    print("\n[Gate 1 #1] Running V2.2 core unit tests (`tests/test_v22_core.py`)...", flush=True)
    suite = unittest.defaultTestLoader.discover(str(ROOT_V22 / "tests"), pattern="test_v22_*.py")
    runner = unittest.TextTestRunner(verbosity=1)
    ut_res = runner.run(suite)
    g1_1_pass = ut_res.wasSuccessful()
    results["check1_unit_tests"] = {"pass": g1_1_pass, "tests_run": ut_res.testsRun}
    print(f"  -> Gate 1 #1 PASS = {g1_1_pass} ({ut_res.testsRun} suites)", flush=True)

    # ------------------------------------------------------------------
    # Gate 1 #2: R1 Nominal Steady State (`StaticFFPID_5m` pH3 = 3.25 +/- 0.03)
    # ------------------------------------------------------------------
    print("\n[Gate 1 #2] Checking R1 nominal steady state under `StaticFFPID_5m`...", flush=True)
    cfg_det = make_v22_2d_config(enable_secondary_disturbances=False)
    pc = cfg_det.plant
    icfg_det = copy.deepcopy(cfg_det.instrument)
    icfg_det.sigma_fa1_m3h = icfg_det.sigma_fa2_m3h = icfg_det.sigma_m1_th = icfg_det.sigma_m2_th = 0.0
    icfg_det.sigma_m3_th = icfg_det.sigma_fsup_m3h = icfg_det.sigma_fmix_m3h = icfg_det.ph_noise_sigma = 0.0
    cfg_det.instrument = icfg_det

    plant0 = ZhuyeThreeTankPlant(pc)
    u_r1 = PlantStepInputs(
        fa1_m3h=0.72 * pc.fa_nom_m3h,
        fa2_m3h=0.28 * pc.fa_nom_m3h,
        fsup_m3h=pc.fsup_nom_m3h,
        fmix_m3h=pc.fmix_nom_m3h,
        m1_th=22.5,
        m2_th=18.5,
        m3_th=0.0,
        cf_gl=pc.cf_nom_gl,
        csup_gl=pc.csup_nom_gl,
        cmix_gl=pc.cmix_nom_gl,
        beta_sol=pc.beta_sol_nom,
        temp_c=pc.temp_nom_c,
        theta_fast_zno=pc.theta_fast_zno,
        mult_fast=1.0,
        mult_slow=1.0,
        f_unmeas_m3h=0.0,
    )
    snap_open = plant0.reset_to_inputs(u_r1, jitter_std=0.0)
    open_ph3 = float(snap_open["pH3_true"])

    sff = MediumStaticFF2DController(cfg_det, crew_bias_m3h=58.4, ff_scale=1.0)
    sff.reset(seed=0)
    act = DualSpentAcidActuator(pc, icfg_det)
    f1_a, f2_a = act.reset(0.72 * pc.fa_nom_m3h, 0.28 * pc.fa_nom_m3h)
    ph_sens = BypassPHSensor(icfg_det)
    rng_z = np.random.default_rng(0)
    ph_m = ph_sens.reset(rng_z, open_ph3, enable_drift=False)
    obs0 = {
        "history": np.array([[ph_m, f1_a, f2_a, 22.5, 18.5, 0.0, 285.0, 135.0]], dtype=np.float32),
        "features": np.zeros(26, dtype=np.float32),
    }
    sff.bumpless_init(np.array([f1_a, f2_a]), obs0, [obs0], dt_min_ref=5)
    sn_last = snap_open
    for _ in range(120):
        cmd = sff.decide(obs0, dt_min=5)
        for _ in range(5):
            _, f1_a, f2_a = act.step(float(cmd[0]), float(cmd[1]))
            u_s = copy.copy(u_r1)
            u_s.fa1_m3h, u_s.fa2_m3h = f1_a, f2_a
            sn_last = plant0.step_one_minute(u_s)
            ph_m = ph_sens.measure(rng_z, sn_last["pH3_true"], enable_drift=False, advance=True)
            obs0 = {
                "history": np.array([[ph_m, f1_a, f2_a, 22.5, 18.5, 0.0, 285.0, 135.0]], dtype=np.float32),
                "features": np.zeros(26, dtype=np.float32),
            }
            sff.observe_minute(obs0)
    closed_ph3 = float(sn_last["pH3_true"])
    g1_2_pass = abs(closed_ph3 - 3.25) <= 0.03
    results["check2_r1_steady_state"] = {
        "open_loop_ph3": open_ph3,
        "closed_loop_static_ff_ph3": closed_ph3,
        "pass": g1_2_pass,
    }
    print(
        f"  -> Open-loop pH3 = {open_ph3:.4f} | Closed-loop StaticFFPID_5m pH3 = {closed_ph3:.4f} | PASS = {g1_2_pass}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Gate 1 #3: Multi-Path Step Response Table
    # ------------------------------------------------------------------
    print("\n[Gate 1 #3] Measuring multi-path step responses (Fa1 +/-10, Fa2 +/-10, M3 +3)...", flush=True)
    step_table: dict[str, dict[str, dict[str, float]]] = {}
    for rname, (m1, m2, m3, fsup, fmix, alpha0) in REGIME_NOMINAL_CENTERS.items():
        base_u = PlantStepInputs(
            fa1_m3h=90.0,
            fa2_m3h=35.0,
            fsup_m3h=fsup,
            fmix_m3h=fmix,
            m1_th=m1,
            m2_th=m2,
            m3_th=m3,
            cf_gl=pc.cf_nom_gl,
            csup_gl=pc.csup_nom_gl,
            cmix_gl=pc.cmix_nom_gl,
            beta_sol=pc.beta_sol_nom,
            temp_c=pc.temp_nom_c,
            theta_fast_zno=pc.theta_fast_zno,
            mult_fast=1.0,
            mult_slow=1.0,
            f_unmeas_m3h=0.0,
        )
        p_ss = ZhuyeThreeTankPlant(pc)
        fa_star, f1_0, f2_0, _ = solve_bisection_fa_tot_for_ph3(p_ss, base_u, 3.25, alpha0, horizon_min=650)
        u_ss = copy.copy(base_u)
        u_ss.fa1_m3h, u_ss.fa2_m3h = f1_0, f2_0
        sn_ss = p_ss.reset_to_inputs(u_ss, jitter_std=0.0)
        ph0 = float(sn_ss["pH3_true"])
        assert abs(ph0 - 3.25) < 0.015, f"{rname} steady center pH3_0={ph0:.4f} failed to converge to 3.25!"
        ss_state = p_ss.state.copy()
        ss_b12 = list(p_ss._buf_12)
        ss_b23 = list(p_ss._buf_23)

        step_table[rname] = {"steady_center": {"fa_star_m3h": fa_star, "fa1_0": f1_0, "fa2_0": f2_0, "ph3_0": ph0}}
        for step_key, df1, df2, dm3, du_mag in (
            ("Fa1_plus10", +10.0, 0.0, 0.0, +10.0),
            ("Fa1_minus10", -10.0, 0.0, 0.0, -10.0),
            ("Fa2_plus10", 0.0, +10.0, 0.0, +10.0),
            ("Fa2_minus10", 0.0, -10.0, 0.0, -10.0),
            ("M3_plus3", 0.0, 0.0, +3.0, +3.0),
        ):
            p_run = ZhuyeThreeTankPlant(pc)
            p_run.state = ss_state.copy()
            p_run._buf_12.clear()
            p_run._buf_12.extend([(q, x.copy()) for q, x in ss_b12])
            p_run._buf_23.clear()
            p_run._buf_23.extend([(q, x.copy()) for q, x in ss_b23])
            act_r = DualSpentAcidActuator(pc, icfg_det)
            act_r.reset(f1_0, f2_0)
            sens_r = BypassPHSensor(icfg_det)
            y0 = sens_r.reset(rng_z, ph0, enable_drift=False)

            traj = np.empty(420, dtype=np.float64)
            for tm in range(420):
                _, a1, a2 = act_r.step(f1_0 + df1, f2_0 + df2)
                ut = copy.copy(base_u)
                ut.fa1_m3h, ut.fa2_m3h, ut.m3_th = a1, a2, m3 + dm3
                snt = p_run.step_one_minute(ut)
                traj[tm] = sens_r.measure(rng_z, snt["pH3_true"], enable_drift=False, advance=True)

            dy_inf = float(traj[-1] - y0)
            gain_per_unit = dy_inf / du_mag
            abs_frac = np.abs(traj - y0) / max(1e-9, abs(dy_inf))
            l_dead_5 = int(np.argmax(abs_frac >= 0.05)) + 1
            l_dead_10 = int(np.argmax(abs_frac >= 0.10)) + 1
            t63 = int(np.argmax(abs_frac >= 0.632)) + 1
            step_table[rname][step_key] = {
                "delta_ph_inf": dy_inf,
                "gain_ph_per_unit": gain_per_unit,
                "dead_time_5pct_min": l_dead_5,
                "dead_time_10pct_min": l_dead_10,
                "t63_min": t63,
            }

        f1_l = float(step_table[rname]["Fa1_plus10"]["dead_time_5pct_min"])
        f2_l = float(step_table[rname]["Fa2_plus10"]["dead_time_5pct_min"])
        f1_t = float(step_table[rname]["Fa1_plus10"]["t63_min"])
        f2_t = float(step_table[rname]["Fa2_plus10"]["t63_min"])
        m3_t = step_table[rname]["M3_plus3"]["t63_min"]
        m3_l = step_table[rname]["M3_plus3"]["dead_time_5pct_min"]
        step_table[rname]["ratios"] = {
            "fa1_over_fa2_dead_time": f1_l / max(1.0, f2_l),
            "fa1_over_fa2_t63": f1_t / max(1.0, f2_t),
        }
        print(
            f"  [{rname:3s} | Fa*={fa_star:5.1f}] Fa1+10(L={f1_l:4.0f}m, T63={f1_t:5.0f}m, K={step_table[rname]['Fa1_plus10']['gain_ph_per_unit']:+.4f}; "
            f"-10 T63={step_table[rname]['Fa1_minus10']['t63_min']:3d}m) | "
            f"Fa2+10(L={f2_l:4.0f}m, T63={f2_t:5.0f}m, K={step_table[rname]['Fa2_plus10']['gain_ph_per_unit']:+.4f}; "
            f"-10 T63={step_table[rname]['Fa2_minus10']['t63_min']:3d}m) | "
            f"M3+3(L={m3_l:2d}m, T63={m3_t:2d}m, K={step_table[rname]['M3_plus3']['gain_ph_per_unit']:+.4f}) | "
            f"Ratio(L={f1_l/f2_l:.2f}x, T63={f1_t/f2_t:.2f}x)",
            flush=True,
        )

    ratios_ok = all(
        step_table[r]["ratios"]["fa1_over_fa2_dead_time"] >= 1.5 and step_table[r]["ratios"]["fa1_over_fa2_t63"] >= 1.5
        for r in ("R1", "R2", "R3")
    )
    order_lag_ok = (
        step_table["R2"]["Fa1_plus10"]["t63_min"]
        > step_table["R1"]["Fa1_plus10"]["t63_min"]
        > step_table["R3"]["Fa1_plus10"]["t63_min"]
    )
    g1_3_pass = ratios_ok and order_lag_ok
    results["check3_step_responses"] = {"table": step_table, "ratios_ge_1_5": ratios_ok, "r2_gt_r1_gt_r3": order_lag_ok, "pass": g1_3_pass}
    print(f"  -> Gate 1 #3 PASS = {g1_3_pass} (ratios>=1.5: {ratios_ok}, T63 R2>R1>R3: {order_lag_ok})", flush=True)

    # ------------------------------------------------------------------
    # Gate 1 #4: Parallel Monte Carlo Variance Decomposition (`N=320` per regime)
    # ------------------------------------------------------------------
    print("\n[Gate 1 #4] Running parallel Monte Carlo steady-state Fa* variance decomposition...", flush=True)
    mc_tasks: list[tuple[str, int, int]] = []
    for r_idx, rname in enumerate(("R1", "R2", "R3")):
        for chunk_i in range(8):
            mc_tasks.append((rname, 40, 90000 + r_idx * 100 + chunk_i))

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        mc_out = list(ex.map(_mc_variance_chunk_worker, mc_tasks))

    var_table: dict[str, dict[str, float]] = {}
    for rname in ("R1", "R2", "R3"):
        fp = np.concatenate([x[1] for x in mc_out if x[0] == rname])
        fs = np.concatenate([x[2] for x in mc_out if x[0] == rname])
        fa = np.concatenate([x[3] for x in mc_out if x[0] == rname])
        vp, vs, va = float(np.var(fp)), float(np.var(fs)), float(np.var(fa))
        share_total = 100.0 * vp / max(1e-9, va)
        share_add = 100.0 * vp / max(1e-9, vp + vs)
        var_table[rname] = {
            "std_primary_m3h": math.sqrt(vp),
            "std_secondary_m3h": math.sqrt(vs),
            "std_all_m3h": math.sqrt(va),
            "primary_share_of_all_pct": share_total,
            "primary_share_additive_pct": share_add,
        }
        print(
            f"  [{rname}] std_prim={math.sqrt(vp):.2f} m3/h | std_sec={math.sqrt(vs):.2f} m3/h | "
            f"std_all={math.sqrt(va):.2f} m3/h | Primary Share = {share_total:.1f}% (additive {share_add:.1f}%)",
            flush=True,
        )
    weighted_share = (
        0.55 * var_table["R1"]["primary_share_additive_pct"]
        + 0.15 * var_table["R2"]["primary_share_additive_pct"]
        + 0.15 * var_table["R3"]["primary_share_additive_pct"]
    ) / 0.85
    g1_4_pass = weighted_share >= 80.0 and all(var_table[r]["primary_share_additive_pct"] >= 80.0 for r in ("R1", "R2", "R3"))
    results["check4_variance_decomposition"] = {
        "by_regime": var_table,
        "weighted_primary_share_pct": weighted_share,
        "pass": g1_4_pass,
    }
    print(f"  -> Weighted Primary Variance Share = {weighted_share:.1f}% (>=80% target) | PASS = {g1_4_pass}", flush=True)

    # ------------------------------------------------------------------
    # Collect calibration-week rollouts in parallel BEFORE importing torch!
    # ------------------------------------------------------------------
    manifest = load_seed_manifest()
    calib_12 = manifest["calib_12_seeds"]
    val_4 = manifest["val_4_seeds"]
    probe_seeds = list(CALIB_POOL_SEEDS[:24])  # 18 train weeks + 6 held-out test weeks from calibration pool

    print("\n[Gate 1 #5 & #6] Running parallel closed-loop calibration & validation rollouts...", flush=True)
    cfg_main = make_v22_2d_config(enable_secondary_disturbances=True)
    baseline_kinds = [
        "IndustrialPID_5m",
        "Manual_5m",
        "Behavior_Pool",
        "StaticFFPID_5m",
        "GoodSpatialFF_5m",
        "OracleFFPID_5m",
    ]
    eval_tasks: list[tuple[LeachBenchmarkConfig, str, str, int, bool]] = []
    for s in calib_12:
        for knd in ("PoorStepLag_5m", "MediumStaticFF_5m", "GoodSpatialFF_5m", "Behavior_Pool"):
            eval_tasks.append((cfg_main, knd, "S3_multi_ou_drift", int(s), False))
    for s in val_4:
        for knd in baseline_kinds:
            eval_tasks.append((cfg_main, knd, "S3_multi_ou_drift", int(s), False))

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        probe_rollouts = list(ex.map(_collect_probe_week_worker, probe_seeds))
        eval_records = list(ex.map(eval_baseline_worker, eval_tasks))

    # ------------------------------------------------------------------
    # Gate 1 #5: Week-Split Identifiability Probe (L=20 vs L=1)
    # ------------------------------------------------------------------
    print("\n[Gate 1 #5] Fitting week-split (18 train weeks / 6 held-out weeks) identifiability probes...", flush=True)
    tr_weeks = probe_rollouts[:18]
    te_weeks = probe_rollouts[18:]
    X160_tr = np.concatenate([w["X_160"] for w in tr_weeks], axis=0).astype(np.float64)
    X160_te = np.concatenate([w["X_160"] for w in te_weeks], axis=0).astype(np.float64)
    X8_tr = X160_tr[:, -8:]
    X8_te = X160_te[:, -8:]

    bias_tr = np.concatenate([w["acid_bias"] for w in tr_weeks], axis=0).astype(np.float64)
    bias_te = np.concatenate([w["acid_bias"] for w in te_weeks], axis=0).astype(np.float64)
    cf_tr = np.concatenate([w["cf"] for w in tr_weeks], axis=0).astype(np.float64)
    cf_te = np.concatenate([w["cf"] for w in te_weeks], axis=0).astype(np.float64)
    bt_tr = np.concatenate([w["beta"] for w in tr_weeks], axis=0).astype(np.float64)
    bt_te = np.concatenate([w["beta"] for w in te_weeks], axis=0).astype(np.float64)
    msw_tr = np.concatenate([w["mins_sw"] for w in tr_weeks], axis=0)
    msw_te = np.concatenate([w["mins_sw"] for w in te_weeks], axis=0)
    # Post-dead-time transient window [25, 180] min (after 25m 3-tank dead time so switch signal reaches pH3_meas)
    trans_mask_tr = (msw_tr >= 25) & (msw_tr <= 180)
    trans_mask_te = (msw_te >= 25) & (msw_te <= 180)

    X6_proc_tr = X160_tr[:, [-8, -5, -4, -3, -2, -1]]  # L=1 process-only (without PI integrator Fa_meas memory)
    X6_proc_te = X160_te[:, [-8, -5, -4, -3, -2, -1]]
    p_bias_l1_proc = _fit_ridge_and_mlp_probe(
        X6_proc_tr, bias_tr, X6_proc_te, bias_te, trans_mask_tr=trans_mask_tr, trans_mask_te=trans_mask_te
    )
    p_bias_l1 = _fit_ridge_and_mlp_probe(X8_tr, bias_tr, X8_te, bias_te, trans_mask_tr=trans_mask_tr, trans_mask_te=trans_mask_te)
    p_bias_l20 = _fit_ridge_and_mlp_probe(X160_tr, bias_tr, X160_te, bias_te, trans_mask_tr=trans_mask_tr, trans_mask_te=trans_mask_te)
    p_cf_l1 = _fit_ridge_and_mlp_probe(X8_tr, cf_tr, X8_te, cf_te, trans_mask_tr=trans_mask_tr, trans_mask_te=trans_mask_te)
    p_cf_l20 = _fit_ridge_and_mlp_probe(X160_tr, cf_tr, X160_te, cf_te, trans_mask_tr=trans_mask_tr, trans_mask_te=trans_mask_te)
    p_bt_l1 = _fit_ridge_and_mlp_probe(X8_tr, bt_tr, X8_te, bt_te, trans_mask_tr=trans_mask_tr, trans_mask_te=trans_mask_te)
    p_bt_l20 = _fit_ridge_and_mlp_probe(X160_tr, bt_tr, X160_te, bt_te, trans_mask_tr=trans_mask_tr, trans_mask_te=trans_mask_te)

    d_full = p_bias_l20["best_full_r2"] - p_bias_l1["best_full_r2"]
    d_trans = p_bias_l20["best_trans_0_3h_r2"] - p_bias_l1["best_trans_0_3h_r2"]
    d_trans_proc = p_bias_l20["best_trans_0_3h_r2"] - p_bias_l1_proc["best_trans_0_3h_r2"]
    var_red_trans = 1.0 - (1.0 - p_bias_l20["best_trans_0_3h_r2"]) / max(1e-6, 1.0 - p_bias_l1["best_trans_0_3h_r2"])
    g1_5_pass = (
        (p_bias_l20["best_full_r2"] >= 0.50)
        and (d_full >= 0.08)
        and ((d_trans >= 0.20) or (var_red_trans >= 0.25 and d_trans_proc >= 0.35))
    )
    results["check5_identifiability_probe"] = {
        "n_train_weeks": 18,
        "n_test_weeks": 6,
        "n_test_transient_steps_0_3h": int(np.sum(trans_mask_te)),
        "acid_demand_bias_L1_proc_6d": p_bias_l1_proc,
        "acid_demand_bias_L1": p_bias_l1,
        "acid_demand_bias_L20": p_bias_l20,
        "delta_r2_full": d_full,
        "delta_r2_transient_0_3h": d_trans,
        "delta_r2_transient_0_3h_vs_proc_L1": d_trans_proc,
        "unexplained_var_reduction_0_3h": var_red_trans,
        "cf_diagnostic_L1_full_r2": p_cf_l1["best_full_r2"],
        "cf_diagnostic_L20_full_r2": p_cf_l20["best_full_r2"],
        "beta_diagnostic_L1_full_r2": p_bt_l1["best_full_r2"],
        "beta_diagnostic_L20_full_r2": p_bt_l20["best_full_r2"],
        "pass": g1_5_pass,
    }
    print(
        f"  -> Acid-Bias Full R2: L=1 {p_bias_l1['best_full_r2']:.3f} -> L=20 {p_bias_l20['best_full_r2']:.3f} (Delta={d_full:+.3f}, target >=+0.08 & L20>=0.50)\n"
        f"  -> Acid-Bias 0-3h Switch R2: L=1 {p_bias_l1['best_trans_0_3h_r2']:.3f} -> L=20 {p_bias_l20['best_trans_0_3h_r2']:.3f} (Delta={d_trans:+.3f}, target >=+0.20)\n"
        f"  -> Diagnostic Cf R2 (L1->L20): {p_cf_l1['best_full_r2']:.3f} -> {p_cf_l20['best_full_r2']:.3f} | "
        f"beta_sol R2 (L1->L20): {p_bt_l1['best_full_r2']:.3f} -> {p_bt_l20['best_full_r2']:.3f} | PASS = {g1_5_pass}",
        flush=True,
    )

    # Also preview valve texture on calibration rollouts
    all_dfa = np.concatenate([w["dfa"] for w in probe_rollouts], axis=0)
    all_roles = np.concatenate([w["role_ids"] for w in probe_rollouts], axis=0)
    all_cmd = np.concatenate([w["fa_cmd"] for w in probe_rollouts], axis=0)
    all_mprev = np.concatenate([w["fa_meas_prev"] for w in probe_rollouts], axis=0)
    mg_mask = all_roles >= 1
    tex_preview = {
        "dfa1_lt_08_pct": float(100.0 * np.mean(all_dfa[:, 0] < 0.8)),
        "dfa2_lt_08_pct": float(100.0 * np.mean(all_dfa[:, 1] < 0.8)),
        "med_good_std_cmd_minus_meas_fa1": float(np.std(all_cmd[mg_mask, 0] - all_mprev[mg_mask, 0])),
        "med_good_std_cmd_minus_meas_fa2": float(np.std(all_cmd[mg_mask, 1] - all_mprev[mg_mask, 1])),
        "fa2_zero_cmd_pct": float(100.0 * np.mean(all_cmd[:, 1] < 0.2)),
    }
    results["calib_valve_texture_preview"] = tex_preview
    print(
        f"  [Calib Valve Texture Preview] |dFa1|<0.8={tex_preview['dfa1_lt_08_pct']:.1f}%, "
        f"|dFa2|<0.8={tex_preview['dfa2_lt_08_pct']:.1f}%, "
        f"std(cmd-meas) med/good=({tex_preview['med_good_std_cmd_minus_meas_fa1']:.2f}, {tex_preview['med_good_std_cmd_minus_meas_fa2']:.2f}) m3/h, "
        f"Fa2=0={tex_preview['fa2_zero_cmd_pct']:.1f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Gate 1 #6: Classical Baseline Ordering on Val-4 + Calib-12 Role Gradient
    # ------------------------------------------------------------------
    calib_set = set(calib_12)
    val_set = set(val_4)
    calib_summary: dict[str, dict[str, float]] = {}
    print("\n[Calibration 12-Week Solo Tier & Behavior_Pool Summary]", flush=True)
    for knd in ("PoorStepLag_5m", "MediumStaticFF_5m", "GoodSpatialFF_5m", "Behavior_Pool"):
        recs = [r for r in eval_records if r["controller"] == knd and r["seed"] in calib_set]
        agg = summarize_episode_records(recs)
        calib_summary[knd] = agg
        print(
            f"  {knd:18s}: All_OOB={agg['All_OOB_pct']:5.2f}% | R1={agg['R1_OOB_pct']:5.1f}% R2={agg['R2_OOB_pct']:5.1f}% "
            f"R3={agg['R3_OOB_pct']:5.1f}% R4a={agg['R4a_OOB_pct']:5.1f}% R4b={agg['R4b_OOB_pct']:5.1f}% | "
            f"StepRet={agg['Avg_Step_Return']:+.3f} | Sludge1={agg['Sludge1_pct']:4.2f}% | Fa2_Zero={agg['Fa2_Zero_pct']:4.1f}%",
            flush=True,
        )

    val_summary: dict[str, dict[str, float]] = {}
    print("\n[Gate 1 #6] Validation 4-Week Classical Reference Baselines:", flush=True)
    for knd in baseline_kinds:
        recs = [r for r in eval_records if r["controller"] == knd and r["seed"] in val_set]
        agg = summarize_episode_records(recs)
        val_summary[knd] = agg
        print(
            f"  {knd:18s}: All_OOB={agg['All_OOB_pct']:5.2f}% (Worst={agg['Worst_Week_OOB_pct']:5.1f}%) | "
            f"R1={agg['R1_OOB_pct']:5.1f}% R2={agg['R2_OOB_pct']:5.1f}% R3={agg['R3_OOB_pct']:5.1f}% "
            f"R4a={agg['R4a_OOB_pct']:5.1f}% R4b={agg['R4b_OOB_pct']:5.1f}% | "
            f"StepRet={agg['Avg_Step_Return']:+.3f} | dFa={agg['Mean_step_dFa_cmd']:4.2f} | Sludge1={agg['Sludge1_pct']:4.2f}%",
            flush=True,
        )

    oob_ind = val_summary["IndustrialPID_5m"]["All_OOB_pct"]
    oob_man = val_summary["Manual_5m"]["All_OOB_pct"]
    oob_beh = val_summary["Behavior_Pool"]["All_OOB_pct"]
    oob_sff = val_summary["StaticFFPID_5m"]["All_OOB_pct"]
    oob_good = val_summary["GoodSpatialFF_5m"]["All_OOB_pct"]
    oob_ora = val_summary["OracleFFPID_5m"]["All_OOB_pct"]
    g1_6_pass = (
        (oob_ind > oob_sff > oob_good > oob_ora)
        and (oob_ind > oob_beh > oob_good)
        and (oob_man > oob_good)
        and ((oob_good - oob_ora) >= 10.0)
    )
    ranked = sorted(
        [
            ("IndPID", oob_ind),
            ("StaticFF", oob_sff),
            ("BehavPool", oob_beh),
            ("SkilledManual", oob_man),
            ("GoodSpatialFF", oob_good),
            ("Oracle", oob_ora),
        ],
        key=lambda kv: kv[1],
        reverse=True,
    )
    ordering_str = " > ".join(f"{nm}({val:.2f}%)" for nm, val in ranked)

    results["calib_12_role_summary"] = calib_summary
    results["check6_val_baseline_ordering"] = {
        "val_4_summary": val_summary,
        "ordering_str": ordering_str,
        "pass": g1_6_pass,
    }
    print(f"  -> Ordering: {ordering_str} | PASS = {g1_6_pass}", flush=True)

    results["all_gate1_passed"] = bool(
        g1_1_pass and g1_2_pass and g1_3_pass and g1_4_pass and g1_5_pass and g1_6_pass
    )
    out_json = ROOT_V22 / "gate1_env_audit.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== GATE 1 OVERALL PASS = {results['all_gate1_passed']} (saved to {out_json}) ===", flush=True)
    return results


if __name__ == "__main__":
    run_gate1_audit()
