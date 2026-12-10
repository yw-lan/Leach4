"""Pure-NumPy closed-loop episode evaluation workers (ZERO PyTorch imports).

Shared by `calibrate_5min_baselines.py`, `train_and_evaluate_corl.py`, and `tests/test_offline_corl.py`.
Because Windows `ProcessPoolExecutor` uses `spawn` and imports the module defining the worker function,
isolating all worker functions here guarantees `"torch" not in sys.modules` in every child worker.
"""
from __future__ import annotations

import os

# CRITICAL on 20-core Windows CPUs: prevent each spawned NumPy worker from reserving 20x32MB=640MB OpenBLAS arenas!
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import copy
import math
from pathlib import Path
import sys
from typing import Any
import numpy as np

from baseline_controllers import (
    ConstantFlowController,
    FeedforwardPIDController,
    GoodSpatialFF2DController,
    IndustrialPIDController,
    ManualOperatorController,
    MediumStaticFF2DController,
    PoorStepLag2DController,
    PureFeedforwardController,
    SkilledManualEventFF2DController,
    SplitBaselineController,
    WorkshopBehaviorSchedulerV22,
    apply_bidirectional_valve_overflow,
)
from config import LeachBenchmarkConfig
from corl_algorithms.numpy_inference import NumpyOfflinePolicy
from leach_plant import (
    IDX_C_H_TOT,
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
)
from multi_rate_env import (
    MultiRateLeachEnv,
    action_to_fa2d_cmd,
    action_to_fa_cmd,
    evaluate_5min_episode_metrics,
    run_1min_post_warmup_episode,
)
from offline_interface import SCENARIO_NAMES

CURVE_EVAL_SEEDS: tuple[int, ...] = (2001, 2002, 2003)
FINAL_TEST_SEEDS: tuple[int, ...] = (2004, 2005, 2006, 2007, 2008, 2009, 2010)
SCENARIO_WEIGHTS_4321: dict[str, float] = {
    "S3_multi_ou_drift": 0.40,
    "S2_acid_tank_switch": 0.30,
    "S1_stationary_grade": 0.20,
    "S4_compound_stress": 0.10,
}


def _make_baseline_ctrl(kind: str, cfg: LeachBenchmarkConfig, *, episode_seed: int = 0):
    if getattr(cfg.disturbance, "enable_v22_regime_week", False):
        if kind == "Behavior_Pool":
            return WorkshopBehaviorSchedulerV22(cfg, seed=int(episode_seed), exploration=False)
        if kind in ("Manual_5m", "PoorStepLag_5m", "SkilledManualEventFF_5m"):
            return SkilledManualEventFF2DController(cfg)
        if kind in ("StaticFFPID_5m", "MediumStaticFF_5m"):
            return MediumStaticFF2DController(cfg)
        if kind in ("GoodSpatialFF_5m", "FeedforwardPID_5m"):
            return GoodSpatialFF2DController(cfg)
        if kind == "IndustrialPID_5m":
            inner_ind = IndustrialPIDController(cfg, exploration=False)
            return SplitBaselineController(
                inner_ind,
                cfg,
                crew_bias_m3h=58.4,
                k_m3_bias=0.0,
                slow_drift_sigma_m3h=0.0,
            )

    if kind in ("ConstantFlow_5m", "ConstantFlow_1m"):
        inner = ConstantFlowController(cfg)
    elif kind in ("PureFeedforward_5m", "PureFeedforward_1m"):
        inner = PureFeedforwardController(cfg)
    elif kind in ("Manual_5m", "Manual_1m", "Behav_manual"):
        inner = ManualOperatorController(cfg)
    elif kind in ("IndustrialPID_5m", "IndustrialPID_1m"):
        inner = IndustrialPIDController(cfg)
    elif kind in ("FeedforwardPID_5m", "FeedforwardPID_1m"):
        inner = FeedforwardPIDController(cfg, style="medium", exploration=False)
    elif kind == "Behav_ind_pid":
        inner = IndustrialPIDController(cfg, exploration=True)
    elif kind == "IndPID_fast_5m":
        inner = IndustrialPIDController(cfg, gain_mult=1.65, ki_mult=1.45, exploration=False)
    elif kind == "IndPID_slow_5m":
        inner = IndustrialPIDController(cfg, gain_mult=0.45, ki_mult=0.40, exploration=False)
    elif kind == "StaticFFPID_5m":
        c2 = copy.deepcopy(cfg)
        c2.controller.v21_static_ff_mode = True
        inner = FeedforwardPIDController(c2, style="medium", exploration=False)
    elif kind == "Behav_ff_conservative":
        inner = FeedforwardPIDController(cfg, style="conservative", exploration=True)
    elif kind == "Behav_ff_medium":
        inner = FeedforwardPIDController(cfg, style="medium", exploration=True)
    elif kind == "Behav_ff_aggressive":
        inner = FeedforwardPIDController(cfg, style="aggressive", exploration=True)
    else:
        raise ValueError(f"Unknown baseline controller kind: {kind}")

    if cfg.multi_rate.act_dim == 2 or cfg.disturbance.enable_v21_dual_valve_and_m3:
        is_behav = kind.startswith("Behav_")
        return SplitBaselineController(
            inner,
            cfg,
            crew_bias_m3h=56.0,
            k_m3_bias=0.0,
            slow_drift_sigma_m3h=6.0 if is_behav else 0.0,
        )
    return inner


def run_oracle_2d_episode_loop(env: MultiRateLeachEnv, ep_cfg: LeachBenchmarkConfig) -> tuple[list[dict], float, list[float]]:
    """Privileged 2D cascade reaction-invariant Oracle (`Fa1` -> Tank 1# + `Fa2` -> Tank 2#/3# with `M3` compensation).

    Strictly isolated to post-hoc controllability upper-bound verification (never enters RL obs or dataset).
    """
    pc = ep_cfg.plant
    lo1, hi1 = pc.fa1_bounds_m3h
    lo2, hi2 = pc.fa2_bounds_m3h
    q_nom_o = pc.fa_nom_m3h + pc.fsup_nom_m3h + pc.fmix_nom_m3h

    ex0 = env.base_env._cur_exo
    temp0 = pc.temp_nom_c if ex0 is None else ex0.temp_true_c
    prev_ph_t = float(env.base_env.plant.inspect_state(temp0)["pH3_true"])
    inv_bias_o = 0.0
    cmd_deltas_o: list[float] = []
    obs_ret_o = 0.0

    while True:
        ex = env.base_env._cur_exo
        assert ex is not None
        ph_t = float(env.base_env.plant.inspect_state(ex.temp_true_c)["pH3_true"])
        st = env.base_env.plant.state
        x1, x2, x3 = st[0], st[1], st[2]

        inv1 = (
            float(x1[IDX_C_H_TOT])
            - (2.0 / M_ZNO) * float(x1[IDX_S_ZNO_F] + x1[IDX_S_ZNO_S])
            - (6.0 / M_FE2O3) * float(x1[IDX_S_FEOX])
            - (3.0 / M_FEOH3) * float(x1[IDX_S_FEOH3])
        )
        inv2 = (
            float(x2[IDX_C_H_TOT])
            - (2.0 / M_ZNO) * float(x2[IDX_S_ZNO_F] + x2[IDX_S_ZNO_S])
            - (6.0 / M_FE2O3) * float(x2[IDX_S_FEOX])
            - (3.0 / M_FEOH3) * float(x2[IDX_S_FEOH3])
        )

        # 1. Exact Tank-3# target proton balance C_H_tot*(pH = 3.25)
        h_tgt = (10.0 ** (-ep_cfg.controller.target_ph)) / pc.gamma_h
        dt_k = ex.temp_true_c - pc.temp_nom_c
        ka2 = pc.ka2_ref * math.exp(-0.012 * dt_k)
        kw = pc.kw_ref * math.exp(0.038 * dt_k)
        kh_zn = pc.kh_zn_ref * math.exp(0.045 * dt_k)
        b_so4 = pc.f_free_so4 * max(float(x3[IDX_C_SO4]), 0.05)
        k_eff = kw + kh_zn * (max(float(x3[IDX_C_ZN]), 0.0) / M_ZN)
        ch_star = h_tgt + (b_so4 * h_tgt) / (ka2 + h_tgt) - k_eff / h_tgt

        q_cur = max(180.0, float(env.base_env._prev_fa_exec) + ex.fsup_true_m3h + ex.fmix_true_m3h)
        q_min = q_cur / 60.0
        q_ratio = q_cur / q_nom_o
        vol_ratio = sum(env.base_env.plant.eff_volumes_m3) / sum(pc.tank_volumes_m3)

        # Feedforward unreacted ZnO residual in Tank 3# (from M1+M2 multi-tank tail + M3 single-tank incomplete slow ZnO)
        w_zn_ox = max(0.01, pc.w_zn_tot * ex.beta_sol_true - pc.w_zn_sulf)
        w_zno_act = w_zn_ox * (M_ZNO / M_ZN)
        s_zno_12_est = (
            1.55
            * (q_ratio ** 1.55)
            * ((1.0 - ex.theta_fast_true) / 0.30)
            / max(0.45, ex.mult_slow_true * env.base_env.plant.k_kin_mult * vol_ratio)
        )
        m3_kg_min = ex.m3_true_th * (1000.0 / 60.0)
        unreact_frac_m3 = 0.07 * ex.theta_fast_true + 0.52 * (1.0 - ex.theta_fast_true) / max(
            0.55, ex.mult_slow_true * env.base_env.plant.k_kin_mult
        )
        s_zno_m3_est = (m3_kg_min * w_zno_act / max(3.0, q_min)) * unreact_frac_m3
        inv3_sp_ff = ch_star - (2.0 / M_ZNO) * (s_zno_12_est + s_zno_m3_est) - 0.014

        err_t = ph_t - ep_cfg.controller.target_ph
        dph_t = (ph_t - prev_ph_t) / 5.0
        prev_ph_t = ph_t
        err_int_o = 0.0 if abs(err_t) <= 0.016 else math.copysign(abs(err_t) - 0.016, err_t)
        inv_bias_o = float(np.clip(inv_bias_o + 0.0085 * err_int_o, -0.20, 0.20))
        inv3_sp = inv3_sp_ff + inv_bias_o + 0.052 * err_t + 0.28 * dph_t

        # 2. Exact Tank-3# solid invariant sink from M3 -> required Tank-2# outlet invariant inv2_sp
        spec_solid_inv = 2.0 * w_zno_act / M_ZNO + 6.0 * pc.w_fe2o3_react / M_FE2O3
        j_solid_3 = -m3_kg_min * spec_solid_inv
        inv2_sp = inv3_sp - j_solid_3 / max(3.0, q_min)

        # 3. Cascade allocation between Tank 1# primary valve (Fa1) and Tank 2# fast trim valve (Fa2)
        m1_kg_min = ex.m1_true_th * (1000.0 / 60.0)
        m2_kg_min = ex.m2_true_th * (1000.0 / 60.0)
        j_solid_1 = -m1_kg_min * spec_solid_inv
        j_solid_2 = -m2_kg_min * spec_solid_inv
        j_solid_tot = j_solid_1 + j_solid_2 + j_solid_3

        q_sup = ex.fsup_true_m3h / 60.0
        q_mix = ex.fmix_true_m3h / 60.0
        q_unm = max(0.0, ex.f_unmeas_true_m3h) / 60.0
        q_base1 = q_sup + q_mix + q_unm
        ch_fa = 2.0 * ex.cf_true_gl / M_H2SO4
        ch_sup = 2.0 * ex.csup_true_gl / M_H2SO4
        ch_mix = 2.0 * ex.cmix_true_gl / M_H2SO4
        ch_unm = 2.0 * ep_cfg.disturbance.cf_unmeas_gl / M_H2SO4
        j_liq_1 = q_sup * ch_sup + q_mix * ch_mix + q_unm * ch_unm

        den_tot = max(0.5, ch_fa - inv3_sp)
        num_tot = q_base1 * inv3_sp - (j_liq_1 + j_solid_tot)
        fa_tot_ss = float(np.clip((num_tot / den_tot) * 60.0, lo1 + lo2, hi1 + hi2))

        # Target ~70-74% primary share on Fa1 (synced to fa1_min_acid_ore_ratio + 0.05 anti-sludge floor)
        is_v22_o = bool(getattr(ep_cfg.disturbance, "enable_v22_regime_week", False))
        min_ore_o = (float(ep_cfg.multi_rate.fa1_min_acid_ore_ratio) + 0.05) if is_v22_o else 1.62
        max_r2_o = float(ep_cfg.multi_rate.fa2_split_comfort_max) if is_v22_o else 0.41
        f1_floor = max(lo1, min_ore_o * ex.m1_true_th)
        f1_ss_tgt = float(np.clip(max(f1_floor, 0.72 * fa_tot_ss - 1.4 * ex.m3_true_th), lo1, hi1))
        q_fa1_ss = f1_ss_tgt / 60.0
        q1_ss = max(2.5, q_base1 + q_fa1_ss)
        inv1_sp = (j_liq_1 + q_fa1_ss * ch_fa + j_solid_1) / q1_ss

        # Loop 1: Fa1 stabilizes Tank-1# invariant inv1 -> inv1_sp
        den1 = max(0.5, ch_fa - inv1_sp)
        fa1_fb = ((inv1_sp - inv1) * (q1_ss * 60.0) / den1) * 1.45
        fa1_prov = f1_ss_tgt + fa1_fb

        # Loop 2: Given actual Tank-1# state inv1 overflowing into Tank 2#, solve Fa2 for inv2 -> inv2_sp
        q_fa1_act = max(lo1, min(hi1, fa1_prov)) / 60.0
        q1_act = q_base1 + q_fa1_act
        den2 = max(0.5, ch_fa - inv2_sp)
        num2 = q1_act * (inv2_sp - inv1) - j_solid_2
        fa2_ff = (num2 / den2) * 60.0
        fa2_fb = ((inv2_sp - inv2) * q_cur / den2) * 2.35
        fa2_prov = fa2_ff + fa2_fb

        # Respect observable secondary comfort cap synced to config unless fast cut/boost demands otherwise
        tot_prov = max(1.0, fa1_prov + fa2_prov)
        if fa2_prov > max_r2_o * tot_prov and abs(err_t) < 0.12:
            shift_1 = fa2_prov - max_r2_o * tot_prov
            fa2_prov -= shift_1
            fa1_prov += shift_1
        if fa1_prov < f1_floor and (fa1_prov + fa2_prov) > f1_floor:
            need = min(f1_floor - fa1_prov, max(0.0, fa2_prov))
            fa1_prov += need
            fa2_prov -= need

        f1_cmd, f2_cmd = apply_bidirectional_valve_overflow(fa1_prov, fa2_prov, (lo1, hi1), (lo2, hi2))
        if f2_cmd < ep_cfg.instrument.fa2_zero_seat_m3h:
            f1_cmd = float(np.clip(f1_cmd + f2_cmd, lo1, hi1))
            f2_cmd = 0.0

        obs, r_k, term, trunc, s_info = env.step(np.array([f1_cmd, f2_cmd], dtype=np.float32))
        obs_ret_o += float(r_k)
        cmd_deltas_o.append(float(s_info["cmd_delta_m3h"]))
        if term or trunc:
            break

    return env.get_diagnostics(), obs_ret_o, cmd_deltas_o


def run_single_5min_baseline_episode(
    cfg: LeachBenchmarkConfig,
    ctrl_kind: str,
    scenario: str,
    seed: int,
    *,
    return_trace: bool = False,
) -> dict[str, Any]:
    ep_cfg = copy.deepcopy(cfg)
    ep_cfg.disturbance.scenario = scenario  # type: ignore[assignment]

    if ctrl_kind.endswith("_1m"):
        ctrl = _make_baseline_ctrl(ctrl_kind, ep_cfg)
        ctrl.reset(seed=int(seed) * 31 + 17)
        diag, obs_ret = run_1min_post_warmup_episode(ep_cfg, ctrl, seed=int(seed))
        pc = ep_cfg.plant
        if ep_cfg.multi_rate.act_dim == 2 or ep_cfg.disturbance.enable_v21_dual_valve_and_m3:
            fa1_5m = [diag[(k + 1) * 5 - 1]["fa1_cmd_m3h"] for k in range(len(diag) // 5)]
            fa2_5m = [diag[(k + 1) * 5 - 1]["fa2_cmd_m3h"] for k in range(len(diag) // 5)]
            f1_0 = float(diag[0].get("fa1_cmd0_m3h", pc.alpha_acid_nom * pc.fa_nom_m3h))
            f2_0 = float(diag[0].get("fa2_cmd0_m3h", (1.0 - pc.alpha_acid_nom) * pc.fa_nom_m3h))
            cmd_deltas = np.abs(np.diff([f1_0, *fa1_5m])) + np.abs(np.diff([f2_0, *fa2_5m]))
        else:
            fa_cmds_5m = [diag[(k + 1) * 5 - 1]["fa_cmd_m3h"] for k in range(len(diag) // 5)]
            fa0_ref = (
                float(diag[0].get("fa_cmd0_m3h", pc.fa_nom_m3h))
                if ep_cfg.disturbance.enable_v21_wide_regimes
                else pc.fa_nom_m3h
            )
            cmd_deltas = np.abs(np.diff([fa0_ref, *fa_cmds_5m]))
        metrics = evaluate_5min_episode_metrics(
            diag,
            obs_ret,
            cmd_deltas,
            fa_min_m3h=pc.fa_min_m3h,
            fa_max_m3h=pc.fa_max_m3h,
            fa1_bounds_m3h=pc.fa1_bounds_m3h,
            fa2_bounds_m3h=pc.fa2_bounds_m3h,
        )
        out: dict[str, Any] = {"controller": ctrl_kind, "scenario": scenario, "seed": int(seed), **metrics}
        if return_trace:
            out["diagnostics"] = diag
        return out

    env = MultiRateLeachEnv(ep_cfg)
    obs, r_info = env.reset(seed=int(seed))

    if ctrl_kind in ("OracleFFPID_5m", "OracleFFPID_2D_5m") and (
        ctrl_kind == "OracleFFPID_2D_5m" or ep_cfg.disturbance.enable_v21_dual_valve_and_m3
    ):
        pc = ep_cfg.plant
        diag_o, obs_ret_o, cmd_deltas_o = run_oracle_2d_episode_loop(env, ep_cfg)
        metrics_o = evaluate_5min_episode_metrics(
            diag_o,
            obs_ret_o,
            cmd_deltas_o,
            fa_min_m3h=pc.fa_min_m3h,
            fa_max_m3h=pc.fa_max_m3h,
            fa1_bounds_m3h=pc.fa1_bounds_m3h,
            fa2_bounds_m3h=pc.fa2_bounds_m3h,
        )
        out_o2d: dict[str, Any] = {"controller": ctrl_kind, "scenario": scenario, "seed": int(seed), **metrics_o}
        if return_trace:
            out_o2d["diagnostics"] = diag_o
        return out_o2d

    if ctrl_kind == "OracleFFPID_5m":
        # Privileged physical controllability lower-bound reference (strictly isolated to post-hoc eval)
        pc = ep_cfg.plant
        c_res = 0.81
        csup_nom_eff = pc.csup_nom_gl + pc.csup_fe_hydrolysis_equiv_gl
        nom_net_acid = (
            pc.fa_nom_m3h * (pc.cf_nom_gl - c_res)
            + pc.fsup_nom_m3h * (csup_nom_eff - c_res)
            + pc.fmix_nom_m3h * (pc.cmix_nom_gl - c_res)
        )
        k_acid_per_sol_zn = nom_net_acid / (pc.m_tot_nom_th * pc.beta_sol_nom)
        m1_al = float(env.base_env._cur_exo.m1_true_th) if (ep_cfg.disturbance.enable_v21_wide_regimes and env.base_env._cur_exo is not None) else (pc.alpha_calc_nom * pc.m_tot_nom_th)
        m2_al = float(env.base_env._cur_exo.m2_true_th) if (ep_cfg.disturbance.enable_v21_wide_regimes and env.base_env._cur_exo is not None) else ((1.0 - pc.alpha_calc_nom) * pc.m_tot_nom_th)
        fsup_al = float(env.base_env._cur_exo.fsup_true_m3h) if (ep_cfg.disturbance.enable_v21_wide_regimes and env.base_env._cur_exo is not None) else pc.fsup_nom_m3h
        fmix_al = float(env.base_env._cur_exo.fmix_true_m3h) if (ep_cfg.disturbance.enable_v21_wide_regimes and env.base_env._cur_exo is not None) else pc.fmix_nom_m3h
        integ_o = 0.0
        prev_ph_t = float(env.base_env.plant.inspect_state(pc.temp_nom_c)["pH3_true"])
        cmd_deltas_o: list[float] = []
        obs_ret_o = 0.0
        q_nom_o = pc.fa_nom_m3h + pc.fsup_nom_m3h + pc.fmix_nom_m3h
        is_v21_o = bool(ep_cfg.disturbance.enable_v21_wide_regimes)
        inv_bias_o = 0.0
        while True:
            ex = env.base_env._cur_exo
            assert ex is not None
            ph_t = float(env.base_env.plant.inspect_state(ex.temp_true_c)["pH3_true"])
            if is_v21_o:
                # Privileged reaction-invariant Tank-2/Tank-3 cascade Oracle (strictly post-hoc controllability ceiling).
                # Exact chemical invariant I = C_H_tot - (2/M_ZNO)*(S_ZnO_f+S_ZnO_s) - (6/M_FE2O3)*S_FeOx - (3/M_FEOH3)*S_FeOH3
                # has identically zero reaction source across Tanks 1#-3# (eliminating Tank 2->3 lag and slow-ZnO mismatch).
                st = env.base_env.plant.state
                x2, x3 = st[1], st[2]
                inv2 = (
                    float(x2[IDX_C_H_TOT])
                    - (2.0 / M_ZNO) * float(x2[IDX_S_ZNO_F] + x2[IDX_S_ZNO_S])
                    - (6.0 / M_FE2O3) * float(x2[IDX_S_FEOX])
                    - (3.0 / M_FEOH3) * float(x2[IDX_S_FEOH3])
                )
                # Exact proton balance C_H_tot*(target_ph) in Tank 3#
                h_tgt = (10.0 ** (-ep_cfg.controller.target_ph)) / pc.gamma_h
                dt_k = ex.temp_true_c - pc.temp_nom_c
                ka2 = pc.ka2_ref * math.exp(-0.012 * dt_k)
                kw = pc.kw_ref * math.exp(0.038 * dt_k)
                kh_zn = pc.kh_zn_ref * math.exp(0.045 * dt_k)
                b_so4 = pc.f_free_so4 * max(float(x3[IDX_C_SO4]), 0.05)
                k_eff = kw + kh_zn * (max(float(x3[IDX_C_ZN]), 0.0) / M_ZN)
                ch_star = h_tgt + (b_so4 * h_tgt) / (ka2 + h_tgt) - k_eff / h_tgt

                q_cur = max(180.0, float(env.base_env._prev_fa_exec) + ex.fsup_true_m3h + ex.fmix_true_m3h)
                q_ratio = q_cur / q_nom_o
                vol_ratio = sum(env.base_env.plant.eff_volumes_m3) / sum(pc.tank_volumes_m3)
                # Feedforward unreacted slow-ZnO carryover estimate (no current-pH positive feedback)
                s_zno_s_est = (
                    1.6
                    * (q_ratio ** 1.6)
                    * ((1.0 - ex.theta_fast_true) / 0.30)
                    / max(0.45, ex.mult_slow_true * env.base_env.plant.k_kin_mult * vol_ratio)
                )
                inv_sp_ff = ch_star - (2.0 / M_ZNO) * s_zno_s_est - 0.015

                err_t = ph_t - ep_cfg.controller.target_ph
                dph_t = (ph_t - prev_ph_t) / 5.0
                prev_ph_t = ph_t
                # Continuous soft-deadzone on outer bias prevents tiny stick-slip hunting against valve stiction
                err_int_o = 0.0 if abs(err_t) <= 0.018 else math.copysign(abs(err_t) - 0.018, err_t)
                inv_bias_o = float(np.clip(inv_bias_o + 0.008 * err_int_o, -0.18, 0.18))
                inv_sp = inv_sp_ff + inv_bias_o + 0.050 * err_t + 0.30 * dph_t

                w_zn_ox = max(0.01, pc.w_zn_tot * ex.beta_sol_true - pc.w_zn_sulf)
                w_zno_act = w_zn_ox * (M_ZNO / M_ZN)
                m_tot_kg_min = (ex.m1_true_th + ex.m2_true_th + ex.m3_true_th) * (1000.0 / 60.0)
                j_solid_inv = -m_tot_kg_min * (2.0 * w_zno_act / M_ZNO + 6.0 * pc.w_fe2o3_react / M_FE2O3)
                q_sup = ex.fsup_true_m3h / 60.0
                q_mix = ex.fmix_true_m3h / 60.0
                q_unm = max(0.0, ex.f_unmeas_true_m3h) / 60.0
                ch_fa = 2.0 * ex.cf_true_gl / M_H2SO4
                ch_sup = 2.0 * ex.csup_true_gl / M_H2SO4
                ch_mix = 2.0 * ex.cmix_true_gl / M_H2SO4
                ch_unm = 2.0 * ep_cfg.disturbance.cf_unmeas_gl / M_H2SO4
                num = (q_sup + q_mix + q_unm) * inv_sp - (q_sup * ch_sup + q_mix * ch_mix + q_unm * ch_unm + j_solid_inv)
                den = max(0.5, ch_fa - inv_sp)
                fa_ff_true = (num / den) * 60.0
                fa_fb_inv = ((inv_sp - inv2) * q_cur / den) * 2.5
                fa_cmd = float(np.clip(fa_ff_true + fa_fb_inv, pc.fa_min_m3h, pc.fa_max_m3h))
            else:
                a1 = 1.0 - np.exp(-5.0 / 12.0)
                a2 = 1.0 - np.exp(-5.0 / 6.0)
                m1_al += a1 * (ex.m1_true_th * (ex.beta_sol_true / pc.beta_sol_nom) - m1_al)
                m2_al += a2 * (ex.m2_true_th * (ex.beta_sol_true / pc.beta_sol_nom) - m2_al)
                fe_hyd_cur = (
                    pc.csup_fe_hydrolysis_equiv_gl * max(0.0, ex.fe3_sup_true_gl - 0.85) / max(0.2, pc.fe3_sup_gl - 0.85)
                    if pc.csup_fe_hydrolysis_equiv_gl > 0.0
                    else 0.0
                )
                fsup_al += a1 * (ex.fsup_true_m3h * ((ex.csup_true_gl + fe_hyd_cur - c_res) / max(1.0, csup_nom_eff - c_res)) - fsup_al)
                fmix_al += a1 * (ex.fmix_true_m3h * ((ex.cmix_true_gl - c_res) / max(0.2, pc.cmix_nom_gl - c_res)) - fmix_al)
                req_net = (
                    k_acid_per_sol_zn * pc.beta_sol_nom * (m1_al + m2_al)
                    - (csup_nom_eff - c_res) * fsup_al
                    - (pc.cmix_nom_gl - c_res) * fmix_al
                    - ex.f_unmeas_true_m3h * (ep_cfg.disturbance.cf_unmeas_gl - c_res)
                )
                fa_ff_true = req_net / max(50.0, ex.cf_true_gl - c_res)
                err_t = ph_t - ep_cfg.controller.target_ph
                dph_t = (ph_t - prev_ph_t) / 5.0
                prev_ph_t = ph_t
                integ_o = float(np.clip(integ_o + 2.2 * err_t, -35.0, 35.0))
                fa_cmd = float(np.clip(fa_ff_true + 42.0 * err_t + 160.0 * dph_t + integ_o, pc.fa_min_m3h, pc.fa_max_m3h))
            obs, r_k, term, trunc, s_info = env.step(fa_cmd)
            obs_ret_o += float(r_k)
            cmd_deltas_o.append(float(s_info["cmd_delta_m3h"]))
            if term or trunc:
                break
        diag_o = env.get_diagnostics()
        metrics_o = evaluate_5min_episode_metrics(
            diag_o, obs_ret_o, cmd_deltas_o, fa_min_m3h=pc.fa_min_m3h, fa_max_m3h=pc.fa_max_m3h
        )
        out_o: dict[str, Any] = {"controller": ctrl_kind, "scenario": scenario, "seed": int(seed), **metrics_o}
        if return_trace:
            out_o["diagnostics"] = diag_o
        return out_o

    ctrl = _make_baseline_ctrl(ctrl_kind, ep_cfg, episode_seed=int(seed))
    if isinstance(ctrl, WorkshopBehaviorSchedulerV22):
        ctrl.reset(seed=int(seed))
    else:
        ctrl.reset(seed=int(seed) * 31 + 17)
    init_cmd = r_info["fa2d_cmd0"] if env.act_dim == 2 else r_info["fa_cmd0"]
    ctrl.bumpless_init(
        init_cmd,
        r_info["obs_1min"],
        r_info["warmup_obs_1min_seq"],
        dt_min_ref=env.decision_minutes,
    )

    cur_obs_1min = r_info["obs_1min"]
    cmd_deltas: list[float] = []
    obs_ret = 0.0
    while True:
        fa_cmd = ctrl.decide(cur_obs_1min, dt_min=env.decision_minutes)
        obs, r_k, term, trunc, s_info = env.step(fa_cmd)
        obs_ret += float(r_k)
        cmd_deltas.append(float(s_info["cmd_delta_m3h"]))
        for o1 in s_info["obs_1min_seq"]:
            ctrl.observe_minute(o1)
        cur_obs_1min = s_info["obs_1min"]
        if term or trunc:
            break

    diag = env.get_diagnostics()
    pc = ep_cfg.plant
    metrics = evaluate_5min_episode_metrics(
        diag,
        obs_ret,
        cmd_deltas,
        fa_min_m3h=pc.fa_min_m3h,
        fa_max_m3h=pc.fa_max_m3h,
        fa1_bounds_m3h=pc.fa1_bounds_m3h,
        fa2_bounds_m3h=pc.fa2_bounds_m3h,
    )
    out = {"controller": ctrl_kind, "scenario": scenario, "seed": int(seed), **metrics}
    if return_trace:
        out["diagnostics"] = diag
    return out


def eval_baseline_worker(payload: tuple[LeachBenchmarkConfig, str, str, int, bool]) -> dict[str, Any]:
    if "torch" in sys.modules and getattr(sys.modules["torch"], "__file__", None) is not None:
        # Allowed only when called in-process (max_workers=1); spawned workers never import torch.
        pass
    cfg, ctrl_kind, scenario, seed, return_trace = payload
    return run_single_5min_baseline_episode(cfg, ctrl_kind, scenario, seed, return_trace=return_trace)


def eval_numpy_policy_episode_worker(
    payload: tuple[str, LeachBenchmarkConfig, str, int, int, bool],
) -> dict[str, Any]:
    """Subprocess worker: loads `.npz` NumPy policy (~300 KB) and evaluates one 48h episode."""
    assert "torch" not in sys.modules, "Guardrail violation: evaluation subprocess must NEVER import torch!"
    npz_path, base_cfg, scenario, eval_seed, train_seed, return_trace = payload

    policy = NumpyOfflinePolicy.load_npz(npz_path)
    scen_idx = SCENARIO_NAMES.index(scenario) if scenario in SCENARIO_NAMES else 4
    policy.reset_rng(int(eval_seed) * 1009 + int(train_seed) * 131 + scen_idx * 17 + 7)

    ep_cfg = copy.deepcopy(base_cfg)
    ep_cfg.disturbance.scenario = scenario  # type: ignore[assignment]
    env = MultiRateLeachEnv(ep_cfg)
    obs, _ = env.reset(seed=int(eval_seed))

    pc = ep_cfg.plant
    cmd_deltas: list[float] = []
    obs_ret = 0.0

    pol_obs_dim = int(policy.obs_mean.shape[0])
    if pol_obs_dim > env.obs_channels * env.window_len or pol_obs_dim % env.obs_channels != 0:
        raise ValueError(
            f"Policy obs_dim={pol_obs_dim} incompatible with env window ({env.window_len} x {env.obs_channels})."
        )

    while True:
        obs_flat = obs["flat"]
        obs_in = obs_flat[-pol_obs_dim:] if pol_obs_dim < obs_flat.shape[0] else obs_flat
        if env.act_dim == 2:
            a_vec = policy.act_vec(obs_in)
            fa_cmd: float | np.ndarray = action_to_fa2d_cmd(a_vec, pc.fa1_bounds_m3h, pc.fa2_bounds_m3h)
        else:
            a_norm = policy.act_single(obs_in)
            fa_cmd = float(action_to_fa_cmd(a_norm, pc.fa_min_m3h, pc.fa_max_m3h))
        obs, r_k, term, trunc, s_info = env.step(fa_cmd)
        obs_ret += float(r_k)
        cmd_deltas.append(float(s_info["cmd_delta_m3h"]))
        if term or trunc:
            break

    diag = env.get_diagnostics()
    pc = ep_cfg.plant
    metrics = evaluate_5min_episode_metrics(
        diag,
        obs_ret,
        cmd_deltas,
        fa_min_m3h=pc.fa_min_m3h,
        fa_max_m3h=pc.fa_max_m3h,
        fa1_bounds_m3h=pc.fa1_bounds_m3h,
        fa2_bounds_m3h=pc.fa2_bounds_m3h,
    )
    out: dict[str, Any] = {
        "algo": policy.algo,
        "train_seed": int(train_seed),
        "scenario": scenario,
        "seed": int(eval_seed),
        **metrics,
    }
    if return_trace:
        out["diagnostics"] = diag
    return out


def summarize_episode_records(records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute cross-episode aggregates with strict dwell-minute weighting for per-regime OOB%."""
    all_oob = float(np.mean([r["OOB_pct"] for r in records]))
    nonstat = [r for r in records if r["scenario"] != "S1_stationary_grade"]
    nonstat_oob = float(np.mean([r["OOB_pct"] for r in nonstat])) if nonstat else all_oob

    scen_means: dict[str, float] = {}
    for sc in (*SCENARIO_NAMES, "S5_ood_combined"):
        sub = [r["OOB_pct"] for r in records if r["scenario"] == sc]
        if sub:
            scen_means[sc] = float(np.mean(sub))
    denom_w = sum(SCENARIO_WEIGHTS_4321[sc] for sc in SCENARIO_NAMES if sc in scen_means)
    if denom_w > 0.0:
        w_oob = sum(SCENARIO_WEIGHTS_4321[sc] * scen_means[sc] for sc in SCENARIO_NAMES if sc in scen_means) / denom_w
    else:
        w_oob = all_oob

    # Strict cross-week minute-weighted regime & wake OOB% (weeks with 0 dwell minutes contribute 0 to both num and den)
    reg_agg: dict[str, float] = {}
    for rk in ("R1", "R2", "R3", "R4", "R4a", "R4b", "Transient", "Steady", "HighLoad", "IsoWake", "HiddenWake", "FeedWake"):
        tot_m = float(sum(float(r.get(f"{rk}_min", 0.0)) for r in records))
        tot_o = float(sum(float(r.get(f"{rk}_oob_min", 0.0)) for r in records))
        reg_agg[f"{rk}_OOB_pct"] = (100.0 * tot_o / tot_m) if tot_m > 0.0 else float("nan")
        reg_agg[f"{rk}_hours_total"] = tot_m / 60.0

    worst_oob = float(np.max([r["OOB_pct"] for r in records]))
    return {
        "All_OOB_pct": all_oob,
        "NonStat_OOB_pct": nonstat_oob,
        "Weighted4321_OOB_pct": float(w_oob),
        "Worst_Ep_OOB_pct": worst_oob,
        "Worst_Week_OOB_pct": worst_oob,
        **reg_agg,
        "IBR_30_35_pct": float(np.mean([r["IBR_30_35_pct"] for r in records])),
        "OAR_below30_pct": float(np.mean([r["OAR_below30_pct"] for r in records])),
        "OAR_below285_pct": float(np.mean([r["OAR_below285_pct"] for r in records])),
        "OAR_below280_pct": float(np.mean([r.get("OAR_below280_pct", 0.0) for r in records])),
        "OAR_below250_pct": float(np.mean([r.get("OAR_below250_pct", 0.0) for r in records])),
        "UAR_above35_pct": float(np.mean([r["UAR_above35_pct"] for r in records])),
        "Max_OOB_Run_min": float(np.max([r.get("Max_OOB_Run_min", 0.0) for r in records])),
        "Mean_Max_OOB_Run_min": float(np.mean([r.get("Max_OOB_Run_min", 0.0) for r in records])),
        "Max_OverAcid_Run_min": float(np.max([r.get("Max_OverAcid_Run_min", 0.0) for r in records])),
        "Actuator_Track_MAE_m3h": float(np.mean([r.get("Actuator_Track_MAE_m3h", 0.0) for r in records])),
        "RMSE_325": float(np.mean([r["RMSE_325"] for r in records])),
        "Mean_step_dFa_cmd": float(np.mean([r["Mean_step_dFa_cmd"] for r in records])),
        "Sat_pct": float(np.mean([r.get("Sat_pct", 0.0) for r in records])),
        "Fa1_Sat_pct": float(np.mean([r.get("Fa1_Sat_pct", 0.0) for r in records])),
        "Fa2_HighSat_pct": float(np.mean([r.get("Fa2_HighSat_pct", 0.0) for r in records])),
        "IsoShift_OOB_pct": float(np.mean([r.get("IsoShift_OOB_pct", 0.0) for r in records])),
        "Sludge1_pct": float(np.mean([r.get("Sludge1_pct", 0.0) for r in records])),
        "Fa1_Share_mean": float(np.mean([r.get("Fa1_Share_mean", 0.72) for r in records])),
        "Fa2_Zero_pct": float(np.mean([r.get("Fa2_Zero_pct", 0.0) for r in records])),
        "Unleached_ZnO3_gl": float(np.mean([r.get("Unleached_ZnO3_gl", 0.0) for r in records])),
        "P95_Fe3_gl": float(np.mean([r["P95_Fe3_gl"] for r in records])),
        "Mean_ZnEff_pct": float(np.mean([r["Mean_ZnEff_pct"] for r in records])),
        "Obs_Return": float(np.mean([r["Obs_Return"] for r in records])),
        "Avg_Step_Return": float(np.mean([r.get("Avg_Step_Return", r["Obs_Return"] / 1440.0) for r in records])),
        **{f"{sc[:2]}_OOB_pct": scen_means.get(sc, float("nan")) for sc in (*SCENARIO_NAMES, "S5_ood_combined")},
    }
