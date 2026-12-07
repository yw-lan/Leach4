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
from pathlib import Path
import sys
from typing import Any
import numpy as np

from baseline_controllers import (
    ConstantFlowController,
    FeedforwardPIDController,
    IndustrialPIDController,
    ManualOperatorController,
    PureFeedforwardController,
)
from config import LeachBenchmarkConfig
from corl_algorithms.numpy_inference import NumpyOfflinePolicy
from multi_rate_env import (
    MultiRateLeachEnv,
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


def _make_baseline_ctrl(kind: str, cfg: LeachBenchmarkConfig):
    if kind in ("ConstantFlow_5m", "ConstantFlow_1m"):
        return ConstantFlowController(cfg)
    if kind in ("PureFeedforward_5m", "PureFeedforward_1m"):
        return PureFeedforwardController(cfg)
    if kind == "Manual_5m" or kind == "Manual_1m":
        return ManualOperatorController(cfg)
    if kind == "IndustrialPID_5m" or kind == "IndustrialPID_1m":
        return IndustrialPIDController(cfg)
    if kind == "FeedforwardPID_5m" or kind == "FeedforwardPID_1m":
        return FeedforwardPIDController(cfg, style="medium", exploration=False)
    if kind == "Behav_manual":
        return ManualOperatorController(cfg)
    if kind == "Behav_ind_pid":
        return IndustrialPIDController(cfg, exploration=True)
    if kind == "Behav_ff_conservative":
        return FeedforwardPIDController(cfg, style="conservative", exploration=True)
    if kind == "Behav_ff_medium":
        return FeedforwardPIDController(cfg, style="medium", exploration=True)
    if kind == "Behav_ff_aggressive":
        return FeedforwardPIDController(cfg, style="aggressive", exploration=True)
    raise ValueError(f"Unknown baseline controller kind: {kind}")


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
        fa_cmds_5m = [diag[(k + 1) * 5 - 1]["fa_cmd_m3h"] for k in range(len(diag) // 5)]
        cmd_deltas = np.abs(np.diff([ep_cfg.plant.fa_nom_m3h, *fa_cmds_5m]))
        metrics = evaluate_5min_episode_metrics(diag, obs_ret, cmd_deltas)
        out: dict[str, Any] = {"controller": ctrl_kind, "scenario": scenario, "seed": int(seed), **metrics}
        if return_trace:
            out["diagnostics"] = diag
        return out

    env = MultiRateLeachEnv(ep_cfg)
    obs, r_info = env.reset(seed=int(seed))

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
        m1_al = pc.alpha_calc_nom * pc.m_tot_nom_th
        m2_al = (1.0 - pc.alpha_calc_nom) * pc.m_tot_nom_th
        fsup_al = pc.fsup_nom_m3h
        fmix_al = pc.fmix_nom_m3h
        integ_o = 0.0
        prev_ph_t = float(env.base_env.plant.inspect_state(pc.temp_nom_c)["pH3_true"])
        cmd_deltas_o: list[float] = []
        obs_ret_o = 0.0
        a1 = 1.0 - np.exp(-5.0 / 12.0)
        a2 = 1.0 - np.exp(-5.0 / 6.0)
        while True:
            ex = env.base_env._cur_exo
            assert ex is not None
            ph_t = float(env.base_env.plant.inspect_state(ex.temp_true_c)["pH3_true"])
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
        metrics_o = evaluate_5min_episode_metrics(diag_o, obs_ret_o, cmd_deltas_o)
        out_o: dict[str, Any] = {"controller": ctrl_kind, "scenario": scenario, "seed": int(seed), **metrics_o}
        if return_trace:
            out_o["diagnostics"] = diag_o
        return out_o

    ctrl = _make_baseline_ctrl(ctrl_kind, ep_cfg)
    ctrl.reset(seed=int(seed) * 31 + 17)
    ctrl.bumpless_init(
        r_info["fa_cmd0"],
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
    metrics = evaluate_5min_episode_metrics(diag, obs_ret, cmd_deltas)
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

    while True:
        a_norm = policy.act_single(obs["flat"])
        fa_cmd = float(action_to_fa_cmd(a_norm, pc.fa_min_m3h, pc.fa_max_m3h))
        obs, r_k, term, trunc, s_info = env.step(fa_cmd)
        obs_ret += float(r_k)
        cmd_deltas.append(float(s_info["cmd_delta_m3h"]))
        if term or trunc:
            break

    diag = env.get_diagnostics()
    metrics = evaluate_5min_episode_metrics(diag, obs_ret, cmd_deltas)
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
    """Compute unweighted all-scenario, S2-S4 non-stationary, and 4:3:2:1 weighted aggregates."""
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

    return {
        "All_OOB_pct": all_oob,
        "NonStat_OOB_pct": nonstat_oob,
        "Weighted4321_OOB_pct": float(w_oob),
        "Worst_Ep_OOB_pct": float(np.max([r["OOB_pct"] for r in records])),
        "IBR_30_35_pct": float(np.mean([r["IBR_30_35_pct"] for r in records])),
        "OAR_below30_pct": float(np.mean([r["OAR_below30_pct"] for r in records])),
        "OAR_below285_pct": float(np.mean([r["OAR_below285_pct"] for r in records])),
        "UAR_above35_pct": float(np.mean([r["UAR_above35_pct"] for r in records])),
        "RMSE_325": float(np.mean([r["RMSE_325"] for r in records])),
        "Mean_step_dFa_cmd": float(np.mean([r["Mean_step_dFa_cmd"] for r in records])),
        "Sat_pct": float(np.mean([r.get("Sat_pct", 0.0) for r in records])),
        "P95_Fe3_gl": float(np.mean([r["P95_Fe3_gl"] for r in records])),
        "Mean_ZnEff_pct": float(np.mean([r["Mean_ZnEff_pct"] for r in records])),
        "Obs_Return": float(np.mean([r["Obs_Return"] for r in records])),
        **{f"{sc[:2]}_OOB_pct": scen_means.get(sc, float("nan")) for sc in (*SCENARIO_NAMES, "S5_ood_combined")},
    }
