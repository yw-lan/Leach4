"""Pure-NumPy 12-worker parallel collector for the fixed 5-minute offline RL dataset.

Generates:
    - `datasets/zhuye_leach_mixed.npz`             (N = 115,200 transitions, zero oracle leakage)
    - `datasets/zhuye_leach_mixed.metadata.json`   (SHA-256 + audit summary + config snapshot)
    - `datasets/zhuye_leach_mixed_diagnostics.npz` (privileged true pH/Fe3+/Cf summary, isolated)
    - `figs/fig7_dataset_coverage.png`             (4-panel dataset coverage & composition figure)

Composition (V3.1 Section II.4):
    - Scenarios (4:3:2:1 across 50 seed groups 1000..1049):
        * S3_multi_ou_drift   : seeds 1000..1019 (20 seeds x 4 policies = 80 episodes, 40%)
        * S2_acid_tank_switch : seeds 1020..1034 (15 seeds x 4 policies = 60 episodes, 30%)
        * S1_stationary_grade : seeds 1035..1044 (10 seeds x 4 policies = 40 episodes, 20%)
        * S4_compound_stress  : seeds 1045..1049 ( 5 seeds x 4 policies = 20 episodes, 10%)
    - Behavior policies (25% each = 50 episodes each):
        * manual, ff_conservative, ff_medium, ff_aggressive
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import numpy as np

from collections import deque

from baseline_controllers import (
    BEHAVIOR_ROLES_2D,
    BEHAVIOR_ROLES_V22,
    FeedforwardPIDController,
    HomologousCascadeBehaviorV25,
    IndustrialPIDController,
    ManualOperatorController,
    OffLogLimsSimulatorV25,
    WorkshopBehaviorScheduler2D,
    WorkshopBehaviorSchedulerV22,
)
from config import LeachBenchmarkConfig, ScenarioName, make_v22_2d_config, make_v25_2d_config, make_v2_config
from multi_rate_env import (
    MultiRateLeachEnv,
    action_to_fa2d_cmd,
    action_to_fa_cmd,
    evaluate_5min_episode_metrics,
    fa2d_cmd_to_action,
    fa_cmd_to_action,
)
from offline_interface import (
    BEHAVIOR_POLICY_NAMES,
    SCENARIO_NAMES,
    V2_BEHAVIOR_POLICY_NAMES,
    V21_2D_BEHAVIOR_POLICY_NAMES,
    V21_BEHAVIOR_POLICY_NAMES,
    V22_2D_BEHAVIOR_POLICY_NAMES,
    save_offline_dataset_and_metadata,
)
from seed_manifest import load_seed_manifest


def build_collection_schedule(*, scale_factor: int = 1) -> list[dict[str, Any]]:
    """Build deterministic 200-episode collection schedule (or scaled down when scale_factor > 1).

    `scale_factor=1` -> full 50 seeds x 4 policies = 200 episodes (4:3:2:1).
    `scale_factor=5` -> 10 seeds x 4 policies = 40 episodes (still exact 4:3:2:1 & 25%x4).
    """
    if 5 % scale_factor != 0:
        raise ValueError("scale_factor must divide 5 (i.e. 1 or 5) to preserve exact 4:3:2:1 ratio.")

    n_s3 = 20 // scale_factor
    n_s2 = 15 // scale_factor
    n_s1 = 10 // scale_factor
    n_s4 = 5 // scale_factor

    seed_blocks: list[tuple[ScenarioName, range]] = [
        ("S3_multi_ou_drift", range(1000, 1000 + n_s3)),
        ("S2_acid_tank_switch", range(1020, 1020 + n_s2)),
        ("S1_stationary_grade", range(1035, 1035 + n_s1)),
        ("S4_compound_stress", range(1045, 1045 + n_s4)),
    ]

    scen_to_id = {name: idx for idx, name in enumerate(SCENARIO_NAMES)}
    pol_to_id = {name: idx for idx, name in enumerate(BEHAVIOR_POLICY_NAMES)}

    tasks: list[dict[str, Any]] = []
    ep_id = 0
    for scen, s_range in seed_blocks:
        for c_seed in s_range:
            for pol_name in BEHAVIOR_POLICY_NAMES:
                tasks.append(
                    {
                        "episode_id": ep_id,
                        "scenario": scen,
                        "scenario_id": scen_to_id[scen],
                        "policy_name": pol_name,
                        "policy_id": pol_to_id[pol_name],
                        "collect_seed": int(c_seed),
                    }
                )
                ep_id += 1
    return tasks


def build_v2_collection_schedule(*, scale_factor: int = 1) -> list[dict[str, Any]]:
    """Build V2 200-independent-seed schedule (1000..1199) with 6 x 8h shift rotation across 5 policies.

    Each 48h episode (`576` steps) is split into 6 shifts of 8h (`96` steps). Total 1,200 shifts (at scale=1)
    are balanced exactly 20% each (240 shifts) across `V2_BEHAVIOR_POLICY_NAMES`.
    """
    if 20 % scale_factor != 0:
        raise ValueError("scale_factor must divide 20 (e.g., 1, 2, 4, 5, 10, 20) to preserve exact 4:3:2:1.")

    n_s3 = 80 // scale_factor
    n_s2 = 60 // scale_factor
    n_s1 = 40 // scale_factor
    n_s4 = 20 // scale_factor

    seed_blocks: list[tuple[ScenarioName, range]] = [
        ("S3_multi_ou_drift", range(1000, 1000 + n_s3)),
        ("S2_acid_tank_switch", range(1080, 1080 + n_s2)),
        ("S1_stationary_grade", range(1140, 1140 + n_s1)),
        ("S4_compound_stress", range(1180, 1180 + n_s4)),
    ]

    total_eps = n_s3 + n_s2 + n_s1 + n_s4
    total_shifts = total_eps * 6
    n_pols = len(V2_BEHAVIOR_POLICY_NAMES)
    rng_sched = np.random.default_rng(202602)

    base_pool = [V2_BEHAVIOR_POLICY_NAMES[i % n_pols] for i in range(total_shifts)]
    rng_sched.shuffle(base_pool)

    scen_to_id = {name: idx for idx, name in enumerate(SCENARIO_NAMES)}
    pol_to_id = {name: idx for idx, name in enumerate(V2_BEHAVIOR_POLICY_NAMES)}

    tasks: list[dict[str, Any]] = []
    ep_id = 0
    for scen, s_range in seed_blocks:
        for c_seed in s_range:
            shift_pols = base_pool[ep_id * 6 : (ep_id + 1) * 6]
            shift_pids = [pol_to_id[p] for p in shift_pols]
            tasks.append(
                {
                    "episode_id": ep_id,
                    "scenario": scen,
                    "scenario_id": scen_to_id[scen],
                    "policy_name": "shift_mixed_6x8h",
                    "policy_id": shift_pids[0],
                    "shift_policies": shift_pols,
                    "shift_policy_ids": shift_pids,
                    "collect_seed": int(c_seed),
                }
            )
            ep_id += 1
    return tasks


def build_v21_collection_schedule(*, scale_factor: int = 1) -> list[dict[str, Any]]:
    """Build V2.1 Stage-A 200-independent-seed schedule (70% S3 + 30% S4, zero S1/S2 dilution).

    Each 48h episode (`576` steps) rotates across 6 x 8h shifts drawn from a complementary-weakness
    workshop policy pool (Manual 30%, IndPID fast/mid/slow 35%, Static FF-PID 35%).
    """
    if 20 % scale_factor != 0:
        raise ValueError("scale_factor must divide 20.")

    n_s3 = 140 // scale_factor
    n_s4 = 60 // scale_factor
    seed_blocks: list[tuple[ScenarioName, range]] = [
        ("S3_multi_ou_drift", range(1000, 1000 + n_s3)),
        ("S4_compound_stress", range(1140, 1140 + n_s4)),
    ]

    total_eps = n_s3 + n_s4
    total_shifts = total_eps * 6
    rng_sched = np.random.default_rng(202621)

    # Exact target mix: manual_cons 15%, manual_aggr 15%, ind_pid_fast 12%, ind_pid_mid 12%, ind_pid_slow 11%, static_ff_pid 35%
    counts = {
        "manual_cons": int(round(0.15 * total_shifts)),
        "manual_aggr": int(round(0.15 * total_shifts)),
        "ind_pid_fast": int(round(0.12 * total_shifts)),
        "ind_pid_mid": int(round(0.12 * total_shifts)),
        "ind_pid_slow": int(round(0.11 * total_shifts)),
    }
    counts["static_ff_pid"] = total_shifts - sum(counts.values())
    base_pool: list[str] = []
    for k, cnt in counts.items():
        base_pool.extend([k] * cnt)
    rng_sched.shuffle(base_pool)

    scen_to_id = {name: idx for idx, name in enumerate(SCENARIO_NAMES)}
    pol_to_id = {name: idx for idx, name in enumerate(V21_BEHAVIOR_POLICY_NAMES)}

    tasks: list[dict[str, Any]] = []
    ep_id = 0
    for scen, s_range in seed_blocks:
        for c_seed in s_range:
            shift_pols = base_pool[ep_id * 6 : (ep_id + 1) * 6]
            shift_pids = [pol_to_id[p] for p in shift_pols]
            tasks.append(
                {
                    "episode_id": ep_id,
                    "scenario": scen,
                    "scenario_id": scen_to_id[scen],
                    "policy_name": "v21_shift_mixed_6x8h",
                    "policy_id": shift_pids[0],
                    "shift_policies": shift_pols,
                    "shift_policy_ids": shift_pids,
                    "collect_seed": int(c_seed),
                }
            )
            ep_id += 1
    return tasks


def build_v21_2d_collection_schedule(*, scale_factor: int = 1) -> list[dict[str, Any]]:
    """Build V2.1-2D 80-independent-seed schedule (80 x 120h = 115,200 transitions, 70% S3 + 30% S4).

    Each 120h campaign (`1,440` 5-min steps, after 4h `cut_head`) rotates across 15 x 8h (`96`-step) shifts
    using `WorkshopBehaviorScheduler2D` (`BEHAVIOR_ROLES_2D`).
    """
    if scale_factor == 20:
        n_s3, n_s4 = 3, 1
    else:
        if 8 % scale_factor != 0:
            raise ValueError("scale_factor for V2_1_2D must divide 8 (1, 2, 4, 8) or equal 20 for smoke tests.")
        n_s3 = 56 // scale_factor
        n_s4 = 24 // scale_factor

    seed_blocks: list[tuple[ScenarioName, range]] = [
        ("S3_multi_ou_drift", range(1000, 1000 + n_s3)),
        ("S4_compound_stress", range(1140, 1140 + n_s4)),
    ]
    scen_to_id = {name: idx for idx, name in enumerate(SCENARIO_NAMES)}

    tasks: list[dict[str, Any]] = []
    ep_id = 0
    for scen, s_range in seed_blocks:
        for c_seed in s_range:
            tasks.append(
                {
                    "episode_id": ep_id,
                    "scenario": scen,
                    "scenario_id": scen_to_id[scen],
                    "policy_name": "v21_2d_workshop_15x8h",
                    "policy_id": 0,
                    "use_2d_workshop_scheduler": True,
                    "collect_seed": int(c_seed),
                }
            )
            ep_id += 1
    return tasks


def build_v21_2d_preview10_schedule() -> list[dict[str, Any]]:
    """Build exact 10-campaign schedule on verified `Seeds 3001-3010` (10 x 120h = 14,400 transitions, unified generator)."""
    scen: ScenarioName = "S3_multi_ou_drift"
    scen_id = SCENARIO_NAMES.index(scen)
    tasks: list[dict[str, Any]] = []
    for ep_id, c_seed in enumerate(range(3001, 3011)):
        tasks.append(
            {
                "episode_id": ep_id,
                "scenario": scen,
                "scenario_id": scen_id,
                "policy_name": "v21_2d_workshop_15x8h",
                "policy_id": 0,
                "use_2d_workshop_scheduler": True,
                "collect_seed": int(c_seed),
            }
        )
    return tasks


def build_v22_2d_manifest_schedule(*, max_episodes: int = 60) -> list[dict[str, Any]]:
    """Build V2.2-2D nested training schedule strictly from `seed_manifest.json` (`train_60_seeds[:max_episodes]`)."""
    manifest = load_seed_manifest()
    seeds_60: list[int] = [int(s) for s in manifest["train_60_seeds"]]
    m_eps = int(max_episodes)
    if not (1 <= m_eps <= len(seeds_60)):
        raise ValueError(f"max_episodes must be in [1, {len(seeds_60)}], got {m_eps}.")
    scen: ScenarioName = "S3_multi_ou_drift"
    scen_id = SCENARIO_NAMES.index(scen)
    details_map = {int(w["seed"]): w for w in manifest["week_details"]["train_60"]}
    tasks: list[dict[str, Any]] = []
    for ep_id, c_seed in enumerate(seeds_60[:m_eps]):
        w_info = details_map.get(c_seed, {})
        tasks.append(
            {
                "episode_id": ep_id,
                "scenario": scen,
                "scenario_id": scen_id,
                "policy_name": "v22_workshop_15x8h",
                "policy_id": 0,
                "use_v22_workshop_scheduler": True,
                "collect_seed": int(c_seed),
                "archetype": str(w_info.get("archetype", "partial")),
            }
        )
    return tasks


def make_behavior_controller(policy_name: str, cfg: LeachBenchmarkConfig, *, exploration: bool = True):
    if policy_name == "manual":
        return ManualOperatorController(cfg)
    if policy_name == "manual_cons":
        return ManualOperatorController(cfg, target_bias_ph=+0.05)
    if policy_name == "manual_aggr":
        return ManualOperatorController(cfg, target_bias_ph=-0.06)
    if policy_name == "ind_pid":
        return IndustrialPIDController(cfg, exploration=exploration)
    if policy_name == "ind_pid_fast":
        return IndustrialPIDController(cfg, gain_mult=1.65, ki_mult=1.45, exploration=exploration)
    if policy_name == "ind_pid_mid":
        return IndustrialPIDController(cfg, gain_mult=1.00, ki_mult=1.00, exploration=exploration)
    if policy_name == "ind_pid_slow":
        return IndustrialPIDController(cfg, gain_mult=0.45, ki_mult=0.40, exploration=exploration)
    if policy_name == "static_ff_pid":
        c2 = copy.deepcopy(cfg)
        c2.controller.v21_static_ff_mode = True
        return FeedforwardPIDController(c2, style="medium", exploration=exploration)
    if policy_name == "ff_conservative":
        return FeedforwardPIDController(cfg, style="conservative", exploration=exploration)
    if policy_name == "ff_medium":
        return FeedforwardPIDController(cfg, style="medium", exploration=exploration)
    if policy_name == "ff_aggressive":
        return FeedforwardPIDController(cfg, style="aggressive", exploration=exploration)
    raise ValueError(f"Unknown behavior policy: {policy_name}")


def _collect_single_episode(task_and_cfg: tuple[dict[str, Any], LeachBenchmarkConfig]) -> dict[str, Any]:
    task, base_cfg = task_and_cfg
    cfg = copy.deepcopy(base_cfg)
    cfg.disturbance.scenario = task["scenario"]

    env = MultiRateLeachEnv(cfg)
    obs_dict, r_info = env.reset(seed=int(task["collect_seed"]))

    n_steps = env.episode_steps
    dt_m = env.decision_minutes
    pc = cfg.plant
    is_2d = env.act_dim == 2 or cfg.disturbance.enable_v21_dual_valve_and_m3

    obs_arr = np.zeros((n_steps, obs_dict["flat"].shape[0]), dtype=np.float32)
    act_arr = np.zeros((n_steps, env.act_dim), dtype=np.float32)
    rew_arr = np.zeros((n_steps,), dtype=np.float32)
    next_obs_arr = np.zeros((n_steps, obs_dict["flat"].shape[0]), dtype=np.float32)
    term_arr = np.zeros((n_steps,), dtype=np.bool_)
    timeout_arr = np.zeros((n_steps,), dtype=np.bool_)
    pol_step_arr = np.full((n_steps,), int(task["policy_id"]), dtype=np.int8)
    cmd_deltas = np.zeros((n_steps,), dtype=np.float32)

    cur_obs = obs_dict
    cur_obs_1min = r_info["obs_1min"]

    if is_2d:
        u_offlog_8d_arr: np.ndarray | None = None
        if getattr(cfg.disturbance, "enable_v25_latent_clusters", False):
            rho_v25 = float(task.get("rho_v25", 0.0))
            lims_v25 = OffLogLimsSimulatorV25(cfg, seed=int(task["collect_seed"]))
            ut_cur = lims_v25.reset_from_env(env.base_env, cur_obs_1min, r_info["warmup_obs_1min_seq"])
            beh_v25 = HomologousCascadeBehaviorV25(cfg, seed=int(task["collect_seed"]), rho=rho_v25)
            beh_v25.bumpless_init(
                r_info["fa2d_cmd0"], cur_obs_1min, r_info["warmup_obs_1min_seq"], u_offlog_0=float(ut_cur[-1])
            )
            u_offlog_8d_arr = np.zeros((n_steps, ut_cur.shape[0]), dtype=np.float32)
            for t in range(n_steps):
                u_offlog_8d_arr[t] = ut_cur
                fa2d_req = beh_v25.decide(cur_obs_1min, u_offlog_smooth=float(ut_cur[-1]), dt_min=dt_m)
                pol_step_arr[t] = int(beh_v25.active_spec.crew_id)

                next_obs, r_k, term, trunc, s_info = env.step(fa2d_req)
                exec_cmd2d = s_info["fa2d_cmd_m3h"]
                act_arr[t] = fa2d_cmd_to_action(exec_cmd2d, pc.fa1_bounds_m3h, pc.fa2_bounds_m3h)

                for o1 in s_info["obs_1min_seq"]:
                    beh_v25.observe_minute(o1)
                    lims_v25.observe_minute(o1, env.base_env)
                _, ut_cur = lims_v25.step_supervisory_smooth(dt_min=dt_m)
                cur_obs_1min = s_info["obs_1min"]

                obs_arr[t] = cur_obs["flat"]
                rew_arr[t] = float(r_k)
                next_obs_arr[t] = next_obs["flat"]
                term_arr[t] = bool(term)
                timeout_arr[t] = bool(trunc)
                cmd_deltas[t] = float(s_info["cmd_delta_m3h"])
                cur_obs = next_obs
        elif getattr(cfg.disturbance, "enable_v22_regime_week", False):
            sched_v22 = WorkshopBehaviorSchedulerV22(cfg, seed=int(task["collect_seed"]), exploration=True)
            sched_v22.bumpless_init(r_info["fa2d_cmd0"], cur_obs_1min, r_info["warmup_obs_1min_seq"])
            for t in range(n_steps):
                fa2d_req = sched_v22.decide(cur_obs_1min, dt_min=dt_m)
                pol_step_arr[t] = int(sched_v22.active_role_id)

                next_obs, r_k, term, trunc, s_info = env.step(fa2d_req)
                exec_cmd2d = s_info["fa2d_cmd_m3h"]
                act_arr[t] = fa2d_cmd_to_action(exec_cmd2d, pc.fa1_bounds_m3h, pc.fa2_bounds_m3h)

                for o1 in s_info["obs_1min_seq"]:
                    sched_v22.observe_minute(o1)
                cur_obs_1min = s_info["obs_1min"]

                obs_arr[t] = cur_obs["flat"]
                rew_arr[t] = float(r_k)
                next_obs_arr[t] = next_obs["flat"]
                term_arr[t] = bool(term)
                timeout_arr[t] = bool(trunc)
                cmd_deltas[t] = float(s_info["cmd_delta_m3h"])
                cur_obs = next_obs
        else:
            sched_2d: WorkshopBehaviorScheduler2D | None = r_info.get("behavior_scheduler_2d")
            if sched_2d is None:
                sched_2d = WorkshopBehaviorScheduler2D(
                    cfg, seed=int(task["collect_seed"]), cut_head_steps=0, kept_episode_steps=n_steps
                )
                sched_2d.init_at_cold_start(r_info["fa2d_cmd0"], cur_obs_1min)

            for t in range(n_steps):
                fa2d_req = sched_2d.step_supervisory(cur_obs_1min)
                pol_step_arr[t] = int(sched_2d.active_role_id)

                next_obs, r_k, term, trunc, s_info = env.step(fa2d_req)
                # Store exact clipped & zero-seated command executed by env.step (100% action bijection!)
                exec_cmd2d = s_info["fa2d_cmd_m3h"]
                act_arr[t] = fa2d_cmd_to_action(exec_cmd2d, pc.fa1_bounds_m3h, pc.fa2_bounds_m3h)

                for o1 in s_info["obs_1min_seq"]:
                    sched_2d.observe_minute(o1)
                cur_obs_1min = s_info["obs_1min"]

                obs_arr[t] = cur_obs["flat"]
                rew_arr[t] = float(r_k)
                next_obs_arr[t] = next_obs["flat"]
                term_arr[t] = bool(term)
                timeout_arr[t] = bool(trunc)
                cmd_deltas[t] = float(s_info["cmd_delta_m3h"])
                cur_obs = next_obs
    else:
        shift_pols: list[str] | None = task.get("shift_policies")
        shift_pids: list[int] | None = task.get("shift_policy_ids")
        shift_steps = max(1, (8 * 60) // dt_m) if n_steps >= 576 else max(1, n_steps // 6)

        recent_1min: deque[dict[str, np.ndarray]] = deque(maxlen=100)
        for o_w in r_info["warmup_obs_1min_seq"][-100:]:
            recent_1min.append(o_w)

        ctrl = None
        if not shift_pols:
            pol_name = task["policy_name"]
            ctrl = make_behavior_controller(pol_name, cfg, exploration=True)
            ctrl_seed = int(task["collect_seed"]) * 31 + int(task["policy_id"]) * 101 + 17
            ctrl.reset(seed=ctrl_seed)
            ctrl.bumpless_init(
                r_info["fa_cmd0"],
                r_info["obs_1min"],
                r_info["warmup_obs_1min_seq"],
                dt_min_ref=env.decision_minutes,
            )

        prev_fa_cmd = float(r_info["fa_cmd0"])
        for t in range(n_steps):
            if shift_pols is not None and shift_pids is not None and (t % shift_steps == 0):
                s_idx = min(len(shift_pols) - 1, t // shift_steps)
                s_pol = shift_pols[s_idx]
                s_pid = int(shift_pids[s_idx])
                ctrl = make_behavior_controller(s_pol, cfg, exploration=True)
                c_seed = int(task["collect_seed"]) * 131 + s_idx * 977 + s_pid * 37 + 19
                ctrl.reset(seed=c_seed)
                ctrl.bumpless_init(
                    prev_fa_cmd,
                    cur_obs_1min,
                    list(recent_1min),
                    dt_min_ref=dt_m,
                )
            if shift_pids is not None:
                pol_step_arr[t] = int(shift_pids[min(len(shift_pids) - 1, t // shift_steps)])

            assert ctrl is not None
            fa_cmd = ctrl.decide(cur_obs_1min, dt_min=dt_m)
            next_obs, r_k, term, trunc, s_info = env.step(fa_cmd)
            exec_fa = float(s_info["fa_cmd_m3h"])
            prev_fa_cmd = exec_fa
            a_norm = float(fa_cmd_to_action(exec_fa, pc.fa_min_m3h, pc.fa_max_m3h))

            for o1 in s_info["obs_1min_seq"]:
                ctrl.observe_minute(o1)
                recent_1min.append(o1)
            cur_obs_1min = s_info["obs_1min"]

            obs_arr[t] = cur_obs["flat"]
            act_arr[t, 0] = a_norm
            rew_arr[t] = float(r_k)
            next_obs_arr[t] = next_obs["flat"]
            term_arr[t] = bool(term)
            timeout_arr[t] = bool(trunc)
            cmd_deltas[t] = float(s_info["cmd_delta_m3h"])
            cur_obs = next_obs

    diag = env.get_diagnostics()
    kpis = evaluate_5min_episode_metrics(
        diag,
        float(np.sum(rew_arr)),
        cmd_deltas,
        fa_min_m3h=pc.fa_min_m3h,
        fa_max_m3h=pc.fa_max_m3h,
        fa1_bounds_m3h=pc.fa1_bounds_m3h,
        fa2_bounds_m3h=pc.fa2_bounds_m3h,
    )

    # Downsampled 5-min true diagnostics stored strictly in isolated `_diagnostics.npz`
    ph3_true_5m = np.array([diag[(i + 1) * dt_m - 1]["pH3_true"] for i in range(n_steps)], dtype=np.float32)
    fe3_true_5m = np.array([diag[(i + 1) * dt_m - 1]["c_fe3_3_gl"] for i in range(n_steps)], dtype=np.float32)
    cf_true_5m = np.array([diag[(i + 1) * dt_m - 1]["cf_true_gl"] for i in range(n_steps)], dtype=np.float32)
    beta_true_5m = np.array([diag[(i + 1) * dt_m - 1]["beta_sol_true"] for i in range(n_steps)], dtype=np.float32)
    szno1_true_5m = np.array([diag[(i + 1) * dt_m - 1].get("s_zno_1_gl", 0.0) for i in range(n_steps)], dtype=np.float32)
    fa_true_5m = np.array([diag[(i + 1) * dt_m - 1]["fa_true_m3h"] for i in range(n_steps)], dtype=np.float32)
    fa1_true_5m = np.array([diag[(i + 1) * dt_m - 1].get("fa1_true_m3h", 0.0) for i in range(n_steps)], dtype=np.float32)
    fa2_true_5m = np.array([diag[(i + 1) * dt_m - 1].get("fa2_true_m3h", 0.0) for i in range(n_steps)], dtype=np.float32)
    m3_true_5m = np.array([diag[(i + 1) * dt_m - 1].get("m3_true_th", 0.0) for i in range(n_steps)], dtype=np.float32)
    iso_5m = np.array([bool(diag[(i + 1) * dt_m - 1].get("iso_shift_active", False)) for i in range(n_steps)], dtype=np.bool_)
    regime_5m = np.array([int(diag[i * dt_m + 2].get("regime_id", 1)) for i in range(n_steps)], dtype=np.int8)
    rflag_1m = np.array([int(d.get("regime_flag", 0)) for d in diag], dtype=np.int8)
    rflag_5m = np.bitwise_or.reduce(rflag_1m.reshape(n_steps, dt_m), axis=1).astype(np.int8)
    ph3_true_1m = np.array([d["pH3_true"] for d in diag], dtype=np.float32)
    regime_1m = np.array([int(d.get("regime_id", 1)) for d in diag], dtype=np.int8)
    csup_true_5m = np.array([diag[(i + 1) * dt_m - 1].get("csup_true_gl", 25.0) for i in range(n_steps)], dtype=np.float32)
    dfa_star_5m = np.array([diag[(i + 1) * dt_m - 1].get("delta_fa_star_m3h", 0.0) for i in range(n_steps)], dtype=np.float32)
    lcid_5m = np.array([int(diag[(i + 1) * dt_m - 1].get("latent_cluster_id", 0)) for i in range(n_steps)], dtype=np.int8)
    msw_5m = np.array([int(diag[(i + 1) * dt_m - 1].get("mins_since_hidden_switch", 9999)) for i in range(n_steps)], dtype=np.int16)

    diag_dict: dict[str, Any] = {
        "ph3_true_5m": ph3_true_5m,
        "fe3_true_5m": fe3_true_5m,
        "cf_true_5m": cf_true_5m,
        "beta_true_5m": beta_true_5m,
        "csup_true_5m": csup_true_5m,
        "dfa_star_5m": dfa_star_5m,
        "lcid_5m": lcid_5m,
        "msw_5m": msw_5m,
        "szno1_true_5m": szno1_true_5m,
        "fa_true_5m": fa_true_5m,
        "fa1_true_5m": fa1_true_5m,
        "fa2_true_5m": fa2_true_5m,
        "m3_true_5m": m3_true_5m,
        "iso_shift_5m": iso_5m,
        "regime_5m": regime_5m,
        "regime_flag_5m": rflag_5m,
        "ph3_true_1m": ph3_true_1m,
        "regime_1m": regime_1m,
        "regime_flag_1m": rflag_1m,
    }
    if is_2d and u_offlog_8d_arr is not None:
        diag_dict["u_offlog_8d"] = u_offlog_8d_arr

    return {
        "task": task,
        "observations": obs_arr,
        "actions": act_arr,
        "rewards": rew_arr,
        "next_observations": next_obs_arr,
        "terminals": term_arr,
        "timeouts": timeout_arr,
        "policy_id_arr": pol_step_arr,
        "regime_id_arr": regime_5m,
        "kpis": kpis,
        "diag_arrays": diag_dict,
    }


def collect_dataset_in_memory(
    cfg: LeachBenchmarkConfig,
    tasks: list[dict[str, Any]],
    *,
    max_workers: int = 12,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Execute parallel pure-NumPy collection and assemble dataset + isolated diagnostics."""
    n_eps = len(tasks)
    n_steps = int(cfg.multi_rate.episode_steps)
    payloads = [(t, cfg) for t in tasks]

    if max_workers <= 1 or n_eps <= 2:
        results = [_collect_single_episode(p) for p in payloads]
    else:
        with ProcessPoolExecutor(max_workers=int(max_workers), mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(_collect_single_episode, payloads))

    results.sort(key=lambda r: int(r["task"]["episode_id"]))

    obs_list, act_list, rew_list, nobs_list = [], [], [], []
    term_list, tout_list, ep_list, step_list = [], [], [], []
    pol_list, scen_list, seed_list, reg5_list = [], [], [], []

    ph_t_list, fe_t_list, cf_t_list, beta_t_list, sz1_t_list, fa_t_list = [], [], [], [], [], []
    csup_t_list, dfa_star_list, lcid_list, msw_list, ut8_list = [], [], [], [], []
    fa1_t_list, fa2_t_list, m3_t_list, iso_t_list, ph1m_list, reg1m_list = [], [], [], [], [], []
    rflag5_list, rflag1m_list = [], []
    ep_summaries: list[dict[str, Any]] = []

    for r in results:
        t = r["task"]
        obs_list.append(r["observations"])
        act_list.append(r["actions"])
        rew_list.append(r["rewards"])
        nobs_list.append(r["next_observations"])
        term_list.append(r["terminals"])
        tout_list.append(r["timeouts"])

        ep_list.append(np.full((n_steps,), int(t["episode_id"]), dtype=np.int32))
        step_list.append(np.arange(n_steps, dtype=np.int16))
        pol_list.append(r["policy_id_arr"])
        reg5_list.append(r["regime_id_arr"])
        scen_list.append(np.full((n_steps,), int(t["scenario_id"]), dtype=np.int8))
        seed_list.append(np.full((n_steps,), int(t["collect_seed"]), dtype=np.int32))

        da = r["diag_arrays"]
        ph_t_list.append(da["ph3_true_5m"])
        fe_t_list.append(da["fe3_true_5m"])
        cf_t_list.append(da["cf_true_5m"])
        beta_t_list.append(da["beta_true_5m"])
        csup_t_list.append(da["csup_true_5m"])
        dfa_star_list.append(da["dfa_star_5m"])
        lcid_list.append(da["lcid_5m"])
        msw_list.append(da["msw_5m"])
        if "u_offlog_8d" in da:
            ut8_list.append(da["u_offlog_8d"])
        sz1_t_list.append(da["szno1_true_5m"])
        fa_t_list.append(da["fa_true_5m"])
        fa1_t_list.append(da["fa1_true_5m"])
        fa2_t_list.append(da["fa2_true_5m"])
        m3_t_list.append(da["m3_true_5m"])
        iso_t_list.append(da["iso_shift_5m"])
        ph1m_list.append(da["ph3_true_1m"])
        reg1m_list.append(da["regime_1m"])
        rflag5_list.append(da["regime_flag_5m"])
        rflag1m_list.append(da["regime_flag_1m"])

        ep_summaries.append({**t, **r["kpis"]})

    dataset = {
        "observations": np.concatenate(obs_list, axis=0),
        "actions": np.concatenate(act_list, axis=0),
        "rewards": np.concatenate(rew_list, axis=0),
        "next_observations": np.concatenate(nobs_list, axis=0),
        "terminals": np.concatenate(term_list, axis=0),
        "timeouts": np.concatenate(tout_list, axis=0),
        "episode_id": np.concatenate(ep_list, axis=0),
        "step_in_episode": np.concatenate(step_list, axis=0),
        "policy_id": np.concatenate(pol_list, axis=0),
        "scenario_id": np.concatenate(scen_list, axis=0),
        "collect_seed": np.concatenate(seed_list, axis=0),
    }
    if getattr(cfg.disturbance, "enable_v22_regime_week", False):
        # Diagnostic-only regime_id stored per V2.2 Section V (never read by TorchReplayBuffer)
        dataset["regime_id"] = np.concatenate(reg5_list, axis=0)

    diagnostics_npz = {
        "episode_id": dataset["episode_id"],
        "policy_id": dataset["policy_id"],
        "scenario_id": dataset["scenario_id"],
        "regime_id_5m": np.concatenate(reg5_list, axis=0),
        "pH3_true_5m": np.concatenate(ph_t_list, axis=0),
        "c_fe3_true_5m": np.concatenate(fe_t_list, axis=0),
        "cf_true_5m": np.concatenate(cf_t_list, axis=0),
        "beta_sol_true_5m": np.concatenate(beta_t_list, axis=0),
        "csup_true_5m": np.concatenate(csup_t_list, axis=0),
        "delta_fa_star_5m": np.concatenate(dfa_star_list, axis=0),
        "latent_cluster_id_5m": np.concatenate(lcid_list, axis=0),
        "mins_since_switch_5m": np.concatenate(msw_list, axis=0),
        "s_zno_1_true_5m": np.concatenate(sz1_t_list, axis=0),
        "fa_true_5m": np.concatenate(fa_t_list, axis=0),
        "fa1_true_5m": np.concatenate(fa1_t_list, axis=0),
        "fa2_true_5m": np.concatenate(fa2_t_list, axis=0),
        "m3_true_5m": np.concatenate(m3_t_list, axis=0),
        "iso_shift_5m": np.concatenate(iso_t_list, axis=0),
        "pH3_true_1m": np.stack(ph1m_list, axis=0),
        "regime_id_1m": np.stack(reg1m_list, axis=0),
        "regime_flag_5m": np.concatenate(rflag5_list, axis=0),
        "regime_flag_1m": np.stack(rflag1m_list, axis=0),
    }
    if ut8_list:
        diagnostics_npz["u_offlog_8d"] = np.concatenate(ut8_list, axis=0)
    return dataset, diagnostics_npz, ep_summaries


def plot_dataset_coverage(
    dataset: dict[str, np.ndarray],
    ep_summaries: list[dict[str, Any]],
    fig_path: Path,
    cfg: LeachBenchmarkConfig,
    diagnostics_npz: dict[str, np.ndarray] | None = None,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "WenQuanYi Zen Hei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    n_ch = dataset["observations"].shape[1] // cfg.multi_rate.window_len
    obs_last_row = dataset["observations"].reshape(-1, cfg.multi_rate.window_len, n_ch)[:, -1, :]
    ph_meas = obs_last_row[:, 0]
    is_v22_2d = cfg.ablation_stage == "V2_2_2D"
    is_v21_2d = cfg.ablation_stage == "V2_1_2D" or dataset["actions"].shape[1] == 2
    if is_v21_2d:
        fa2d_all = action_to_fa2d_cmd(
            dataset["actions"], cfg.plant.fa1_bounds_m3h, cfg.plant.fa2_bounds_m3h
        )
        fa_cmd = fa2d_all[:, 0] + fa2d_all[:, 1]
    else:
        fa_cmd = action_to_fa_cmd(dataset["actions"][:, 0], cfg.plant.fa_min_m3h, cfg.plant.fa_max_m3h)
    rews = dataset["rewards"]
    pol_ids = dataset["policy_id"]
    scen_ids = dataset["scenario_id"]
    is_v2 = cfg.version == "v2"
    is_v21 = cfg.ablation_stage == "V2_1"

    fig, axs = plt.subplots(2, 2, figsize=(15.0, 10.2))
    if is_v22_2d:
        pol_colors = ["#d62728", "#1f77b4", "#2ca02c"]
        pol_labels = [
            "滞后大步人工 (poor_step_lag, 35%)",
            "标称静态前馈 (medium_static_ff, 40%)",
            "空间快调前馈 (good_spatial_ff, 25%)",
        ]
        short_labels = ["Poor-Step (35%)", "Med-StaticFF (40%)", "Good-Spatial (25%)"]
    elif is_v21_2d:
        pol_colors = ["#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#7f7f7f", "#d62728"]
        pol_labels = [
            "偏酸比值前馈 (Acidic-FF)",
            "稳健比值前馈 (Balanced-FF)",
            "空间快调前馈 (Spatial-2#-FF)",
            "熟练人工巡检 (Manual-Att)",
            "粗放人工手调 (Manual-Coarse)",
            "纯反馈PID兜底 (IndPID)",
        ]
        short_labels = ["FF-Acid", "FF-Bal", "FF-2#Sp", "Man-Att", "Man-Crs", "IndPID"]
    elif is_v21:
        pol_colors = ["#7f7f7f", "#8c564b", "#d62728", "#ff7f0e", "#9467bd", "#1f77b4"]
        pol_labels = [
            "保守人工 (Manual-C, 15%)",
            "激进人工 (Manual-A, 15%)",
            "快整定 PID (Ind-Fast, 12%)",
            "中整定 PID (Ind-Mid, 12%)",
            "慢整定 PID (Ind-Slow, 11%)",
            "静态前馈+PID (Static-FF, 35%)",
        ]
        short_labels = ["Man-C", "Man-A", "PID-F", "PID-M", "PID-S", "StatFF"]
    elif is_v2:
        pol_colors = ["#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c", "#d62728"]
        pol_labels = [
            "人工巡检 (Manual, 20%)",
            "纯反馈工业 PID (IndPID, 20%)",
            "保守前馈+PID (pH*=3.34, 20%)",
            "标准前馈+PID (pH*=3.25, 20%)",
            "激进前馈+PID (pH*=3.16, 20%)",
        ]
        short_labels = ["Manual", "IndPID", "FF-Conserv", "FF-Medium", "FF-Aggress"]
    else:
        pol_colors = ["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728"]
        pol_labels = [
            "人工巡检 (Manual, 25%)",
            "保守前馈+PID (pH*=3.34, 25%)",
            "标准前馈+PID (pH*=3.25, 25%)",
            "激进前馈+PID (pH*=3.16, 25%)",
        ]
        short_labels = ["Manual", "FF-Conserv", "FF-Medium", "FF-Aggress"]

    n_p = len(pol_colors)
    ax0 = axs[0, 0]
    rng = np.random.default_rng(0)
    for pid, col, lbl in zip(range(n_p), pol_colors, pol_labels):
        idx = np.where(pol_ids == pid)[0]
        if len(idx) > 2200:
            idx = rng.choice(idx, size=2200, replace=False)
        ax0.scatter(ph_meas[idx], fa_cmd[idx], s=6, alpha=0.28, color=col, label=lbl, rasterized=True)
    ax0.axvspan(3.0, 3.5, color="#2ca02c", alpha=0.10, label="合格 pH 带 [3.0, 3.5]")
    ax0.axvline(3.25, color="k", ls=":", lw=1.0)
    ax0.set_xlabel("窗口末拍 5min 均值实测 pH3_meas")
    ax0.set_ylabel("下发总废酸设定值指令 Fa_cmd (m³/h)")
    ax0.set_title("A. 离线库状态-动作 (pH3_meas, Fa_cmd) 联合覆盖分布", fontweight="bold")
    ax0.legend(loc="upper left", fontsize=8.0)
    ax0.grid(alpha=0.25)

    ax1 = axs[0, 1]
    bins = np.linspace(2.45, 3.85, 65)
    for pid, col, lbl in zip(range(n_p), pol_colors, pol_labels):
        sub_ph = ph_meas[pol_ids == pid]
        if len(sub_ph) > 0:
            ax1.hist(sub_ph, bins=bins, density=True, histtype="step", lw=1.8, color=col, label=lbl)
    ax1.axvspan(3.0, 3.5, color="#2ca02c", alpha=0.10)
    ax1.axvline(3.00, color="#d62728", ls="--", lw=1.0)
    ax1.axvline(3.50, color="#ff7f0e", ls="--", lw=1.0)
    ax1.set_xlabel("实测 pH3_meas")
    ax1.set_ylabel("概率密度 Density")
    ax1.set_title("B. 各班次行为策略的 pH 覆盖分布互补性", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.8)
    ax1.grid(alpha=0.25)

    ax2 = axs[1, 0]
    ax2.hist(rews, bins=60, color="#4c72b0", alpha=0.85, edgecolor="white")
    ax2.axvline(float(np.mean(rews)), color="#d62728", ls="--", lw=1.5, label=f"全库均值 R = {np.mean(rews):.3f}")
    rew_range_lbl = "[-1, 1]" if is_v22_2d else "[-3, 1]"
    ax2.set_xlabel(f"5 min 决策步可观测奖励 R_k in {rew_range_lbl}")
    ax2.set_ylabel("样本步数 Count")
    ax2.set_title(f"C. 全库 {len(rews):,} 步可观测奖励分布", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=9.0)
    ax2.grid(alpha=0.25)

    ax3 = axs[1, 1]
    ph_true_5m = diagnostics_npz["pH3_true_5m"] if diagnostics_npz is not None else ph_meas
    oob_mask = (ph_true_5m < 3.0) | (ph_true_5m > 3.5)
    single_scen_2d = is_v21_2d and len(np.unique(scen_ids)) == 1
    if is_v22_2d and diagnostics_npz is not None and "regime_id_5m" in diagnostics_npz:
        reg_5m = diagnostics_npz["regime_id_5m"]
        x = np.arange(6)
        w = 0.78 / n_p
        reg_defs = [
            ("总体\nAll", np.ones_like(oob_mask, dtype=np.bool_)),
            ("R1 常规\n(55%)", reg_5m == 1),
            ("R2 低负荷\n(15%)", reg_5m == 2),
            ("R3 高负荷\n(15%)", reg_5m == 3),
            ("R4a 切槽\n(8%)", reg_5m == 4),
            ("R4b 停泵\n(7%)", reg_5m == 5),
        ]
        for pid, col, lbl in zip(range(n_p), pol_colors, short_labels):
            m_p = pol_ids == pid
            vals = [
                float(100.0 * np.mean(oob_mask[m_p & r_m])) if np.any(m_p & r_m) else 0.0
                for _, r_m in reg_defs
            ]
            off = (pid - 0.5 * (n_p - 1)) * w
            ax3.bar(x + off, vals, width=w, color=col, alpha=0.88, edgecolor="k", lw=0.45, label=lbl)
        ax3.set_xticks(x)
        ax3.set_xticklabels([ nm for nm, _ in reg_defs ])
        ax3.set_title("D. 各工况簇 (R1–R4b) × 三档班组角色真实越界率梯度", fontweight="bold")
        ver_tag = f"V2.2-2D 多工况双阀基准 ({len(ep_summaries)}周×120h={len(rews):,}步)"
    elif single_scen_2d:
        iso_raw_5m = (
            diagnostics_npz["iso_shift_5m"].astype(np.bool_)
            if (diagnostics_npz is not None and "iso_shift_5m" in diagnostics_npz)
            else np.zeros_like(oob_mask)
        )
        iso_eval_5m = iso_raw_5m.copy()
        for idx_i in np.flatnonzero(iso_raw_5m):
            iso_eval_5m[idx_i : min(len(iso_eval_5m), idx_i + 9)] = True
        oar_mask = ph_true_5m < 3.0
        uar_mask = ph_true_5m > 3.5

        x = np.arange(4)
        w = 0.78 / n_p
        for pid, col, lbl in zip(range(n_p), pol_colors, short_labels):
            m_p = pol_ids == pid
            m_iso = m_p & iso_eval_5m
            vals = [
                float(100.0 * np.mean(oob_mask[m_p])) if np.any(m_p) else 0.0,
                float(100.0 * np.mean(oob_mask[m_iso])) if np.any(m_iso) else 0.0,
                float(100.0 * np.mean(oar_mask[m_p])) if np.any(m_p) else 0.0,
                float(100.0 * np.mean(uar_mask[m_p])) if np.any(m_p) else 0.0,
            ]
            off = (pid - 0.5 * (n_p - 1)) * w
            ax3.bar(x + off, vals, width=w, color=col, alpha=0.88, edgecolor="k", lw=0.45, label=lbl)
        ax3.set_xticks(x)
        ax3.set_xticklabels(["全时段总越界\nAll OOB%", "等总量切槽段\nIsoShift OOB%", "过酸越界\nOAR (<3.0)", "欠酸越界\nUAR (>3.5)"])
        ax3.set_title("D. 10周(50天)各班次角色总体与等总量切槽段真实越界率对比", fontweight="bold")
        ver_tag = f"V2.1-2D 双阀+3#焙砂 ({len(ep_summaries)}周×120h={len(rews):,}步)"
    else:
        x = np.arange(len(SCENARIO_NAMES))
        w = 0.78 / n_p
        for pid, col, lbl in zip(range(n_p), pol_colors, short_labels):
            vals = []
            for sid in range(len(SCENARIO_NAMES)):
                m_sp = (scen_ids == sid) & (pol_ids == pid)
                vals.append(float(100.0 * np.mean(oob_mask[m_sp])) if np.any(m_sp) else 0.0)
            off = (pid - 0.5 * (n_p - 1)) * w
            ax3.bar(x + off, vals, width=w, color=col, alpha=0.88, edgecolor="k", lw=0.45, label=lbl)
        ax3.set_xticks(x)
        if is_v21_2d:
            ax3.set_xticklabels(["S1 (0%)\n0 段", "S2 (0%)\n0 段", "S3 (70%)\n56 周", "S4 (30%)\n24 周"])
            ax3.set_title("D. 离线库各工况 (S3:S4=7:3) × 各班次策略平均真实越界率", fontweight="bold")
            ver_tag = "V2.1-2D 双阀+3#焙砂 (80周×120h=115,200步)"
        elif is_v21:
            ax3.set_xticklabels(["S1 (0%)\n0 段", "S2 (0%)\n0 段", "S3 (70%)\n140 段", "S4 (30%)\n60 段"])
            ax3.set_title("D. 离线库各工况 (S3:S4=7:3) × 各班次策略平均真实越界率", fontweight="bold")
            ver_tag = "V2.1 Stage-A (200独立种子 + 6×8h换班)"
        else:
            ax3.set_xticklabels(["S1 (20%)\n40 段", "S2 (30%)\n60 段", "S3 (40%)\n80 段", "S4 (10%)\n20 段"])
            ax3.set_title("D. 离线库各工况 (4:3:2:1) × 各班次策略平均真实越界率", fontweight="bold")
            ver_tag = "V2 (200独立种子 + 6×8h换班)" if is_v2 else "V1"
    ax3.set_ylabel("班次真实越界率 OOB (%)")
    ax3.legend(loc="upper right" if single_scen_2d else "upper left", fontsize=8.0)
    ax3.grid(axis="y", alpha=0.25)

    fig.suptitle(f"株冶湿法炼锌前三槽 {ver_tag} 混合离线数据集全景统计 (N = {len(rews):,} 步)", fontsize=13.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12, help="Number of pure-NumPy collection workers (default 12)")
    parser.add_argument("--version", choices=["v1", "v2"], default="v2", help="Simulator/schedule version (default v2)")
    parser.add_argument(
        "--stage",
        choices=["M5", "M6", "V2_1", "V2_1_2D", "V2_2_2D", "V2_5_2D"],
        default="V2_2_2D",
        help="Ablation stage (default V2_2_2D)",
    )
    parser.add_argument("--rho", type=float, default=0.0, help="V2.5 homologous confounding weight rho in [0, 1]")
    parser.add_argument("--latent-scale", type=float, default=0.45, help="V2.5 A0-calibrated latent scale kappa")
    parser.add_argument(
        "--preset",
        choices=["standard", "preview10"],
        default="standard",
        help="Collection preset: 'standard' or 'preview10'",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=60,
        help="Number of nested manifest weeks to collect for V2_2_2D (e.g., 10, 20, 30, 60; default 60)",
    )
    parser.add_argument("--scale-factor", type=int, default=1, help="Downscale episode count for fast smoke tests")
    parser.add_argument("--out", type=str, default=None, help="Output .npz path")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    if args.version == "v2":
        if args.stage == "V2_5_2D":
            rho_tag = f"rho{int(round(float(args.rho) * 10)):02d}"
            default_out = f"datasets/v2_5_{rho_tag}_{int(args.max_episodes)}ep/zhuye_v25_{rho_tag}_{int(args.max_episodes)}ep.npz"
        elif args.stage == "V2_2_2D":
            default_out = f"datasets/v2_2_2d_{int(args.max_episodes)}ep/zhuye_v22_2d_{int(args.max_episodes)}ep.npz"
        elif args.stage == "V2_1_2D" and args.preset == "preview10":
            default_out = "datasets/v2_1_2d_10ep/zhuye_v21_2d_10ep.npz"
        elif args.stage == "V2_1_2D":
            default_out = "datasets/v2_1_2d/zhuye_v21_2d_mixed.npz"
        elif args.stage == "V2_1":
            default_out = "datasets/zhuye_v21_mixed.npz"
        elif args.stage == "M6":
            default_out = "datasets/zhuye_m6_mixed.npz"
        else:
            default_out = "datasets/zhuye_v2_mixed.npz"
    else:
        default_out = "datasets/zhuye_leach_mixed.npz"
    out_path = root / (args.out or default_out)
    diag_path = out_path.with_name(out_path.stem + "_diagnostics.npz")
    if args.version == "v2" and args.stage == "V2_5_2D":
        rho_tag = f"rho{int(round(float(args.rho) * 10)):02d}"
        fig_name = f"v2_5_{rho_tag}_{int(args.max_episodes)}ep/fig7_v25_{rho_tag}_{int(args.max_episodes)}ep_coverage.png"
    elif args.version == "v2" and args.stage == "V2_2_2D":
        fig_name = f"v2_2_2d_{int(args.max_episodes)}ep/fig7_v22_2d_{int(args.max_episodes)}ep_dataset_coverage.png"
    elif args.version == "v2" and args.stage == "V2_1_2D" and args.preset == "preview10":
        fig_name = "v2_1_2d_10ep/fig7_v21_2d_10ep_dataset_coverage.png"
    elif args.version == "v2" and args.stage == "V2_1_2D":
        fig_name = "v2_1_2d/fig7_v21_2d_dataset_coverage.png"
    elif args.version == "v2" and args.stage == "V2_1":
        fig_name = "fig7_v21_dataset_coverage.png"
    elif args.version == "v2" and args.stage == "M6":
        fig_name = "fig7_m6_dataset_coverage.png"
    else:
        fig_name = "fig7_dataset_coverage.png"
    fig_path = root / "figs" / fig_name

    sf = max(1, int(args.scale_factor))
    if args.version == "v2":
        if args.stage == "V2_5_2D":
            cfg = make_v25_2d_config(latent_scale=float(args.latent_scale), enable_secondary_disturbances=True)
            tasks = build_v22_2d_manifest_schedule(max_episodes=int(args.max_episodes))
            for t in tasks:
                t["rho_v25"] = float(args.rho)
                t["policy_name"] = f"v25_homologous_rho{float(args.rho):.2f}"
            pol_names = (f"v25_homologous_rho{float(args.rho):.2f}",)
        elif args.stage == "V2_2_2D":
            cfg = make_v22_2d_config(enable_secondary_disturbances=True)
            tasks = build_v22_2d_manifest_schedule(max_episodes=int(args.max_episodes))
            pol_names = V22_2D_BEHAVIOR_POLICY_NAMES
        else:
            cfg = make_v2_config(args.stage)  # type: ignore[arg-type]
            if args.stage == "V2_1_2D" and args.preset == "preview10":
                tasks = build_v21_2d_preview10_schedule()
                pol_names = V21_2D_BEHAVIOR_POLICY_NAMES
            elif args.stage == "V2_1_2D":
                tasks = build_v21_2d_collection_schedule(scale_factor=sf)
                pol_names = V21_2D_BEHAVIOR_POLICY_NAMES
            elif args.stage == "V2_1":
                tasks = build_v21_collection_schedule(scale_factor=sf)
                pol_names = V21_BEHAVIOR_POLICY_NAMES
            else:
                tasks = build_v2_collection_schedule(scale_factor=sf)
                pol_names = V2_BEHAVIOR_POLICY_NAMES
    else:
        cfg = LeachBenchmarkConfig()
        tasks = build_collection_schedule(scale_factor=sf)
        pol_names = BEHAVIOR_POLICY_NAMES

    t0 = time.perf_counter()
    print(
        f"Collecting [{args.version.upper()}:{args.stage}] {len(tasks)} episodes x {cfg.multi_rate.episode_steps} steps "
        f"({len(tasks) * cfg.multi_rate.episode_steps:,} transitions, obs={cfg.multi_rate.obs_dim}D, act={cfg.multi_rate.act_dim}D) "
        f"with {args.workers} pure-NumPy workers...",
        flush=True,
    )
    dataset, diag_npz, ep_summaries = collect_dataset_in_memory(cfg, tasks, max_workers=args.workers)

    meta = save_offline_dataset_and_metadata(
        out_path,
        dataset,
        config_snapshot=cfg.to_dict(),
        extra_meta={
            "version": args.version,
            "stage": args.stage,
            "rho": float(args.rho) if args.stage == "V2_5_2D" else None,
            "latent_scale": float(args.latent_scale) if args.stage == "V2_5_2D" else None,
            "behavior_policies": list(pol_names),
            "unique_collect_seeds": int(len(np.unique(dataset["collect_seed"]))),
            "collection_wall_sec": round(time.perf_counter() - t0, 2),
        },
        expected_episode_steps=cfg.multi_rate.episode_steps,
        expected_num_episodes=len(tasks),
        obs_dim=cfg.multi_rate.obs_dim,
        act_dim=cfg.multi_rate.act_dim,
    )
    np.savez_compressed(diag_path, **diag_npz)
    plot_dataset_coverage(dataset, ep_summaries, fig_path, cfg, diagnostics_npz=diag_npz)

    dt = time.perf_counter() - t0
    ph_t5 = diag_npz["pH3_true_5m"]
    oob_5 = (ph_t5 < 3.0) | (ph_t5 > 3.5)
    if cfg.multi_rate.act_dim == 2:
        fa2d_c5 = action_to_fa2d_cmd(dataset["actions"], cfg.plant.fa1_bounds_m3h, cfg.plant.fa2_bounds_m3h)
        fa_c5 = fa2d_c5[:, 0] + fa2d_c5[:, 1]
    else:
        fa_c5 = action_to_fa_cmd(dataset["actions"][:, 0], cfg.plant.fa_min_m3h, cfg.plant.fa_max_m3h)
    print(f"Saved audited dataset -> {out_path} (SHA256={meta['sha256'][:16]}..., elapsed={dt:.1f}s)")
    print(
        f"  All Episodes Mean OOB = {np.mean([e['OOB_pct'] for e in ep_summaries]):5.2f}% "
        f"| IsoShift_OOB = {np.mean([e.get('IsoShift_OOB_pct', 0.0) for e in ep_summaries]):5.2f}% "
        f"| Unique Seeds = {len(np.unique(dataset['collect_seed']))}"
    )
    for pid, pname in enumerate(pol_names):
        m_p = dataset["policy_id"] == pid
        if not np.any(m_p):
            continue
        print(
            f"  ShiftPolicy {pname:18s} | steps={int(np.sum(m_p)):6d} ({100.0*np.mean(m_p):4.1f}%) "
            f"| TrueOOB={100.0*np.mean(oob_5[m_p]):5.2f}% | Mean_Fa_cmd={np.mean(fa_c5[m_p]):6.2f} "
            f"| StepRew={np.mean(dataset['rewards'][m_p]):6.3f}"
        )


if __name__ == "__main__":
    main()
