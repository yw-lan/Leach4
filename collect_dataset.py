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
    FeedforwardPIDController,
    IndustrialPIDController,
    ManualOperatorController,
)
from config import LeachBenchmarkConfig, ScenarioName, make_v2_config
from multi_rate_env import MultiRateLeachEnv, evaluate_5min_episode_metrics, fa_cmd_to_action
from offline_interface import (
    BEHAVIOR_POLICY_NAMES,
    SCENARIO_NAMES,
    V2_BEHAVIOR_POLICY_NAMES,
    save_offline_dataset_and_metadata,
)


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


def make_behavior_controller(policy_name: str, cfg: LeachBenchmarkConfig, *, exploration: bool = True):
    if policy_name == "manual":
        return ManualOperatorController(cfg)
    if policy_name == "ind_pid":
        return IndustrialPIDController(cfg, exploration=exploration)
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
    shift_pols: list[str] | None = task.get("shift_policies")
    shift_pids: list[int] | None = task.get("shift_policy_ids")
    shift_steps = max(1, n_steps // 6)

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

    obs_arr = np.zeros((n_steps, obs_dict["flat"].shape[0]), dtype=np.float32)
    act_arr = np.zeros((n_steps, 1), dtype=np.float32)
    rew_arr = np.zeros((n_steps,), dtype=np.float32)
    next_obs_arr = np.zeros((n_steps, obs_dict["flat"].shape[0]), dtype=np.float32)
    term_arr = np.zeros((n_steps,), dtype=np.bool_)
    timeout_arr = np.zeros((n_steps,), dtype=np.bool_)
    pol_step_arr = np.full((n_steps,), int(task["policy_id"]), dtype=np.int8)
    cmd_deltas = np.zeros((n_steps,), dtype=np.float32)

    cur_obs = obs_dict
    cur_obs_1min = r_info["obs_1min"]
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
        prev_fa_cmd = float(fa_cmd)
        a_norm = float(fa_cmd_to_action(fa_cmd, pc.fa_min_m3h, pc.fa_max_m3h))

        next_obs, r_k, term, trunc, s_info = env.step(fa_cmd)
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
    kpis = evaluate_5min_episode_metrics(diag, float(np.sum(rew_arr)), cmd_deltas)

    # Downsampled 5-min true diagnostics stored strictly in isolated `_diagnostics.npz`
    ph3_true_5m = np.array([diag[(i + 1) * dt_m - 1]["pH3_true"] for i in range(n_steps)], dtype=np.float32)
    fe3_true_5m = np.array([diag[(i + 1) * dt_m - 1]["c_fe3_3_gl"] for i in range(n_steps)], dtype=np.float32)
    cf_true_5m = np.array([diag[(i + 1) * dt_m - 1]["cf_true_gl"] for i in range(n_steps)], dtype=np.float32)
    fa_true_5m = np.array([diag[(i + 1) * dt_m - 1]["fa_true_m3h"] for i in range(n_steps)], dtype=np.float32)

    return {
        "task": task,
        "observations": obs_arr,
        "actions": act_arr,
        "rewards": rew_arr,
        "next_observations": next_obs_arr,
        "terminals": term_arr,
        "timeouts": timeout_arr,
        "policy_id_arr": pol_step_arr,
        "kpis": kpis,
        "diag_arrays": {
            "ph3_true_5m": ph3_true_5m,
            "fe3_true_5m": fe3_true_5m,
            "cf_true_5m": cf_true_5m,
            "fa_true_5m": fa_true_5m,
        },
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
    pol_list, scen_list, seed_list = [], [], []

    ph_t_list, fe_t_list, cf_t_list, fa_t_list = [], [], [], []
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
        scen_list.append(np.full((n_steps,), int(t["scenario_id"]), dtype=np.int8))
        seed_list.append(np.full((n_steps,), int(t["collect_seed"]), dtype=np.int32))

        da = r["diag_arrays"]
        ph_t_list.append(da["ph3_true_5m"])
        fe_t_list.append(da["fe3_true_5m"])
        cf_t_list.append(da["cf_true_5m"])
        fa_t_list.append(da["fa_true_5m"])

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

    diagnostics_npz = {
        "episode_id": dataset["episode_id"],
        "policy_id": dataset["policy_id"],
        "scenario_id": dataset["scenario_id"],
        "pH3_true_5m": np.concatenate(ph_t_list, axis=0),
        "c_fe3_true_5m": np.concatenate(fe_t_list, axis=0),
        "cf_true_5m": np.concatenate(cf_t_list, axis=0),
        "fa_true_5m": np.concatenate(fa_t_list, axis=0),
    }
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

    obs_last_row = dataset["observations"].reshape(-1, cfg.multi_rate.window_len, 7)[:, -1, :]
    ph_meas = obs_last_row[:, 0]
    fa_cmd = 60.0 + 85.0 * (dataset["actions"][:, 0] + 1.0)
    rews = dataset["rewards"]
    pol_ids = dataset["policy_id"]
    scen_ids = dataset["scenario_id"]
    is_v2 = cfg.version == "v2"

    fig, axs = plt.subplots(2, 2, figsize=(14.6, 10.0))
    if is_v2:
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
    ax2.set_xlabel("5 min 决策步可观测奖励 R_k in [-3, 1]")
    ax2.set_ylabel("样本步数 Count")
    ax2.set_title(f"C. 全库 {len(rews):,} 步可观测奖励分布", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=9.0)
    ax2.grid(alpha=0.25)

    ax3 = axs[1, 1]
    x = np.arange(len(SCENARIO_NAMES))
    w = 0.78 / n_p
    ph_true_5m = diagnostics_npz["pH3_true_5m"] if diagnostics_npz is not None else ph_meas
    oob_mask = (ph_true_5m < 3.0) | (ph_true_5m > 3.5)
    for pid, col, lbl in zip(range(n_p), pol_colors, short_labels):
        vals = []
        for sid in range(len(SCENARIO_NAMES)):
            m_sp = (scen_ids == sid) & (pol_ids == pid)
            vals.append(float(100.0 * np.mean(oob_mask[m_sp])) if np.any(m_sp) else 0.0)
        off = (pid - 0.5 * (n_p - 1)) * w
        ax3.bar(x + off, vals, width=w, color=col, alpha=0.88, edgecolor="k", lw=0.45, label=lbl)
    ax3.set_xticks(x)
    ax3.set_xticklabels(["S1 (20%)\n40 段", "S2 (30%)\n60 段", "S3 (40%)\n80 段", "S4 (10%)\n20 段"])
    ax3.set_ylabel("班次真实越界率 OOB (%)")
    ax3.set_title("D. 离线库各工况 (4:3:2:1) × 各班次策略平均真实越界率", fontweight="bold")
    ax3.legend(loc="upper left", fontsize=8.0)
    ax3.grid(axis="y", alpha=0.25)

    ver_tag = "V2 (200独立种子 + 6×8h换班)" if is_v2 else "V1"
    fig.suptitle(f"株冶湿法炼锌前三槽 {ver_tag} 混合离线数据集全景统计 (N = 115,200 步)", fontsize=13.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12, help="Number of pure-NumPy collection workers (default 12)")
    parser.add_argument("--version", choices=["v1", "v2"], default="v2", help="Simulator/schedule version (default v2)")
    parser.add_argument("--stage", choices=["M5", "M6"], default="M5", help="V2 ablation stage (M5 or M6)")
    parser.add_argument("--out", type=str, default=None, help="Output .npz path")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    if args.version == "v2":
        default_out = "datasets/zhuye_m6_mixed.npz" if args.stage == "M6" else "datasets/zhuye_v2_mixed.npz"
    else:
        default_out = "datasets/zhuye_leach_mixed.npz"
    out_path = root / (args.out or default_out)
    diag_path = out_path.with_name(out_path.stem + "_diagnostics.npz")
    fig_name = "fig7_m6_dataset_coverage.png" if (args.version == "v2" and args.stage == "M6") else "fig7_dataset_coverage.png"
    fig_path = root / "figs" / fig_name

    if args.version == "v2":
        cfg = make_v2_config(args.stage)  # type: ignore[arg-type]
        tasks = build_v2_collection_schedule(scale_factor=1)
        pol_names = V2_BEHAVIOR_POLICY_NAMES
    else:
        cfg = LeachBenchmarkConfig()
        tasks = build_collection_schedule(scale_factor=1)
        pol_names = BEHAVIOR_POLICY_NAMES

    t0 = time.perf_counter()
    print(
        f"Collecting [{args.version.upper()}] {len(tasks)} episodes x {cfg.multi_rate.episode_steps} steps "
        f"({len(tasks) * cfg.multi_rate.episode_steps:,} transitions) with {args.workers} pure-NumPy workers...",
        flush=True,
    )
    dataset, diag_npz, ep_summaries = collect_dataset_in_memory(cfg, tasks, max_workers=args.workers)

    meta = save_offline_dataset_and_metadata(
        out_path,
        dataset,
        config_snapshot=cfg.to_dict(),
        extra_meta={
            "version": args.version,
            "behavior_policies": list(pol_names),
            "unique_collect_seeds": int(len(np.unique(dataset["collect_seed"]))),
            "collection_wall_sec": round(time.perf_counter() - t0, 2),
        },
        expected_episode_steps=cfg.multi_rate.episode_steps,
        expected_num_episodes=len(tasks),
    )
    np.savez_compressed(diag_path, **diag_npz)
    plot_dataset_coverage(dataset, ep_summaries, fig_path, cfg, diagnostics_npz=diag_npz)

    dt = time.perf_counter() - t0
    ph_t5 = diag_npz["pH3_true_5m"]
    oob_5 = (ph_t5 < 3.0) | (ph_t5 > 3.5)
    fa_c5 = 60.0 + 85.0 * (dataset["actions"][:, 0] + 1.0)
    print(f"Saved audited dataset -> {out_path} (SHA256={meta['sha256'][:16]}..., elapsed={dt:.1f}s)")
    print(f"  All Episodes Mean OOB = {np.mean([e['OOB_pct'] for e in ep_summaries]):5.2f}% | Unique Seeds = {len(np.unique(dataset['collect_seed']))}")
    for pid, pname in enumerate(pol_names):
        m_p = dataset["policy_id"] == pid
        print(
            f"  ShiftPolicy {pname:16s} | steps={int(np.sum(m_p)):6d} ({100.0*np.mean(m_p):4.1f}%) "
            f"| TrueOOB={100.0*np.mean(oob_5[m_p]):5.2f}% | Mean_Fa_cmd={np.mean(fa_c5[m_p]):6.2f} "
            f"| StepRew={np.mean(dataset['rewards'][m_p]):6.3f}"
        )


if __name__ == "__main__":
    main()
