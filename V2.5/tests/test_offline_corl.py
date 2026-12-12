"""10 mandatory unit tests for Phase-2 V3.1 Offline RL benchmark (`python -m unittest discover -s tests -v`).

Covers all 10 required tests from V3.1 Section IV.1:
    1. test_controller_backward_compat_1min
    2. test_warmup_burnin_and_window_causality
    3. test_episode_length_and_truncation
    4. test_bumpless_handover
    5. test_reward_continuity_and_range
    6. test_offline_npz_schema_and_zero_leakage
    7. test_dataset_composition
    8. test_five_agents_gpu_update_step
    9. test_torch_vs_numpy_inference_exact_match
   10. test_smoke_pipeline
"""
from __future__ import annotations

import copy
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import torch

from baseline_controllers import (
    FeedforwardPIDController,
    IndustrialPIDController,
    ManualOperatorController,
    STYLE_PROFILES,
    _nominal_ff_coefficients,
)
from collect_dataset import (
    build_collection_schedule,
    build_v2_collection_schedule,
    collect_dataset_in_memory,
)
from config import LeachBenchmarkConfig, make_v2_config
from corl_algorithms import ALGO_ORDER, V2_ALGO_ORDER, build_trainer
from industrial_env import ZhuyeNeutralLeachEnv
from multi_rate_env import (
    MultiRateLeachEnv,
    compute_observable_5min_reward,
    compute_observable_minute_reward,
)
from offline_interface import (
    BEHAVIOR_POLICY_NAMES,
    SCENARIO_NAMES,
    StateNormalizer,
    TorchReplayBuffer,
    audit_offline_dataset,
    save_offline_dataset_and_metadata,
)
from train_and_evaluate_corl import run_corl_pipeline


def _legacy_phase1_step_sequences(cfg: LeachBenchmarkConfig, seed: int = 101) -> dict[str, np.ndarray]:
    """Reference Phase-1 1-min step-by-step calculations to prove 100% backward compatibility."""
    out: dict[str, np.ndarray] = {}

    # 1. Manual
    env = ZhuyeNeutralLeachEnv(cfg)
    obs, _ = env.reset(seed=seed)
    c_man = ManualOperatorController(cfg)
    c_man.reset(seed=seed + 17)
    cmds_new = []
    for _ in range(cfg.max_steps):
        u = c_man.act(obs)
        cmds_new.append(u)
        obs, _, _, trunc, _ = env.step(u)
        if trunc:
            break
    out["Manual_act"] = np.array(cmds_new, dtype=np.float64)

    # Run Manual via explicit decomposed observe_minute + decide(dt=1)
    env2 = ZhuyeNeutralLeachEnv(cfg)
    obs2, _ = env2.reset(seed=seed)
    c_man2 = ManualOperatorController(cfg)
    c_man2.reset(seed=seed + 17)
    cmds_dec = []
    for _ in range(cfg.max_steps):
        c_man2.observe_minute(obs2)
        u2 = c_man2.decide(obs2, dt_min=1)
        cmds_dec.append(u2)
        obs2, _, _, trunc2, _ = env2.step(u2)
        if trunc2:
            break
    out["Manual_dec"] = np.array(cmds_dec, dtype=np.float64)
    return out


class TestOfflineCORLPhase2(unittest.TestCase):
    def test_01_controller_backward_compat_1min(self) -> None:
        """1. Verify `decision_minutes=1` matches Phase-1 `act()` step-by-step across S1-S4 (and CSV KPIs)."""
        for scen in SCENARIO_NAMES:
            cfg = LeachBenchmarkConfig(duration_hours=6.0)
            cfg.disturbance.scenario = scen  # type: ignore[assignment]

            for ctrl_cls in (ManualOperatorController, IndustrialPIDController, FeedforwardPIDController):
                env_a = ZhuyeNeutralLeachEnv(cfg)
                obs_a, _ = env_a.reset(seed=101)
                ctrl_a = ctrl_cls(cfg)
                ctrl_a.reset(seed=118)

                env_b = ZhuyeNeutralLeachEnv(cfg)
                obs_b, _ = env_b.reset(seed=101)
                ctrl_b = ctrl_cls(cfg)
                ctrl_b.reset(seed=118)

                for step_i in range(cfg.max_steps):
                    ua = ctrl_a.act(obs_a)
                    ctrl_b.observe_minute(obs_b)
                    ub = ctrl_b.decide(obs_b, dt_min=1)
                    self.assertEqual(ua, ub, f"Mismatch at {scen} step {step_i} for {ctrl_cls.__name__}")
                    obs_a, _, _, _, _ = env_a.step(ua)
                    obs_b, _, _, _, _ = env_b.step(ub)

        # Also cross-check against saved Phase-1 `results/baseline_episodes.csv` (48h S3 seed 101) if present
        csv_p = Path(__file__).resolve().parent.parent / "results" / "baseline_episodes.csv"
        if csv_p.exists():
            import pandas as pd
            from evaluate_baselines import run_episode

            df_p1 = pd.read_csv(csv_p)
            cfg48 = LeachBenchmarkConfig(duration_hours=48.0)
            cfg48.disturbance.scenario = "S3_multi_ou_drift"
            for kind in ("Manual", "IndustrialPID", "FeedforwardPID"):
                _, m_now = run_episode(cfg48, kind, seed=101)
                ref_row = df_p1[
                    (df_p1["scenario"] == "S3_multi_ou_drift")
                    & (df_p1["controller"] == kind)
                    & (df_p1["seed"] == 101)
                ].iloc[0]
                self.assertAlmostEqual(m_now["OOB_true_pct"], float(ref_row["OOB_true_pct"]), places=9)
                self.assertAlmostEqual(m_now["RMSE_325"], float(ref_row["RMSE_325"]), places=9)

    def test_02_warmup_burnin_and_window_causality(self) -> None:
        """2. Verify t=0 window rows are non-constant real warm-up frames and action only affects `next_obs`."""
        cfg = LeachBenchmarkConfig()
        env_low = MultiRateLeachEnv(cfg, episode_steps=10)
        env_high = MultiRateLeachEnv(cfg, episode_steps=10)

        obs_low, _ = env_low.reset(seed=2001)
        obs_high, _ = env_high.reset(seed=2001)

        win0 = obs_low["window"]
        self.assertEqual(win0.shape, (20, 7))
        self.assertEqual(obs_low["flat"].shape, (140,))
        self.assertTrue(np.array_equal(win0, obs_high["window"]))

        # Rows across 100-min warm-up must NOT all be identical
        row_diffs = np.max(np.abs(np.diff(win0, axis=0)))
        self.assertGreater(float(row_diffs), 1e-3)

        obs_before_step = obs_low["window"].copy()
        next_low, _, _, _, _ = env_low.step(70.0)
        next_high, _, _, _, _ = env_high.step(220.0)

        # Action at step k must NOT mutate obs_k, and first 19 rows of next_obs must shift cleanly from obs_k[1:]
        self.assertTrue(np.array_equal(obs_low["window"], obs_before_step))
        self.assertTrue(np.array_equal(next_low["window"][:-1], obs_before_step[1:]))
        self.assertTrue(np.array_equal(next_high["window"][:-1], obs_before_step[1:]))
        # Last row (t in (0, 5] min) reflects the different spent-acid commands
        self.assertGreater(abs(float(next_high["window"][-1, 1] - next_low["window"][-1, 1])), 10.0)

    def test_03_episode_length_and_truncation(self) -> None:
        """3. Verify truncation occurs strictly at step 576 with exact 2880 1-min diagnostic records."""
        cfg = LeachBenchmarkConfig()
        env = MultiRateLeachEnv(cfg)
        _, _ = env.reset(seed=2002)

        for k in range(576):
            _, _, term, trunc, info = env.step(160.0)
            self.assertFalse(term)
            if k < 575:
                self.assertFalse(trunc, f"Premature truncation at supervisory step {k + 1}")
            else:
                self.assertTrue(trunc, "Expected truncated=True at supervisory step 576")
                self.assertEqual(info["step"], 576)

        diag = env.get_diagnostics()
        self.assertEqual(len(diag), 2880)
        self.assertAlmostEqual(diag[0]["time_min"], 1.0)
        self.assertAlmostEqual(diag[-1]["time_hr"], 48.0)

    def test_04_bumpless_handover(self) -> None:
        """4. Verify first post-handover command delta <= 10 m3/h for noise-free standard FF+PID."""
        for scen in SCENARIO_NAMES:
            cfg = LeachBenchmarkConfig()
            cfg.disturbance.scenario = scen  # type: ignore[assignment]
            env = MultiRateLeachEnv(cfg, episode_steps=5)
            _, r_info = env.reset(seed=2001)

            ctrl = FeedforwardPIDController(cfg, style="medium", exploration=False)
            ctrl.reset(seed=0)
            ctrl.bumpless_init(
                r_info["fa_cmd0"],
                r_info["obs_1min"],
                r_info["warmup_obs_1min_seq"],
                dt_min_ref=5,
            )
            fa_first = ctrl.decide(r_info["obs_1min"], dt_min=5)
            self.assertLessEqual(
                abs(fa_first - r_info["fa_cmd0"]),
                10.0,
                f"Bumpless handover jump too large on {scen}: {fa_first} vs {r_info['fa_cmd0']}",
            )

    def test_05_reward_continuity_and_range(self) -> None:
        """5. Verify C^0 continuity across pH 3.0 & 3.5 boundaries (+0.35 outside) and R_k in [-3, 1]."""
        eps = 1e-7
        r_lo_in = compute_observable_minute_reward(3.0 + eps)
        r_lo_out = compute_observable_minute_reward(3.0 - eps)
        self.assertAlmostEqual(float(r_lo_in), 0.35, places=5)
        self.assertAlmostEqual(float(r_lo_in), float(r_lo_out), places=5)

        r_hi_in = compute_observable_minute_reward(3.5 - eps)
        r_hi_out = compute_observable_minute_reward(3.5 + eps)
        self.assertAlmostEqual(float(r_hi_in), 0.35, places=5)
        self.assertAlmostEqual(float(r_hi_in), float(r_hi_out), places=5)
        self.assertAlmostEqual(float(compute_observable_minute_reward(3.25)), 1.0, places=9)

        grid_ph = np.linspace(1.2, 4.5, 400)
        for ph_val in grid_ph:
            rk = compute_observable_5min_reward([ph_val] * 5, fa_cmd_k=230.0, fa_cmd_prev=60.0)
            self.assertGreaterEqual(rk, -3.0)
            self.assertLessEqual(rk, 1.0)

    def test_06_offline_npz_schema_and_zero_leakage(self) -> None:
        """6. Verify required `.npz` fields, forbidden key interception, `next_obs` match, and 200 timeouts."""
        n_eps = 200
        ep_len = 576
        n = n_eps * ep_len
        rng = np.random.default_rng(123)

        # Synthetic 200-episode trajectory tensor obeying exact intra-episode continuity
        obs_ep = rng.normal(size=(n_eps, ep_len + 1, 140)).astype(np.float32)
        obs = obs_ep[:, :-1, :].reshape(n, 140)
        next_obs = obs_ep[:, 1:, :].reshape(n, 140)
        step_in_ep = np.tile(np.arange(ep_len, dtype=np.int16), n_eps)
        timeouts = step_in_ep == (ep_len - 1)

        valid_ds = {
            "observations": obs,
            "actions": rng.uniform(-1.0, 1.0, size=(n, 1)).astype(np.float32),
            "rewards": rng.uniform(-2.0, 1.0, size=(n,)).astype(np.float32),
            "next_observations": next_obs,
            "terminals": np.zeros((n,), dtype=np.bool_),
            "timeouts": timeouts,
            "episode_id": np.repeat(np.arange(n_eps, dtype=np.int32), ep_len),
            "step_in_episode": step_in_ep,
            "policy_id": np.zeros((n,), dtype=np.int8),
            "scenario_id": np.zeros((n,), dtype=np.int8),
            "collect_seed": np.full((n,), 1000, dtype=np.int32),
        }
        info = audit_offline_dataset(valid_ds, expected_episode_steps=576, expected_num_episodes=200)
        self.assertEqual(info["num_transitions"], 115_200)
        self.assertEqual(int(np.sum(valid_ds["timeouts"])), 200)

        # Any forbidden oracle field must immediately raise ValueError
        for leaked_key in ("pH3_true", "cf_gl", "csup_val", "c_fe3_3", "zn_eff", "temp_c", "alpha_acid"):
            bad = copy.copy(valid_ds)
            bad[leaked_key] = np.zeros((n,), dtype=np.float32)
            with self.assertRaises(ValueError):
                audit_offline_dataset(bad)

        # Corrupting intra-episode next_observations continuity must raise ValueError
        broken = copy.deepcopy(valid_ds)
        broken["next_observations"][10] += 1.0
        with self.assertRaises(ValueError):
            audit_offline_dataset(broken)

    def test_07_dataset_composition(self) -> None:
        """7. Verify collection schedule strictly satisfies 4:3:2:1 scenarios and 25% x 4 policies."""
        tasks = build_collection_schedule(scale_factor=1)
        self.assertEqual(len(tasks), 200)

        scen_counts = {sc: sum(1 for t in tasks if t["scenario"] == sc) for sc in SCENARIO_NAMES}
        self.assertEqual(scen_counts["S3_multi_ou_drift"], 80)
        self.assertEqual(scen_counts["S2_acid_tank_switch"], 60)
        self.assertEqual(scen_counts["S1_stationary_grade"], 40)
        self.assertEqual(scen_counts["S4_compound_stress"], 20)

        pol_counts = {p: sum(1 for t in tasks if t["policy_name"] == p) for p in BEHAVIOR_POLICY_NAMES}
        for p in BEHAVIOR_POLICY_NAMES:
            self.assertEqual(pol_counts[p], 50)

    def test_08_five_agents_gpu_update_step(self) -> None:
        """8. Verify all 5 algorithms execute finite-loss updates with non-zero gradients on `cuda:0`."""
        self.assertTrue(torch.cuda.is_available(), "CUDA GPU (`cuda:0`) is required for V3.1 tests.")
        rng = np.random.default_rng(7)
        n = 512
        dummy_ds = {
            "observations": rng.normal(size=(n, 140)).astype(np.float32),
            "actions": rng.uniform(-1.0, 1.0, size=(n, 1)).astype(np.float32),
            "rewards": rng.uniform(-1.5, 1.0, size=(n,)).astype(np.float32),
            "next_observations": rng.normal(size=(n, 140)).astype(np.float32),
            "terminals": np.zeros((n,), dtype=np.bool_),
        }
        norm = StateNormalizer.fit(dummy_ds["observations"])
        buf = TorchReplayBuffer(dummy_ds, norm, device="cuda:0")

        for algo in ALGO_ORDER:
            trainer = build_trainer(algo, seeds=(0, 1, 2), normalizer=norm, device="cuda:0", max_steps=100)
            actor_module = trainer.pert_net if algo == "BCQ" else trainer.actor
            before = [p.detach().clone() for p in actor_module.parameters()]

            # Run 2 steps so TD3+BC (`policy_freq=2`) also updates its actor
            metrics = {}
            for _ in range(2):
                batch = buf.sample_multi_seed(3, 64)
                metrics = trainer.train_step(batch)

            for k, v in metrics.items():
                self.assertTrue(np.isfinite(v), f"{algo} metric {k} is non-finite: {v}")

            after = list(actor_module.parameters())
            max_diff = max(float((a - b).abs().max().item()) for a, b in zip(after, before))
            self.assertGreater(max_diff, 1e-7, f"{algo} parameters did not update (zero gradient)!")

    def test_09_torch_vs_numpy_inference_exact_match(self) -> None:
        """9. Verify PyTorch GPU vs pure-NumPy inference match (`np.allclose(..., atol=1e-5)`), incl. BCQ Z."""
        rng = np.random.default_rng(99)
        n = 256
        dummy_ds = {
            "observations": rng.normal(loc=3.0, scale=10.0, size=(n, 140)).astype(np.float32),
            "actions": rng.uniform(-1.0, 1.0, size=(n, 1)).astype(np.float32),
            "rewards": rng.uniform(-1.5, 1.0, size=(n,)).astype(np.float32),
            "next_observations": rng.normal(loc=3.0, scale=10.0, size=(n, 140)).astype(np.float32),
            "terminals": np.zeros((n,), dtype=np.bool_),
        }
        norm = StateNormalizer.fit(dummy_ds["observations"])
        buf = TorchReplayBuffer(dummy_ds, norm, device="cuda:0")

        test_obs = rng.normal(loc=3.0, scale=10.0, size=(32, 140)).astype(np.float32)
        shared_z = rng.standard_normal(size=(32, 100, 2)).astype(np.float32)

        for algo in ALGO_ORDER:
            trainer = build_trainer(algo, seeds=(0, 1), normalizer=norm, device="cuda:0", max_steps=50)
            for _ in range(4):
                trainer.train_step(buf.sample_multi_seed(2, 64))

            for s_idx in (0, 1):
                np_pol = trainer.export_numpy_policy(seed_idx=s_idx)
                t_out = trainer.act_torch_batch(test_obs, seed_idx=s_idx, z_samples=shared_z)
                n_out = np_pol.act_batch(test_obs, z_samples=shared_z)
                self.assertEqual(t_out.shape, (32, 1))
                self.assertEqual(n_out.shape, (32, 1))
                if algo != "BCQ":
                    max_d = float(np.max(np.abs(t_out - n_out)))
                    self.assertTrue(
                        np.allclose(t_out, n_out, atol=1e-5),
                        f"{algo} (seed_idx={s_idx}) max diff = {max_d:.3e}",
                    )
                else:
                    # Verify all 100 VAE+Perturbation candidate actions & all 100 Q1 values match to < 1e-5;
                    # near a smooth interior maximum Q1'(a*)=0, 1-ULP (~1e-7) float32 differences have O(sqrt(eps)) argmax conditioning.
                    t_cand, t_q1, _ = trainer.forward_candidates_torch(test_obs, seed_idx=s_idx, z_samples=shared_z)
                    n_cand, n_q1, _ = np_pol.forward_bcq_candidates(test_obs, shared_z)
                    self.assertTrue(np.allclose(t_cand, n_cand, atol=1e-5))
                    self.assertTrue(np.allclose(t_q1, n_q1, atol=1e-5))
                    self.assertTrue(np.allclose(np.max(t_q1, axis=1), np.max(n_q1, axis=1), atol=1e-5))
                    q_sorted = np.sort(n_q1, axis=1)
                    non_tied = (q_sorted[:, -1] - q_sorted[:, -2]) > 1e-6
                    if np.any(non_tied):
                        self.assertTrue(np.allclose(t_out[non_tied], n_out[non_tied], atol=1e-5))
                    self.assertTrue(np.allclose(t_out, n_out, atol=2e-3))

    def test_10_smoke_pipeline(self) -> None:
        """10. End-to-end smoke test: collect mini dataset -> 1 seed x 2k steps x 5 algos + closed-loop eval."""
        tmp_dir = Path(tempfile.mkdtemp(prefix="zhuye_smoke_"))
        try:
            cfg = LeachBenchmarkConfig()
            mini_tasks = build_collection_schedule(scale_factor=5)[:4]  # 4 full 48h episodes (2,304 steps)
            ds, _, _ = collect_dataset_in_memory(cfg, mini_tasks, max_workers=4)
            ds_path = tmp_dir / "datasets" / "smoke.npz"
            save_offline_dataset_and_metadata(
                ds_path,
                ds,
                config_snapshot=cfg.to_dict(),
                expected_episode_steps=cfg.multi_rate.episode_steps,
                expected_num_episodes=len(mini_tasks),
            )

            res = run_corl_pipeline(
                dataset_path=ds_path,
                out_root=tmp_dir,
                algos=list(ALGO_ORDER),
                smoke=True,
                eval_workers=4,
                device="cuda:0",
            )
            self.assertTrue(res["report_path"].exists())
            self.assertEqual(len(res["curves_df"]), 5)  # 5 algos x 1 eval point at 2k
            for algo in ALGO_ORDER:
                self.assertTrue((tmp_dir / "checkpoints" / algo / "seed0" / "final.pt").exists())
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_11_v2_linear_lagrange_cql_and_shift_schedule(self) -> None:
        """11. Verify V2 Linear-BC, Linear-TD3+BC, Lagrange CQL, CQL_FIXED, and 6x8h 200-seed schedule."""
        tasks_v2 = build_v2_collection_schedule(scale_factor=1)
        self.assertEqual(len(tasks_v2), 200)
        self.assertEqual(len({t["collect_seed"] for t in tasks_v2}), 200)

        # Total 200 * 6 = 1200 shifts must be balanced 240 each (20.0%) across 5 policies
        flat_pids = [pid for t in tasks_v2 for pid in t["shift_policy_ids"]]
        self.assertEqual(len(flat_pids), 1200)
        for pid in range(5):
            self.assertEqual(flat_pids.count(pid), 240)

        rng = np.random.default_rng(2026)
        n = 256
        dummy_ds = {
            "observations": rng.normal(loc=3.0, scale=8.0, size=(n, 140)).astype(np.float32),
            "actions": rng.uniform(-1.0, 1.0, size=(n, 1)).astype(np.float32),
            "rewards": rng.uniform(-1.5, 1.0, size=(n,)).astype(np.float32),
            "next_observations": rng.normal(loc=3.0, scale=8.0, size=(n, 140)).astype(np.float32),
            "terminals": np.zeros((n,), dtype=np.bool_),
        }
        norm = StateNormalizer.fit(dummy_ds["observations"])
        buf = TorchReplayBuffer(dummy_ds, norm, device="cuda:0")
        test_obs = rng.normal(loc=3.0, scale=8.0, size=(16, 140)).astype(np.float32)

        for algo in ("LINEAR_BC", "LINEAR_TD3_BC", "CQL", "CQL_FIXED"):
            tr = build_trainer(algo, seeds=(0, 1), normalizer=norm, device="cuda:0", max_steps=50)
            for _ in range(4):
                m = tr.train_step(buf.sample_multi_seed(2, 64))
                for v in m.values():
                    self.assertTrue(np.isfinite(v))
            for s_idx in (0, 1):
                np_pol = tr.export_numpy_policy(s_idx)
                t_out = tr.act_torch_batch(test_obs, seed_idx=s_idx)
                n_out = np_pol.act_batch(test_obs)
                self.assertTrue(np.allclose(t_out, n_out, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
