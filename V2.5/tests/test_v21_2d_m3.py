"""Comprehensive unit & integration tests for V2.1-2D Dual-Valve [Fa1, Fa2] + 3# Calcine (M3) upgrade."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from baseline_controllers import DualValveSplitter, apply_bidirectional_valve_overflow
from closed_loop_eval import eval_numpy_policy_episode_worker, run_single_5min_baseline_episode
from config import make_v21_2d_config
from corl_algorithms import build_trainer
from corl_algorithms.linear_bc import fit_closed_form_ridge_bc
from corl_algorithms.numpy_inference import NumpyOfflinePolicy
from disturbances import Async120hDualValveGenerator
from instrumentation import DualSpentAcidActuator
from multi_rate_env import (
    MultiRateLeachEnv,
    action_to_fa2d_cmd,
    compute_observable_5min_reward_2d,
    fa2d_cmd_to_action,
)
from offline_interface import StateNormalizer, TorchReplayBuffer, audit_offline_dataset


class TestV21DualValveAndM3(unittest.TestCase):
    def test_dual_valve_actuator_stiction_and_zero_seating(self) -> None:
        cfg = make_v21_2d_config()
        act = DualSpentAcidActuator(cfg.plant, cfg.instrument)
        f1_0, f2_0 = act.reset(100.0, 35.0)
        self.assertAlmostEqual(f1_0, 100.0)
        self.assertAlmostEqual(f2_0, 35.0)

        # Sub-stiction micro-trim (< 1.2 on Fa1, < 0.8 on Fa2) must remain locked
        _, f1_a, f2_a = act.step(100.7, 35.4)
        self.assertAlmostEqual(f1_a, 100.0, places=5)
        self.assertAlmostEqual(f2_a, 35.0, places=5)

        # Command Fa2 < fa2_zero_seat_m3h (0.5): must overcome deadband and seat tightly at 0.0
        for _ in range(12):
            _, f1_b, f2_b = act.step(115.0, 0.2)
        self.assertGreater(f1_b, 114.5)
        self.assertEqual(f2_b, 0.0, "2# valve failed tight zero-seating at 0.0 m3/h!")

    def test_m3_mode_a_and_iso_total_shift_exact_conservation(self) -> None:
        cfg = make_v21_2d_config()
        gen = Async120hDualValveGenerator(cfg.plant, cfg.disturbance, total_minutes=7465)

        m3_on_rates = []
        for s in range(3001, 3006):
            gen.reset(np.random.default_rng(s))
            cut = cfg.disturbance.v21_cut_head_minutes
            end = cut + 7200
            m3_post = gen._m3_traj[cut:end]
            m_tot_post = gen._m_tot_traj[cut:end]
            m3_on_rates.append(float(np.mean(m3_post > 0.5)))

            # Discrete shocks must stay strictly < 10%
            shock_pct = 100.0 * float(np.mean(gen.shock_active_mask[cut:end]))
            self.assertLess(shock_pct, 10.0, f"Seed {s} shock fraction {shock_pct:.2f}% >= 10%")

            # Verify 2..4 Iso-Total Shift windows exist and M1+M2+M3 == M_tot identically
            self.assertGreaterEqual(len(gen.iso_shift_windows), 2)
            self.assertTrue(np.allclose(gen._m1_traj + gen._m2_traj + gen._m3_traj, gen._m_tot_traj, atol=1e-12))

            for ts, te, dm_iso, _lbl in gen.iso_shift_windows:
                self.assertGreaterEqual(dm_iso, 4.5)
                # Peak M3 inside Iso-Total window equals dm_iso while M_tot derivative has no step jump at ts!
                self.assertAlmostEqual(float(np.max(gen._m3_traj[ts:te])), dm_iso, places=4)
                jump_at_entry = abs(float(gen._m_tot_traj[ts + 5] - gen._m_tot_traj[max(0, ts - 2)]))
                self.assertLess(jump_at_entry, 1.5, f"M_tot jumped {jump_at_entry:.2f} t/h during Iso-Total Shift entry!")

        mean_m3_on = 100.0 * float(np.mean(m3_on_rates))
        self.assertTrue(20.0 <= mean_m3_on <= 48.0, f"Unexpected M3 ON rate {mean_m3_on:.1f}%")

    def test_160d_2d_multi_rate_env_and_4h_cut_head(self) -> None:
        cfg = make_v21_2d_config()
        cfg.multi_rate.episode_steps = 40  # 200 min post-cut for fast unit test
        env = MultiRateLeachEnv(cfg)

        pH0_list = []
        for seed in (3001, 3002, 3003):
            obs, info = env.reset(seed=seed)
            self.assertEqual(obs["window"].shape, (20, 8))
            self.assertEqual(obs["flat"].shape, (160,))
            self.assertEqual(len(info["pre_cut_diagnostics"]), 240)
            self.assertEqual(info["fa2d_cmd0"].shape, (2,))
            pH0_list.append(float(obs["window"][-1, 0]))

        self.assertGreater(max(pH0_list) - min(pH0_list), 0.03, "4h cut-head initial pH3 lacked natural dispersion")

        # Action mapping exact roundtrip
        test_flows = np.array([[20.0, 0.0], [97.5, 52.5], [175.0, 105.0]], dtype=np.float32)
        acts = fa2d_cmd_to_action(test_flows, cfg.plant.fa1_bounds_m3h, cfg.plant.fa2_bounds_m3h)
        rec = action_to_fa2d_cmd(acts, cfg.plant.fa1_bounds_m3h, cfg.plant.fa2_bounds_m3h)
        np.testing.assert_allclose(rec, test_flows, atol=1e-4)

        # Comfort envelope check on 2D observable reward
        r_clean = compute_observable_5min_reward_2d([3.25] * 5, [95.0, 40.0], [95.0, 40.0], 25.0, cfg.multi_rate)
        self.assertAlmostEqual(r_clean, 1.0, places=6)
        r_sludge_pen = compute_observable_5min_reward_2d([3.25] * 5, [22.0, 40.0], [22.0, 40.0], 28.0, cfg.multi_rate)
        self.assertLess(r_sludge_pen, r_clean)

        # Full 40-step rollout
        for _ in range(40):
            obs, r_k, term, trunc, _ = env.step_normalized(np.array([0.0, -0.2], dtype=np.float32))
            self.assertFalse(term)
            self.assertTrue(-3.0 <= r_k <= 1.0)
        self.assertTrue(trunc)
        self.assertEqual(len(env.get_diagnostics()), 200)

    def test_dual_valve_splitter_fast_trim_and_hysteresis_shutoff(self) -> None:
        cfg = make_v21_2d_config()
        sp = DualValveSplitter(cfg, crew_bias_m3h=44.0, slow_drift_sigma_m3h=0.0)
        sp.reset(seed=7)
        fake_obs = {"history": np.array([[3.25, 88.5, 43.5, 24.0, 18.0, 0.0, 285.0, 130.0]], dtype=np.float32)}
        sp.bumpless_init(88.5, 43.5, fake_obs)

        # Fast +20 m3/h step: ~85% of delta (+17 m3/h) should route immediately to Fa2!
        f1_a, f2_a = sp.split(152.0, dt_min=5)
        self.assertGreater(f2_a - 43.5, 15.0)
        self.assertLess(abs(f1_a - 88.5), 4.5)

        # Over subsequent steady steps, Fa2 fast offset relaxes smoothly back toward Fa1
        for _ in range(24):
            f1_b, f2_b = sp.split(152.0, dt_min=5)
        self.assertGreater(f1_b, f1_a + 5.5)
        self.assertLess(f2_b, f2_a - 5.5)

        # Low total acid triggers clean hysteresis zero-shutoff on Fa2
        f1_low, f2_low = sp.split(52.0, dt_min=5)
        self.assertEqual(f2_low, 0.0)
        self.assertAlmostEqual(f1_low, 52.0, places=4)

        # Bidirectional overflow preserves sum within [20, 280]
        o1, o2 = apply_bidirectional_valve_overflow(190.0, 40.0, (20.0, 175.0), (0.0, 105.0))
        self.assertAlmostEqual(o1, 175.0)
        self.assertAlmostEqual(o2, 55.0)

    def test_oracle_2d_upper_bound_and_zero_sludge(self) -> None:
        cfg = make_v21_2d_config()
        cfg.multi_rate.episode_steps = 480  # 40h post-cut including Iso-Total Shift
        res_oracle = run_single_5min_baseline_episode(cfg, "OracleFFPID_2D_5m", "S3_multi_ou_drift", seed=3001)
        res_static = run_single_5min_baseline_episode(cfg, "StaticFFPID_5m", "S3_multi_ou_drift", seed=3001)
        self.assertLess(res_oracle["OOB_pct"], 2.5, f"Oracle 2D OOB too high: {res_oracle['OOB_pct']:.2f}%")
        self.assertEqual(res_oracle["Sludge1_pct"], 0.0, "Oracle 2D caused Tank-1# sludging!")
        self.assertGreater(res_static["OOB_pct"], res_oracle["OOB_pct"] + 5.0)

    def test_zero_leakage_160d_2d_dataset_audit(self) -> None:
        ep_steps = 24
        n_ep = 2
        n = ep_steps * n_ep
        rng = np.random.default_rng(42)
        obs = rng.normal(0.0, 1.0, size=(n, 160)).astype(np.float32)
        next_obs = np.roll(obs, -1, axis=0)
        ds = {
            "observations": obs,
            "actions": np.clip(rng.uniform(-1.0, 1.0, size=(n, 2)), -1.0, 1.0).astype(np.float32),
            "rewards": rng.uniform(-1.5, 0.95, size=(n,)).astype(np.float32),
            "next_observations": next_obs,
            "terminals": np.zeros(n, dtype=np.bool_),
            "timeouts": (np.arange(n) % ep_steps == ep_steps - 1),
            "episode_id": (np.arange(n) // ep_steps).astype(np.int32),
            "step_in_episode": (np.arange(n) % ep_steps).astype(np.int16),
            "policy_id": np.zeros(n, dtype=np.int8),
            "scenario_id": np.zeros(n, dtype=np.int8),
            "collect_seed": np.full(n, 3001, dtype=np.int32),
        }
        info = audit_offline_dataset(ds, expected_episode_steps=ep_steps, expected_num_episodes=n_ep)
        self.assertEqual(info["obs_dim"], 160)
        self.assertEqual(info["act_dim"], 2)

        bad_ds = dict(ds)
        bad_ds["s_zno_1_gl"] = np.zeros(n, dtype=np.float32)
        with self.assertRaises(ValueError):
            audit_offline_dataset(bad_ds, expected_episode_steps=ep_steps)

    def test_all_8_corl_trainers_and_numpy_subprocess_160d_2d(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rng = np.random.default_rng(123)
        n = 128
        obs = rng.normal(0.0, 1.0, size=(n, 160)).astype(np.float32)
        acts = rng.uniform(-0.9, 0.9, size=(n, 2)).astype(np.float32)
        ds = {
            "observations": obs,
            "actions": acts,
            "rewards": rng.uniform(-1.0, 1.0, size=(n,)).astype(np.float32),
            "next_observations": np.roll(obs, -1, axis=0),
            "terminals": np.zeros(n, dtype=np.bool_),
        }
        norm = StateNormalizer.fit(obs)
        buf = TorchReplayBuffer(ds, norm, device=device)

        # Closed-form 2D Linear-BC check
        ridge_pol = fit_closed_form_ridge_bc(obs, acts, norm)
        self.assertEqual(ridge_pol.act_batch(obs[:5]).shape, (5, 2))
        self.assertEqual(ridge_pol.act_vec(obs[0]).shape, (2,))

        algos = ("BC", "LINEAR_BC", "TD3_BC", "LINEAR_TD3_BC", "CQL", "CQL_FIXED", "IQL", "BCQ")
        test_obs = obs[:6]
        z_fixed = rng.standard_normal((6, 100, 4)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            last_npz = None
            for algo in algos:
                tr = build_trainer(algo, obs_dim=160, act_dim=2, seeds=(0, 1), normalizer=norm, device=device, max_steps=100)
                if algo == "CQL":
                    self.assertAlmostEqual(tr.target_entropy, -2.0)
                    self.assertAlmostEqual(tr.cql_target_action_gap, 5.0 + math.log(2.0), places=5)
                if algo == "BCQ":
                    self.assertEqual(tr.latent_dim, 4)

                for _ in range(3):
                    metrics = tr.train_step(buf.sample_multi_seed(2, 32))
                    for v in metrics.values():
                        self.assertTrue(math.isfinite(v))

                np_pol = tr.export_numpy_policy(seed_idx=0)
                p_npz = Path(tmpdir) / f"{algo}_2d.npz"
                np_pol.save_npz(p_npz)
                loaded = NumpyOfflinePolicy.load_npz(p_npz)
                last_npz = str(p_npz)

                if algo == "BCQ":
                    a_pt = tr.act_torch_batch(test_obs, seed_idx=0, z_samples=z_fixed)
                    a_np = loaded.act_batch(test_obs, z_samples=z_fixed)
                else:
                    a_pt = tr.act_torch_batch(test_obs, seed_idx=0)
                    a_np = loaded.act_batch(test_obs)
                self.assertEqual(a_np.shape, (6, 2))
                np.testing.assert_allclose(a_np, a_pt, atol=1e-5, err_msg=f"2D Torch vs NumPy mismatch on {algo}")

            # Verify zero-PyTorch subprocess worker evaluates 160D/2D policy cleanly
            assert last_npz is not None
            cfg_fast = make_v21_2d_config()
            cfg_fast.multi_rate.cut_head_steps = 8
            cfg_fast.disturbance.v21_cut_head_minutes = 40
            cfg_fast.multi_rate.episode_steps = 12
            with ProcessPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(
                    eval_numpy_policy_episode_worker,
                    (last_npz, cfg_fast, "S3_multi_ou_drift", 3001, 0, False),
                )
                out = fut.result()
            self.assertIn("Sludge1_pct", out)
            self.assertTrue(math.isfinite(out["Obs_Return"]))

    def test_bugfix_generator_zero_cf_warping_async_m12_and_scenario_diff(self) -> None:
        """Verify Bugs S1, S2 & S4: Cf(t) never tracks M(t), M1/M2 jump asynchronously, and S1/S3/S4 differ."""
        cfg = make_v21_2d_config()
        gen = Async120hDualValveGenerator(cfg.plant, cfg.disturbance, total_minutes=7465)

        coincidences = []
        macro_corrs = []
        diff_corrs_cf_m = []
        for s in range(3001, 3009):
            gen.reset(np.random.default_rng(s))
            cut = cfg.disturbance.v21_cut_head_minutes
            m1 = gen._m1_traj[cut : cut + 7200]
            m2 = gen._m2_traj[cut : cut + 7200]
            cf = gen._cf_traj[cut : cut + 7200]

            # Bug S1: 1-min increments dCf(t) must never track d(M1+M2)(t) (zero feasibility-guard Cf warping!)
            dcf = np.diff(cf)
            dm12 = np.diff(m1 + m2)
            if float(np.std(dcf)) > 1e-8 and float(np.std(dm12)) > 1e-8:
                diff_corrs_cf_m.append(abs(float(np.corrcoef(dcf, dm12)[0, 1])))

            macro_corrs.append(float(np.corrcoef(m1, m2)[0, 1]))
            # Bug S2: 15-min window feeder jump coincidence must be asynchronous (< 35%, down from 75%)
            dm1_15 = np.abs(m1[15:] - m1[:-15]) > 1.8
            dm2_15 = np.abs(m2[15:] - m2[:-15]) > 1.5
            either = dm1_15 | dm2_15
            if np.any(either):
                coincidences.append(float(np.mean(dm1_15[either] & dm2_15[either])))

        self.assertLess(float(np.max(diff_corrs_cf_m)), 0.12, f"Minute-level Cf warping detected: {diff_corrs_cf_m}")
        self.assertGreater(float(np.mean(macro_corrs)), 0.42, "Macro M1/M2 positive correlation lost")
        self.assertLess(float(np.mean(coincidences)), 0.35, "M1 and M2 still jumping synchronously too often")

        # Bug S4: S1, S3, and S4 must exhibit distinct disturbance characteristics
        cfg_s1 = make_v21_2d_config()
        cfg_s1.disturbance.scenario = "S1_stationary_grade"
        g1 = Async120hDualValveGenerator(cfg_s1.plant, cfg_s1.disturbance, total_minutes=7465)
        g1.reset(np.random.default_rng(3005))
        self.assertAlmostEqual(float(np.std(g1._cf_traj)), 0.0, places=6)

        cfg_s4 = make_v21_2d_config()
        cfg_s4.disturbance.scenario = "S4_compound_stress"
        g4 = Async120hDualValveGenerator(cfg_s4.plant, cfg_s4.disturbance, total_minutes=7465)
        g4.reset(np.random.default_rng(3005))
        self.assertGreaterEqual(len(g4.iso_shift_windows), 3)

    def test_bugfix_splitter_hysteresis_bumpless_handover_and_spatial_trim(self) -> None:
        """Verify Bugs B5, B6 & B8: internal b_ext preserves hysteresis, handover has zero jump, k_m3_bias < 0 boosts Fa2."""
        cfg = make_v21_2d_config()
        sp = DualValveSplitter(cfg, crew_bias_m3h=58.0, k_m3_bias=0.0, slow_drift_sigma_m3h=0.0)
        sp.reset(seed=11)
        obs = {"history": np.array([[3.25, 65.0, 15.0, 22.0, 16.0, 0.0, 280.0, 130.0]], dtype=np.float32)}
        sp.bumpless_init(65.0, 15.0, obs)

        # Positive b_ext pushes Fa2 below shutoff_low (13.5) -> locks _fa2_is_shut = True
        f1_s, f2_s = sp.split(80.0, dt_min=5, b_ext=+8.0)
        self.assertEqual(f2_s, 0.0)
        self.assertTrue(sp._fa2_is_shut)

        # Removing b_ext returns raw Fa2 to ~11..15 (< reopen_high=17.5): must stay shut at 0.0 (zero chatter!)
        _, f2_hold = sp.split(80.0, dt_min=5, b_ext=0.0)
        self.assertEqual(f2_hold, 0.0, "Hysteresis shutoff chattered before reaching reopen_high!")

        # Bumpless 8h crew handover (changing crew_bias by +28 m3/h = 14 m3/h per valve) glides by only (1-exp(-5/48)) ~ 1.5 m3/h
        sp2 = DualValveSplitter(cfg, crew_bias_m3h=46.0, k_m3_bias=0.0, slow_drift_sigma_m3h=0.0)
        sp2.reset(seed=12)
        sp2.bumpless_init(92.0, 48.0, obs)
        sp2.handover_to_crew(crew_bias_m3h=74.0, k_m3_bias=-1.8, obs_1min=obs)
        f1_h, f2_h = sp2.split(140.0, dt_min=5, b_ext=0.0)
        self.assertLess(abs(f1_h - 92.0), 2.0, f"8h crew handover jumped Fa1: {f1_h:.2f} vs 92.0")
        self.assertLess(abs(f2_h - 48.0), 2.0, f"8h crew handover jumped Fa2: {f2_h:.2f} vs 48.0")

        # Spatial-trim crew (k_m3_bias = -2.0) shifts acid toward fast Fa2 when M3 turns ON
        sp_trim = DualValveSplitter(cfg, crew_bias_m3h=54.0, k_m3_bias=-2.0, slow_drift_sigma_m3h=0.0)
        sp_trim.reset(seed=13)
        obs_m3_off = {"history": np.array([[3.25, 95.0, 45.0, 24.0, 18.0, 0.0, 280.0, 130.0]], dtype=np.float32)}
        obs_m3_on = {"history": np.array([[3.25, 95.0, 45.0, 17.0, 18.0, 7.0, 280.0, 130.0]], dtype=np.float32)}
        sp_trim.bumpless_init(97.0, 43.0, obs_m3_off)
        _, f2_before = sp_trim.split(140.0, dt_min=5)
        for _ in range(30):
            sp_trim.observe_minute(obs_m3_on)
        _, f2_after = sp_trim.split(140.0, dt_min=5)
        self.assertGreater(f2_after, f2_before + 8.0, "Spatial-trim crew failed to boost Fa2 under Iso-Total Shift!")

    def test_bugfix_causal_reward_1m_5m_sync_and_antiphase_saturation_metrics(self) -> None:
        """Verify Bugs P0#3, B5, P2#8 & P2#9: 1m/5m cut-head sync, zero-seating, L1 anti-phase travel & per-valve Sat_pct."""
        cfg = make_v21_2d_config()
        cfg.multi_rate.cut_head_steps = 8
        cfg.disturbance.v21_cut_head_minutes = 40
        cfg.multi_rate.episode_steps = 6

        # 1m and 5m baselines must start from the exact same post-cut plant state at t = 0
        r5 = run_single_5min_baseline_episode(cfg, "FeedforwardPID_5m", "S3_multi_ou_drift", seed=3002)
        r1 = run_single_5min_baseline_episode(cfg, "FeedforwardPID_1m", "S3_multi_ou_drift", seed=3002)
        self.assertLess(abs(r5["Init_pH3_true"] - r1["Init_pH3_true"]), 0.03)

        # Anti-phase valve chattering (+40 Fa1, -40 Fa2) & single-valve saturation (Fa1=175, Fa2=0)
        env = MultiRateLeachEnv(cfg)
        env.reset(seed=3002)
        _, _, _, _, inf_seat = env.step([100.0, 0.3])
        self.assertEqual(float(inf_seat["fa2d_cmd_m3h"][1]), 0.0, "Sub-0.5 Fa2 command not zero-seated in step info!")

        _, _, _, _, inf_a = env.step([120.0, 30.0])
        _, _, _, _, inf_b = env.step([80.0, 70.0])  # net sum unchanged (150 -> 150), L1 travel = 80!
        self.assertAlmostEqual(float(inf_b["cmd_delta_m3h"]), 80.0, places=4)

        # Slam Fa1 to 175.0 and Fa2 to 0.0 for remaining steps -> Sat_pct must detect Fa1 upper saturation
        deltas = [float(inf_seat["cmd_delta_m3h"]), float(inf_a["cmd_delta_m3h"]), float(inf_b["cmd_delta_m3h"])]
        for _ in range(3):
            _, _, _, _, inf_sat = env.step([175.0, 0.0])
            deltas.append(float(inf_sat["cmd_delta_m3h"]))
        from multi_rate_env import evaluate_5min_episode_metrics

        m_sat = evaluate_5min_episode_metrics(
            env.get_diagnostics(),
            0.0,
            deltas,
            fa_min_m3h=cfg.plant.fa_min_m3h,
            fa_max_m3h=cfg.plant.fa_max_m3h,
            fa1_bounds_m3h=cfg.plant.fa1_bounds_m3h,
            fa2_bounds_m3h=cfg.plant.fa2_bounds_m3h,
        )
        self.assertGreater(m_sat["Sat_pct"], 45.0, "Per-valve saturation missed Fa1=175, Fa2=0!")

    def test_phase2_collect_and_corl_pipeline_smoke_160d_2d(self) -> None:
        """Verify P0#1 & P0#2: collect_dataset + summarize_episode_records + 160D/2D CORL pipeline."""
        from closed_loop_eval import summarize_episode_records
        from collect_dataset import build_v21_2d_collection_schedule, collect_dataset_in_memory

        cfg = make_v21_2d_config()
        cfg.multi_rate.cut_head_steps = 6
        cfg.disturbance.v21_cut_head_minutes = 30
        cfg.multi_rate.episode_steps = 20
        tasks = build_v21_2d_collection_schedule(scale_factor=20)[:2]

        ds, diag_npz, ep_sums = collect_dataset_in_memory(cfg, tasks, max_workers=1)
        audit = audit_offline_dataset(ds, expected_episode_steps=20, expected_num_episodes=2, obs_dim=160, act_dim=2)
        self.assertEqual(audit["num_transitions"], 40)
        self.assertEqual(ds["actions"].shape, (40, 2))
        self.assertIn("fa1_true_5m", diag_npz)

        # Verify exact action bijection
        cmd_rec = action_to_fa2d_cmd(ds["actions"], cfg.plant.fa1_bounds_m3h, cfg.plant.fa2_bounds_m3h)
        act_rec = fa2d_cmd_to_action(cmd_rec, cfg.plant.fa1_bounds_m3h, cfg.plant.fa2_bounds_m3h)
        np.testing.assert_allclose(act_rec, ds["actions"], atol=1e-5)

        agg = summarize_episode_records([{**e, "scenario": tasks[i]["scenario"]} for i, e in enumerate(ep_sums)])
        self.assertIn("IsoShift_OOB_pct", agg)
        self.assertIn("Sludge1_pct", agg)

    def test_obs_lags_l1_8d_slicing_and_closed_loop_worker(self) -> None:
        """Verify L=1 (8D -> 2D) causal window slicing trains all 5 baselines & runs in 20x8 MultiRateLeachEnv."""
        from offline_interface import slice_dataset_obs_lags

        device = "cuda" if torch.cuda.is_available() else "cpu"
        rng = np.random.default_rng(77)
        obs_160 = rng.normal(0.0, 1.0, size=(64, 160)).astype(np.float32)
        ds_160 = {
            "observations": obs_160,
            "actions": rng.uniform(-0.8, 0.8, size=(64, 2)).astype(np.float32),
            "rewards": rng.uniform(-1.0, 0.9, size=(64,)).astype(np.float32),
            "next_observations": np.roll(obs_160, -1, axis=0),
            "terminals": np.zeros(64, dtype=np.bool_),
        }
        ds_8 = slice_dataset_obs_lags(ds_160, obs_lags=1, full_window_len=20)
        self.assertEqual(ds_8["observations"].shape, (64, 8))
        np.testing.assert_array_equal(ds_8["observations"], obs_160[:, -8:])

        norm8 = StateNormalizer.fit(ds_8["observations"])
        buf8 = TorchReplayBuffer(ds_8, norm8, device=device)

        with tempfile.TemporaryDirectory() as tmpdir:
            last_npz = None
            for algo in ("BC", "BCQ", "TD3_BC", "CQL", "IQL"):
                tr = build_trainer(algo, obs_dim=8, act_dim=2, seeds=(0, 1, 2), normalizer=norm8, device=device, max_steps=100)
                m = tr.train_step(buf8.sample_multi_seed(3, 32))
                for v in m.values():
                    self.assertTrue(math.isfinite(v))
                p_npz = Path(tmpdir) / f"{algo}_l1_8d.npz"
                tr.export_numpy_policy(0).save_npz(p_npz)
                last_npz = str(p_npz)

            assert last_npz is not None
            cfg_fast = make_v21_2d_config()
            cfg_fast.multi_rate.cut_head_steps = 6
            cfg_fast.disturbance.v21_cut_head_minutes = 30
            cfg_fast.multi_rate.episode_steps = 10
            with ProcessPoolExecutor(max_workers=1) as pool:
                out = pool.submit(
                    eval_numpy_policy_episode_worker,
                    (last_npz, cfg_fast, "S3_multi_ou_drift", 2004, 0, False),
                ).result()
            self.assertIn("IsoShift_OOB_pct", out)
            self.assertTrue(math.isfinite(out["OOB_pct"]))


if __name__ == "__main__":
    unittest.main()
