"""Unit tests for V2.2-2D simulator core, zero-crossing reward, regime KPIs, and seed manifest."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np

ROOT_V22 = Path(__file__).resolve().parents[1]
if str(ROOT_V22) not in sys.path:
    sys.path.insert(0, str(ROOT_V22))

from closed_loop_eval import summarize_episode_records
from config import make_v22_2d_config
from disturbances import RegimeWeekGenerator, preview_schedule
from industrial_env import ZhuyeNeutralLeachEnv
from multi_rate_env import (
    MultiRateLeachEnv,
    action_to_fa2d_cmd,
    compute_observable_5min_reward_2d,
    compute_observable_minute_reward,
    evaluate_5min_episode_metrics,
    fa2d_cmd_to_action,
)
from seed_manifest import load_seed_manifest


def test_v22_dual_disturbance_modes_no_nan_and_zero_leakage():
    for sec_flag in (True, False):
        cfg = make_v22_2d_config(enable_secondary_disturbances=sec_flag)
        env = MultiRateLeachEnv(cfg, episode_steps=24)  # 2h post-cut smoke run
        obs, r_info = env.reset(seed=10001)
        assert obs["window"].shape == (20, 8)
        assert obs["flat"].shape == (160,)
        assert np.all(np.isfinite(obs["flat"]))
        assert "fa2d_cmd0" in r_info and r_info["fa2d_cmd0"].shape == (2,)
        for bad_key in ("cf_true_gl", "beta_sol_true", "regime_id", "regime_flag", "pH3_true", "s_zno_1_gl"):
            assert bad_key not in obs

        for _ in range(24):
            obs, r_k, term, trunc, info = env.step(np.array([95.6, 37.2], dtype=np.float32))
            assert np.all(np.isfinite(obs["flat"]))
            assert -1.0 <= r_k <= 1.0
            for bad_key in ("cf_true_gl", "beta_sol_true", "regime_id", "regime_flag", "pH3_true", "s_zno_1_gl"):
                assert bad_key not in info
        assert trunc is True and term is False
        diags = env.get_diagnostics()
        assert len(diags) == 24 * 5
        assert all("regime_id" in d and "regime_flag" in d for d in diags)
        if not sec_flag:
            assert all(abs(d["csup_true_gl"] - 25.0) < 1e-9 for d in diags)
            assert all(abs(d["cmix_true_gl"] - 2.5) < 1e-9 for d in diags)
            assert all(abs(d["temp_true_c"] - 70.0) < 1e-9 for d in diags)
            assert all(abs(d["f_unmeas_true_m3h"]) < 1e-9 for d in diags)


def test_preview_schedule_matches_env_bit_for_bit_and_cf_independent():
    cfg_t = make_v22_2d_config(enable_secondary_disturbances=True)
    cfg_f = make_v22_2d_config(enable_secondary_disturbances=False)

    seed = 20005
    prev = preview_schedule(
        seed,
        plant_cfg=cfg_t.plant,
        dist_cfg=cfg_t.disturbance,
        cut_head_minutes=240,
        kept_minutes=300,
    )
    env_t = MultiRateLeachEnv(cfg_t, episode_steps=60)
    env_f = MultiRateLeachEnv(cfg_f, episode_steps=60)
    env_t.reset(seed=seed)
    env_f.reset(seed=seed)
    for _ in range(60):
        env_t.step([95.6, 37.2])
        env_f.step([95.6, 37.2])

    dt = env_t.get_diagnostics()
    df = env_f.get_diagnostics()
    reg_env = np.array([d["regime_id"] for d in dt], dtype=np.int32)
    assert np.array_equal(reg_env, prev["regime_id_kept"])

    # Primary latent trajectories Cf(t) and beta_sol(t) must be 100% invariant to secondary switch
    cf_t = np.array([d["cf_true_gl"] for d in dt])
    cf_f = np.array([d["cf_true_gl"] for d in df])
    beta_t = np.array([d["beta_sol_true"] for d in dt])
    beta_f = np.array([d["beta_sol_true"] for d in df])
    assert np.allclose(cf_t, cf_f, atol=0.0, rtol=0.0)
    assert np.allclose(beta_t, beta_f, atol=0.0, rtol=0.0)


def test_r4a_iso_total_calcine_conservation():
    cfg = make_v22_2d_config(enable_secondary_disturbances=False)
    gen = RegimeWeekGenerator(cfg.plant, cfg.disturbance, total_minutes=7475)
    rng = np.random.default_rng(np.random.SeedSequence(10002).spawn(4)[1])
    gen.reset(rng)
    assert np.all(gen._m1_traj >= 10.0)
    assert np.all(gen._m2_traj >= 7.0)
    assert np.allclose(gen._m_tot_traj, gen._m1_traj + gen._m2_traj + gen._m3_traj)


def test_v22_async_tiers_causal_m3_and_settling_wakes():
    cfg = make_v22_2d_config(enable_secondary_disturbances=True)
    mt_list = []
    found_r4a_wake = False
    found_r4b_wake = False
    found_causal_m3 = False

    for seed in range(10001, 10025):
        gen = RegimeWeekGenerator(cfg.plant, cfg.disturbance, total_minutes=7475)
        rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(4)[1])
        gen.reset(rng)
        mt_list.append(gen._m_tot_traj[240:7440].copy())

        # Verify causal M3 high-load overflow when macro_id == 3 (away from 40m entry/exit stagger)
        hi_idx = np.flatnonzero(gen.macro_id_traj == 3)
        if hi_idx.size > 120:
            mid_hi = hi_idx[len(hi_idx) // 2]
            if gen._m3_traj[mid_hi] >= 1.5 and (gen.regime_flag_traj[mid_hi] & 1) != 0:
                found_causal_m3 = True

        # Verify R4a preserves live belt micro-ripples (not frozen flat) AND includes +105m post-return wake
        if np.any(gen.iso_shift_mask) and np.any(gen.iso_wake_mask):
            found_r4a_wake = True
            assert np.all(gen.regime_id_traj[gen.iso_wake_mask] == 4)
            assert np.all((gen.regime_flag_traj[gen.iso_wake_mask] & 2) != 0)
            assert float(np.std(gen._m_tot_traj[gen.iso_shift_mask])) > 0.02

        # Verify R4b includes +95m post-restart dilution wake
        if np.any(gen.fmix_off_mask) and np.any(gen.fmix_wake_mask):
            found_r4b_wake = True
            assert np.all(gen.regime_id_traj[gen.fmix_wake_mask] == 5)
            assert np.all((gen.regime_flag_traj[gen.fmix_wake_mask] & 8) != 0)

    mt_all = np.concatenate(mt_list)
    # Former load gaps [33, 36) and [45, 51) must now be richly populated (>5% each)
    assert float(np.mean((mt_all >= 33.0) & (mt_all < 36.0))) >= 0.05
    assert float(np.mean((mt_all >= 45.0) & (mt_all < 51.0))) >= 0.05
    assert found_causal_m3 and found_r4a_wake and found_r4b_wake


def test_zero_crossing_reward_continuity_and_bounds():
    cfg = make_v22_2d_config()
    mc = cfg.multi_rate

    assert abs(compute_observable_minute_reward(3.25, mc) - 1.0) < 1e-12
    assert abs(compute_observable_minute_reward(3.00, mc)) < 1e-12
    assert abs(compute_observable_minute_reward(3.50, mc)) < 1e-12

    # C^0 continuity across 3.0 and 3.5 boundaries
    eps = 1e-6
    assert abs(compute_observable_minute_reward(3.0 - eps, mc) - compute_observable_minute_reward(3.0 + eps, mc)) < 2e-5
    assert abs(compute_observable_minute_reward(3.5 - eps, mc) - compute_observable_minute_reward(3.5 + eps, mc)) < 2e-5

    # Strictly negative outside [3.0, 3.5] and bounded in [-1, 1]
    grid = np.linspace(1.5, 5.2, 500)
    vals = compute_observable_minute_reward(grid, mc)
    assert np.all(vals >= -1.0) and np.all(vals <= 1.0)
    assert np.all(vals[grid < 2.999] < 0.0)
    assert np.all(vals[grid > 3.501] < 0.0)

    # Sludge penalty (< 1.9 * M1) and secondary share penalty (> 0.46)
    r_clean = compute_observable_5min_reward_2d([3.25] * 5, [95.6, 37.2], [95.6, 37.2], 22.5, mc)
    r_sludge = compute_observable_5min_reward_2d([3.25] * 5, [30.0, 24.0], [30.0, 24.0], 22.5, mc)
    r_split = compute_observable_5min_reward_2d([3.25] * 5, [60.0, 72.8], [60.0, 72.8], 22.5, mc)
    assert abs(r_clean - 1.0) < 1e-12
    assert r_sludge < r_clean
    assert r_split < r_clean

    # Action bijection check
    cmds = np.array([[20.0, 0.0], [95.6, 37.2], [175.0, 105.0]], dtype=np.float32)
    acts = fa2d_cmd_to_action(cmds)
    rec = action_to_fa2d_cmd(acts)
    assert np.allclose(cmds, rec, atol=1e-5)


def test_minute_weighted_regime_metrics_exclude_absent_weeks():
    # Week A: 100 min R1 (10 OOB), 0 min R2
    diag_a = [
        {
            "pH3_true": 2.90 if i < 10 else 3.25,
            "pH3_meas": 3.25,
            "fa_true_m3h": 132.8,
            "fa1_true_m3h": 95.6,
            "fa2_true_m3h": 37.2,
            "fa_cmd_m3h": 132.8,
            "fa1_cmd_m3h": 95.6,
            "fa2_cmd_m3h": 37.2,
            "c_fe3_3_gl": 0.1,
            "zn_leach_eff_pct": 90.0,
            "regime_id": 1,
        }
        for i in range(100)
    ]
    # Week B: 50 min R1 (5 OOB), 50 min R2 (25 OOB -> 50% R2 OOB)
    diag_b = [
        {
            "pH3_true": (2.90 if i < 5 else 3.25) if i < 50 else (3.60 if i < 75 else 3.25),
            "pH3_meas": 3.25,
            "fa_true_m3h": 100.0,
            "fa1_true_m3h": 72.0,
            "fa2_true_m3h": 28.0,
            "fa_cmd_m3h": 100.0,
            "fa1_cmd_m3h": 72.0,
            "fa2_cmd_m3h": 28.0,
            "c_fe3_3_gl": 0.1,
            "zn_leach_eff_pct": 90.0,
            "regime_id": 1 if i < 50 else 2,
        }
        for i in range(100)
    ]
    ma = evaluate_5min_episode_metrics(diag_a, 50.0, [0.0] * 20, fa_max_m3h=280.0)
    mb = evaluate_5min_episode_metrics(diag_b, 40.0, [0.0] * 20, fa_max_m3h=280.0)
    assert np.isnan(ma["R2_OOB_pct"])
    assert abs(mb["R2_OOB_pct"] - 50.0) < 1e-9

    agg = summarize_episode_records([{"scenario": "S3_multi_ou_drift", **ma}, {"scenario": "S3_multi_ou_drift", **mb}])
    # If Week A were wrongly averaged as 0%, R2_OOB_pct would be 25%; exact minute-weighted is 25/50 = 50.0%!
    assert abs(agg["R2_OOB_pct"] - 50.0) < 1e-9
    assert abs(agg["R1_OOB_pct"] - 10.0) < 1e-9


def test_seed_manifest_stratification_constraints():
    m = load_seed_manifest()
    for cp in (10, 20, 30, 60):
        s = m["train_prefixes"][f"prefix_{cp}"]["summary"]
        assert s["max_abs_err_pp"] <= 3.0
        assert s["min_blocks"] >= 5
    assert m["val_4_summary"]["max_abs_err_pp"] <= 3.0
    assert m["val_4_summary"]["min_blocks"] >= 2
    assert m["blind_test_14_summary"]["max_abs_err_pp"] <= 3.0
    assert m["blind_test_14_summary"]["min_blocks"] >= 5
    # Disjointness across train / val / blind test / calibration pools
    t_set = set(m["train_60_seeds"])
    v_set = set(m["val_4_seeds"])
    b_set = set(m["blind_test_14_seeds"])
    c_set = set(m["calib_12_seeds"])
    assert len(t_set & v_set) == 0
    assert len(t_set & b_set) == 0
    assert len(v_set & b_set) == 0
    assert len((t_set | v_set | b_set) & c_set) == 0


class TestV22Core(unittest.TestCase):
    def test_all(self):
        test_v22_dual_disturbance_modes_no_nan_and_zero_leakage()
        test_preview_schedule_matches_env_bit_for_bit_and_cf_independent()
        test_r4a_iso_total_calcine_conservation()
        test_v22_async_tiers_causal_m3_and_settling_wakes()
        test_zero_crossing_reward_continuity_and_bounds()
        test_minute_weighted_regime_metrics_exclude_absent_weeks()
        test_seed_manifest_stratification_constraints()


if __name__ == "__main__":
    unittest.main(verbosity=2)
