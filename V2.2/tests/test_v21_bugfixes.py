"""System-level verification tests for all 8 V2.1 core codebase bug fixes (Step 1 audit)."""
from __future__ import annotations

import copy
import unittest
import numpy as np

from baseline_controllers import (
    FeedforwardPIDController,
    IndustrialPIDController,
    ManualOperatorController,
)
from closed_loop_eval import run_single_5min_baseline_episode
from config import make_v21_config
from industrial_env import ZhuyeNeutralLeachEnv
from leach_plant import IDX_S_ZNO_S, PlantStepInputs, ZhuyeThreeTankPlant
from multi_rate_env import MultiRateLeachEnv, run_1min_post_warmup_episode
from offline_interface import StateNormalizer


class TestV21SystemBugFixes(unittest.TestCase):
    def test_bug1_bumpless_init_exact_continuity_across_controllers(self) -> None:
        """Bug 1: bumpless_init followed immediately by decide() must have zero step discontinuity in V2.1."""
        cfg = make_v21_config()
        cfg.controller.ff_ctrl_deadband_ph = 0.032
        cfg.controller.ind_ctrl_deadband_ph = 0.035

        env = ZhuyeNeutralLeachEnv(cfg)
        obs0, _ = env.reset(seed=2026)

        for ph_test in (3.06, 3.19, 3.34):
            obs_t = copy.deepcopy(obs0)
            obs_t["history"][:, 0] = ph_test
            obs_t["features"][0] = ph_test
            obs_t["features"][5] = 0.0  # zero slope

            for fa_init in (68.0, 132.0, 196.0):
                ff_ctrl = FeedforwardPIDController(cfg, style="medium", exploration=False)
                ff_ctrl.reset(seed=1)
                ff_ctrl.bumpless_init(fa_init, obs_t, [obs_t] * 15, dt_min_ref=5)
                u_ff = ff_ctrl.decide(obs_t, dt_min=5)
                self.assertAlmostEqual(u_ff, fa_init, places=4, msg=f"FF bumpless jump at pH={ph_test}, fa={fa_init}")

                ind_ctrl = IndustrialPIDController(cfg, exploration=False)
                ind_ctrl.reset(seed=1)
                ind_ctrl.bumpless_init(fa_init, obs_t, [obs_t] * 15, dt_min_ref=5)
                u_ind = ind_ctrl.decide(obs_t, dt_min=5)
                self.assertAlmostEqual(u_ind, fa_init, places=4, msg=f"IndPID bumpless jump at pH={ph_test}, fa={fa_init}")

                # Manual controller forced to check immediately (quantized to manual_quant_step_m3h)
                man_cfg = copy.deepcopy(cfg)
                q_step = man_cfg.controller.manual_quant_step_m3h
                fa_q = round(fa_init / q_step) * q_step
                man_ctrl = ManualOperatorController(man_cfg)
                man_ctrl.reset(seed=1)
                man_ctrl.bumpless_init(fa_q, obs_t, [obs_t] * 15, dt_min_ref=5)
                man_ctrl._minutes_until_check = 0
                # Remove small human jitter by checking deterministic expectation within 1 quant notch
                u_man = man_ctrl.decide(obs_t, dt_min=5)
                self.assertLessEqual(abs(u_man - fa_q), q_step, msg=f"Manual bumpless jump at pH={ph_test}")

    def test_bug2_calm_steady_state_no_stick_slip_limit_cycle(self) -> None:
        """Bug 2: Under constant feeds and 2.0 m3/h valve stiction, controllers must settle without a 3.5h limit cycle."""
        cfg = make_v21_config()
        # Disable exogenous drift & measurement noise to isolate closed-loop stick-slip stability
        cfg.disturbance.enable_v21_wide_regimes = True
        cfg.disturbance.enable_v21_nonstationary_drift = False
        cfg.disturbance.enable_v21_discrete_shocks = False
        cfg.disturbance.scenario = "S1_stationary_grade"
        cfg.instrument.ph_noise_sigma = 0.0
        cfg.instrument.ph_drift_sigma = 0.0
        cfg.instrument.sigma_fa1_m3h = 0.0
        cfg.instrument.sigma_fa2_m3h = 0.0
        cfg.instrument.sigma_m1_th = 0.0
        cfg.instrument.sigma_m2_th = 0.0
        cfg.instrument.sigma_fsup_m3h = 0.0
        cfg.instrument.sigma_fmix_m3h = 0.0
        cfg.warm_jitter_std = 0.08  # deliberate initial perturbation away from target

        env = ZhuyeNeutralLeachEnv(cfg)
        obs, r_info = env.reset(seed=101)
        # Lock exogenous generator to constant sample so BOTH plant AND DCS flow sensors see zero exogenous change
        exo_const = copy.deepcopy(env._cur_exo)
        env.exo_gen.step = lambda _rng: copy.deepcopy(exo_const)  # type: ignore[method-assign]

        ctrl = FeedforwardPIDController(cfg, style="medium", exploration=False)
        ctrl.reset(seed=0)
        ctrl.bumpless_init(r_info["fa0_m3h"], obs, [obs] * 10, dt_min_ref=5)

        ph_trace = []
        fa_cmd = r_info["fa0_m3h"]
        for m in range(1200):
            if m % 5 == 0:
                fa_cmd = ctrl.decide(obs, dt_min=5)
            obs, _, _, _, _ = env.step(fa_cmd)
            ctrl.observe_minute(obs)
            ph_trace.append(env._diagnostics[-1]["pH3_true"])

        tail_ph = np.array(ph_trace[-480:])  # last 8 hours (>2 former 3.5h periods)
        self.assertLess(float(np.std(tail_ph)), 0.025, f"Stick-slip oscillation remained: std={np.std(tail_ph):.4f}")
        self.assertLess(float(np.ptp(tail_ph)), 0.08, f"Stick-slip ptp too large: ptp={np.ptp(tail_ph):.4f}")

    def test_bug3_cold_start_respects_vessel_mismatch_and_no_cache_leak(self) -> None:
        """Bug 3: compute_steady_state(u) must reflect eff_volumes_m3 & mult_slow without cross-episode cache poisoning."""
        cfg = make_v21_config()
        p_small = ZhuyeThreeTankPlant(cfg.plant)
        p_small.set_episode_mismatch((0.78, 0.78, 0.78), 0.85)
        u = p_small.nominal_inputs()
        u.mult_slow = 0.75
        ss_small = p_small.compute_steady_state(u, horizon_min=500)

        p_large = ZhuyeThreeTankPlant(cfg.plant)
        p_large.set_episode_mismatch((1.12, 1.12, 1.12), 1.15)
        u2 = p_large.nominal_inputs()
        u2.mult_slow = 1.25
        ss_large = p_large.compute_steady_state(u2, horizon_min=500)

        # Smaller volume + slower kinetics MUST leave substantially more unreacted slow-ZnO in Tank 3#
        self.assertGreater(float(ss_small[2, IDX_S_ZNO_S]), float(ss_large[2, IDX_S_ZNO_S]) * 1.35)

        # Resetting same ZhuyeNeutralLeachEnv across S3 and S5 must not leak cached steady state
        env = ZhuyeNeutralLeachEnv(cfg)
        env.cfg.disturbance.scenario = "S3_multi_ou_drift"
        env.reset(seed=2004)
        st_s3 = env.plant.state.copy()
        env.cfg.disturbance.scenario = "S5_ood_combined"
        env.reset(seed=2004)
        st_s5 = env.plant.state.copy()
        self.assertFalse(np.allclose(st_s3, st_s5))

    def test_bug4_v21_warmup_smooth_handover_and_5m_1m_match(self) -> None:
        """Bug 4: V2.1 warmup must enter t=0 smoothly across wide regimes & match 1-min wrapper at t=0."""
        cfg = make_v21_config()
        cfg.disturbance.scenario = "S3_multi_ou_drift"
        init_phs = []
        for s in range(2001, 2009):
            env5 = MultiRateLeachEnv(cfg, episode_steps=2)
            _, _ = env5.reset(seed=s)
            ph5_t0 = float(env5.base_env.plant.inspect_state(70.0)["pH3_true"])
            init_phs.append(ph5_t0)
            self.assertTrue(2.88 <= ph5_t0 <= 3.55, f"Unstable warmup handover pH3(0)={ph5_t0:.3f} on seed={s}")

            ctrl1 = FeedforwardPIDController(cfg, style="medium", exploration=False)
            ctrl1.reset(seed=0)
            diag1, _ = run_1min_post_warmup_episode(cfg, ctrl1, seed=s, eval_minutes=2)
            self.assertIn("fa_cmd0_m3h", diag1[0])
            self.assertLess(abs(diag1[0]["pH3_true"] - ph5_t0), 0.03)

    def test_bug5_s3_and_s4_same_seed_have_independent_chemistry(self) -> None:
        """Bug 5: Same seed under S3 vs S4 in V2.1 must produce independent Cf(t) and beta_sol(t) streams."""
        cfg_s3 = make_v21_config()
        cfg_s3.disturbance.scenario = "S3_multi_ou_drift"
        cfg_s4 = make_v21_config()
        cfg_s4.disturbance.scenario = "S4_compound_stress"

        e3 = ZhuyeNeutralLeachEnv(cfg_s3)
        e4 = ZhuyeNeutralLeachEnv(cfg_s4)
        e3.reset(seed=2004)
        e4.reset(seed=2004)
        for _ in range(180):
            e3.step(120.0)
            e4.step(120.0)
        cf3 = np.array([d["cf_true_gl"] for d in e3.get_diagnostics()])
        cf4 = np.array([d["cf_true_gl"] for d in e4.get_diagnostics()])
        self.assertGreater(float(np.max(np.abs(cf3 - cf4))), 1.0, "S3 and S4 still share identical Cf(t)!")

    def test_bug6_and_bug7_diagnostics_alignment_and_1m_first_delta(self) -> None:
        """Bugs 6 & 7: Diagnostics flow measurements align with next_obs, and 1m baseline has no fake step-0 jump."""
        cfg = make_v21_config()
        env = ZhuyeNeutralLeachEnv(cfg)
        env.reset(seed=2005)
        obs, _, _, _, _ = env.step(110.0)
        d_last = env.get_diagnostics()[-1]
        hist_last = obs["history"][-1]
        self.assertAlmostEqual(float(d_last["m1_meas_th"]), float(hist_last[3]), places=5)
        self.assertAlmostEqual(float(d_last["fsup_meas_m3h"]), float(hist_last[5]), places=5)
        self.assertAlmostEqual(float(d_last["fmix_meas_m3h"]), float(hist_last[6]), places=5)

        # Find a seed that starts far from fa_nom=156.66 and verify 1m baseline step delta has no fake spike
        cfg_short = make_v21_config()
        cfg_short.multi_rate.episode_steps = 12  # 60 minutes
        for sd in range(2001, 2015):
            r1 = run_single_5min_baseline_episode(cfg_short, "FeedforwardPID_1m", "S3_multi_ou_drift", sd)
            self.assertLess(r1["Mean_step_dFa_cmd"], 15.0, f"Fake step-0 Fa spike on seed {sd}: {r1['Mean_step_dFa_cmd']}")

    def test_bug8_corl_algorithms_and_numpy_inference_roundtrip(self) -> None:
        """Bug 8: OFFLINE_SAC and CQL_MILD build cleanly and roundtrip through NumpyOfflinePolicy."""
        from corl_algorithms import build_trainer

        dummy_obs = np.random.default_rng(0).normal(size=(64, 140)).astype(np.float32)
        norm = StateNormalizer.fit(dummy_obs)
        for algo in ("OFFLINE_SAC", "CQL_MILD", "CQL_FIXED", "TD3_BC", "LINEAR_TD3_BC"):
            tr = build_trainer(algo, obs_dim=140, act_dim=1, seeds=(0,), normalizer=norm, device="cpu", max_steps=1000)
            pol = tr.export_numpy_policy(0)
            a_np = pol.act_single(dummy_obs[0])
            self.assertTrue(-1.0 <= a_np <= 1.0)


if __name__ == "__main__":
    unittest.main()
