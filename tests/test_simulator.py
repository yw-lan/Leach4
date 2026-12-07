"""Automated physics conservation, titration curvature, dual-path delay, and zero-leakage tests.

Compatible with standard library `python -m unittest discover -s tests -v` (zero external deps).
"""
from __future__ import annotations

import unittest
import numpy as np

from baseline_controllers import (
    FeedforwardPIDController,
    IndustrialPIDController,
    ManualOperatorController,
    NaivePIDController,
)
from config import LeachBenchmarkConfig, PlantConfig, make_v2_config
from industrial_env import FEATURE_NAMES, HISTORY_COLUMNS, ZhuyeNeutralLeachEnv
from instrumentation import BypassPHSensor, SpentAcidActuator
from leach_plant import (
    IDX_C_FE3,
    IDX_C_H_TOT,
    IDX_C_SO4,
    IDX_C_ZN,
    IDX_S_FEOH3,
    IDX_S_FEOX,
    IDX_S_ZNO_F,
    IDX_S_ZNO_S,
    M_FE,
    M_FE2O3,
    M_FEOH3,
    M_ZN,
    M_ZNO,
    ZhuyeThreeTankPlant,
    _shrinking_core_factor,
    solve_tank_ph,
    solve_tank_ph_scalar,
)
from multi_rate_env import MultiRateLeachEnv, run_1min_post_warmup_episode

FORBIDDEN_SUBSTRINGS = (
    "ph1",
    "ph2",
    "ph3_true",
    "cf_true",
    "csup",
    "cmix",
    "beta_sol",
    "alpha_acid",
    "alpha_calc",
    "c_fe3",
    "temp_true",
)


class TestZhuyeThreeTankSimulator(unittest.TestCase):
    def test_reaction_stoichiometric_invariants_exact(self) -> None:
        """Verify machine-precision conservation of Zn, Fe, SO4, and proton-alkalinity in R(x, T)."""
        plant = ZhuyeThreeTankPlant(PlantConfig())
        ss = plant.compute_steady_state()

        for tank_idx in range(3):
            src, ph, _ = plant.reaction_rates_and_sources(ss[tank_idx], 70.0)
            self.assertTrue(0.8 <= ph <= 5.5)

            zn_res = src[IDX_C_ZN] + (M_ZN / M_ZNO) * (src[IDX_S_ZNO_F] + src[IDX_S_ZNO_S])
            self.assertLess(abs(zn_res), 1e-13)

            fe_res = (
                src[IDX_C_FE3]
                + (2.0 * M_FE / M_FE2O3) * src[IDX_S_FEOX]
                + (M_FE / M_FEOH3) * src[IDX_S_FEOH3]
            )
            self.assertLess(abs(fe_res), 1e-13)

            self.assertLess(abs(src[IDX_C_SO4]), 1e-15)

            h_inv_res = (
                src[IDX_C_H_TOT]
                - (2.0 / M_ZNO) * (src[IDX_S_ZNO_F] + src[IDX_S_ZNO_S])
                - (6.0 / M_FE2O3) * src[IDX_S_FEOX]
                - (3.0 / M_FEOH3) * src[IDX_S_FEOH3]
            )
            self.assertLess(abs(h_inv_res), 1e-13)

    def test_monotonic_titration_and_steep_curvature_near_target(self) -> None:
        """Verify pH solver is strictly monotonic and significantly steeper near pH 3.25 than in Tank 1#."""
        pcfg = PlantConfig()
        ch_grid = np.linspace(-0.005, 0.45, 500)
        phs, _ = solve_tank_ph(ch_grid, 2.38, 150.0, 70.0, pcfg)

        diffs = np.diff(phs)
        self.assertTrue(np.all(diffs < 0.0))
        self.assertTrue(np.all(np.isfinite(phs)))
        self.assertTrue(5.0 <= phs[0] <= 5.8)

        idx_t3 = int(np.argmin(np.abs(phs - 3.25)))
        idx_t1 = int(np.argmin(np.abs(ch_grid - 0.38)))
        slope_t3 = abs((phs[idx_t3 + 1] - phs[idx_t3 - 1]) / (ch_grid[idx_t3 + 1] - ch_grid[idx_t3 - 1]))
        slope_t1 = abs((phs[idx_t1 + 1] - phs[idx_t1 - 1]) / (ch_grid[idx_t1 + 1] - ch_grid[idx_t1 - 1]))
        self.assertGreater(slope_t3, 6.0 * slope_t1)

    def test_nominal_cascade_profile_and_dual_path_delay(self) -> None:
        """Verify Tank 1# < Tank 2# < Tank 3# pH progression and faster Path-2 (Fa2) vs Path-1 (Fa1) lag."""
        plant = ZhuyeThreeTankPlant(PlantConfig())
        snap0 = plant.reset()
        self.assertTrue(1.10 <= snap0["pH1_true"] <= 2.05)
        self.assertTrue(2.10 <= snap0["pH2_true"] <= 2.95)
        self.assertTrue(3.15 <= snap0["pH3_true"] <= 3.35)

        p_path1 = ZhuyeThreeTankPlant(PlantConfig())
        p_path2 = ZhuyeThreeTankPlant(PlantConfig())
        p_path1.reset()
        p_path2.reset()

        u1 = p_path1.nominal_inputs()
        u1.fa1_m3h += 15.0
        u2 = p_path2.nominal_inputs()
        u2.fa2_m3h += 15.0

        ph3_p1, ph3_p2 = [], []
        for _ in range(150):
            ph3_p1.append(p_path1.step_one_minute(u1)["pH3_true"])
            ph3_p2.append(p_path2.step_one_minute(u2)["pH3_true"])

        drop1_25 = snap0["pH3_true"] - ph3_p1[24]
        drop2_25 = snap0["pH3_true"] - ph3_p2[24]
        self.assertGreater(drop2_25, 2.0 * drop1_25)

    def test_hard_upper_ph3_ceiling_under_extreme_acid_starvation(self) -> None:
        """Verify Fe3+/Al3+ hydrolysis wall + Fe(OH)3 passivation strictly caps pH3 <= 3.80 under severe under-acid."""
        plant = ZhuyeThreeTankPlant(PlantConfig())
        plant.reset()
        u_starve = plant.nominal_inputs()
        u_starve.fa1_m3h = 45.0   # Minimum total Fa = 60 m3/h
        u_starve.fa2_m3h = 15.0
        u_starve.m1_th = 0.65 * 56.5  # Maximum calcine load 56.5 t/h
        u_starve.m2_th = 0.35 * 56.5
        u_starve.cf_gl = 148.0    # Dilute spent acid

        ph3_trace = [plant.step_one_minute(u_starve)["pH3_true"] for _ in range(360)]
        final_snap = plant.inspect_state(70.0)
        self.assertLessEqual(max(ph3_trace), 3.80)
        self.assertGreaterEqual(final_snap["pH3_true"], 3.58)
        self.assertLess(final_snap["zn_leach_eff_pct"], 65.0)  # Unreacted ZnO slag loss due to passivation

    def test_zero_oracle_leakage_and_7channel_interface(self) -> None:
        """Verify 7-channel DCS boundary, zero forbidden oracle fields, and clean rollout of all 4 controllers."""
        cfg = LeachBenchmarkConfig(duration_hours=2.0)
        self.assertEqual(len(HISTORY_COLUMNS), 7)
        for name in HISTORY_COLUMNS + FEATURE_NAMES:
            low = name.lower()
            self.assertFalse(any(tok in low for tok in FORBIDDEN_SUBSTRINGS), f"Forbidden token in {name}")

        for ctrl_cls in (
            ManualOperatorController,
            NaivePIDController,
            IndustrialPIDController,
            FeedforwardPIDController,
        ):
            env = ZhuyeNeutralLeachEnv(cfg)
            obs, info = env.reset(seed=42)
            ctrl = ctrl_cls(cfg)
            ctrl.reset(seed=7)

            self.assertEqual(set(obs.keys()), {"features", "history", "history_mask"})
            self.assertEqual(obs["history"].shape, (cfg.history_len, 7))
            self.assertEqual(obs["features"].shape, (len(FEATURE_NAMES),))
            self.assertNotIn("pH3_true", info)

            for _ in range(30):
                act = ctrl.act(obs)
                self.assertTrue(cfg.plant.fa_min_m3h <= act <= cfg.plant.fa_max_m3h)
                obs, rew, term, _, step_info = env.step(act)
                self.assertTrue(np.isfinite(obs["features"]).all())
                self.assertTrue(np.isfinite(obs["history"]).all())
                self.assertTrue(np.isfinite(rew))
                self.assertFalse(term)
                self.assertFalse(any(tok in k.lower() for k in step_info for tok in FORBIDDEN_SUBSTRINGS))

    def test_v2_m1_kinetics_self_consistency_and_nominal_anchor(self) -> None:
        """Stage 1.3: Verify M1 eliminates ZnO fast/slow inversion across all 3 tanks & anchors pH3 ~ 3.25."""
        cfg_m1 = make_v2_config("M1")
        plant = ZhuyeThreeTankPlant(cfg_m1.plant)
        u_nom = plant.nominal_inputs()
        ss = plant.compute_steady_state(u=u_nom, horizon_min=650)

        for ti in range(3):
            ph_i, ah_i = solve_tank_ph_scalar(
                float(ss[ti, IDX_C_H_TOT]),
                float(ss[ti, IDX_C_SO4]),
                float(ss[ti, IDX_C_ZN]),
                float(u_nom.temp_c),
                cfg_m1.plant,
            )
            mf = max(float(ss[ti, IDX_S_ZNO_F]) / M_ZNO, 1e-12)
            ms = max(float(ss[ti, IDX_S_ZNO_S]) / M_ZNO, 1e-12)
            keff_f = cfg_m1.plant.k_zno_fast * _shrinking_core_factor(float(ss[ti, IDX_S_ZNO_F]), M_ZNO) * (ah_i ** 0.60) / mf
            keff_s = cfg_m1.plant.k_zno_slow * _shrinking_core_factor(float(ss[ti, IDX_S_ZNO_S]), M_ZNO) * (ah_i ** 0.75) / ms
            self.assertGreater(keff_f, keff_s, f"Tank {ti+1}# inversion: keff_f={keff_f} <= keff_s={keff_s}")
            if ti == 2:
                self.assertLess(abs(ph_i - 3.25), 0.02)

        q_fresh, j_feed = plant._tank_feed_fluxes(u_nom)
        q3 = float(np.sum(q_fresh))
        rem_f = 100.0 * q3 * float(ss[2, IDX_S_ZNO_F]) / float(np.sum(j_feed[:, IDX_S_ZNO_F]))
        rem_s = 100.0 * q3 * float(ss[2, IDX_S_ZNO_S]) / float(np.sum(j_feed[:, IDX_S_ZNO_S]))
        self.assertLess(rem_f, 1.0)
        self.assertTrue(10.0 <= rem_s <= 16.0, f"Unexpected rem_slow_pct={rem_s:.2f}%")

    def test_v2_ph_probe_flush_hold_and_smooth_recovery(self) -> None:
        """Stage 2.4: Verify pH transmitter holds constant during 4-min flush & recovers via 1st-order lag."""
        cfg = make_v2_config("M4")
        probe = BypassPHSensor(cfg.instrument)
        rng = np.random.default_rng(1234)
        probe.reset(rng, 3.25, enable_drift=True)
        probe.drift_ou.value = 0.078
        probe._mins_since_flush = probe._next_flush_interval - 1

        pre_hold = probe.measure(rng, 3.25, enable_drift=True, advance=False)
        # Next 4 steps are the 4-min flush HOLD window
        h1 = probe.measure(rng, 3.25, enable_drift=True, advance=True)
        self.assertTrue(probe.is_holding)
        h2 = probe.measure(rng, 3.25, enable_drift=True, advance=True)
        h3 = probe.measure(rng, 3.25, enable_drift=True, advance=True)
        h4 = probe.measure(rng, 3.25, enable_drift=True, advance=True)
        self.assertAlmostEqual(pre_hold, 3.328, places=2)
        self.assertEqual(h1, pre_hold)
        self.assertEqual(h2, pre_hold)
        self.assertEqual(h3, pre_hold)
        self.assertEqual(h4, pre_hold)

        # Next step completes flush & transitions smoothly via clean cell tau=2.5m (no full 0.078 jump)
        rec1 = probe.measure(rng, 3.25, enable_drift=True, advance=True)
        self.assertFalse(probe.is_holding)
        self.assertLess(abs(rec1 - h4), 0.040)
        self.assertGreater(abs(rec1 - h4), 0.015)

    def test_v2_actuator_stiction_lock_and_slip(self) -> None:
        """Stage 2.5: Verify inner-loop deadband stiction locks < S and slips >= S."""
        cfg = make_v2_config("M4")
        act = SpentAcidActuator(cfg.plant, cfg.instrument)
        fa0 = act.reset(156.66)

        # Sub-threshold command (+1.5 < S=2.0 m3/h) stays locked at 156.66
        for _ in range(5):
            fa_exec, _, _ = act.step(fa0 + 1.5, 0.75)
        self.assertAlmostEqual(fa_exec, fa0, places=6)

        # Supra-threshold command (+2.5 >= S=2.0 m3/h) slips free and moves toward 159.16
        fa_exec2, _, _ = act.step(fa0 + 2.5, 0.75)
        self.assertGreater(fa_exec2, fa0 + 1.5)

    def test_v2_m5_diverse_warmup_and_identical_t0_state(self) -> None:
        """Stage 2.6: Verify M5 non-stationary handover spread & exact t=0 match between 5m and 1m wrappers."""
        cfg = make_v2_config("M5")
        cfg.disturbance.scenario = "S3_multi_ou_drift"
        init_phs = []
        for s in range(2001, 2009):
            env5 = MultiRateLeachEnv(cfg, episode_steps=2)
            _, info5 = env5.reset(seed=s)
            ph5_t0 = float(env5.base_env.plant.inspect_state(70.0)["pH3_true"])
            init_phs.append(ph5_t0)

            ctrl1 = IndustrialPIDController(cfg)
            ctrl1.reset(seed=0)
            diag1, _ = run_1min_post_warmup_episode(cfg, ctrl1, seed=s, eval_minutes=2)
            # Step 1 of 1-min rollout uses exact same t=0 state & fa_cmd0 bumpless handover
            self.assertTrue(2.65 <= ph5_t0 <= 3.78)
            self.assertLess(abs(diag1[0]["pH3_true"] - ph5_t0), 0.03)

        self.assertGreater(float(np.std(init_phs)), 0.06)


if __name__ == "__main__":
    unittest.main()
