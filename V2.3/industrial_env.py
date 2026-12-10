"""Zero-information-leakage 1-minute DCS environment for Zhuzhou Smelter 3-tank neutral leaching.

Strict Information Boundary:
    Controllers ONLY observe the 7 noisy 1-min DCS plant tags:
        [pH3_meas, Fa1_meas, Fa2_meas, M1_meas, M2_meas, Fsup_meas, Fmix_meas]
    Tank 1#/2# pH and ALL concentrations (Cf, Csup, Cmix), calcine soluble-Zn grade (beta_sol),
    slurry temperature, true split ratios, and solid/liquid states are strictly isolated inside
    `get_diagnostics()` for post-hoc evaluation and plotting.
"""
from __future__ import annotations

from collections import deque
import math
import numpy as np

from config import LeachBenchmarkConfig
from disturbances import (
    Async120hDualValveGenerator,
    ExogenousRegimeGenerator,
    ExogenousSample,
    REGIME_ID_TO_NAME,
    RegimeWeekGenerator,
)
from instrumentation import (
    BypassPHSensor,
    DCSFlowSensorBank,
    DCSMeasurement,
    DualSpentAcidActuator,
    SpentAcidActuator,
)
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
    PlantStepInputs,
    ZhuyeThreeTankPlant,
)

HISTORY_COLUMNS: list[str] = [
    "pH3_meas",
    "Fa1_meas_m3h",
    "Fa2_meas_m3h",
    "M1_meas_th",
    "M2_meas_th",
    "Fsup_meas_m3h",
    "Fmix_meas_m3h",
]

HISTORY_COLUMNS_8D: list[str] = [
    "pH3_meas",
    "Fa1_meas_m3h",
    "Fa2_meas_m3h",
    "M1_meas_th",
    "M2_meas_th",
    "M3_meas_th",
    "Fsup_meas_m3h",
    "Fmix_meas_m3h",
]

FEATURE_NAMES: list[str] = [
    "ph3_norm",
    "ph3_err",
    "ph3_band_excess",
    "dph3_ema",
    "dph3_5m",
    "dph3_15m",
    "dph3_30m",
    "dph3_60m",
    "ph3_std_30m",
    "fa_tot_prev_norm",
    "fa_split_meas",
    "aob_path1_99m",
    "aob_path2_64m",
    "m1_norm",
    "m2_norm",
    "m_split_meas",
    "mob_path1_99m",
    "mob_path2_64m",
    "fsup_norm",
    "fmix_norm",
    "fsup_lag_99m",
    "fmix_lag_99m",
    "apparent_ratio_inst",
    "apparent_ratio_lagged",
]

FEATURE_NAMES_8D: list[str] = [
    *FEATURE_NAMES,
    "m3_norm",
    "mob_path3_32m",
]


class _CascadeLagFilter:
    """n-stage causal first-order lag filter matching multi-tank CSTR residence time."""

    def __init__(self, stages: int, tau_per_stage_min: float):
        self.stages = int(stages)
        self.alpha = 1.0 - math.exp(-1.0 / max(0.5, float(tau_per_stage_min)))
        self.buf = np.zeros(self.stages, dtype=np.float64)

    def reset(self, init_val: float) -> float:
        self.buf.fill(float(init_val))
        return float(init_val)

    def update(self, x: float) -> float:
        inp = float(x)
        for i in range(self.stages):
            self.buf[i] += self.alpha * (inp - self.buf[i])
            inp = self.buf[i]
        return float(self.buf[-1])


class CausalLeachHistorian:
    """Maintains (H, 7) causal 1-min DCS history and 24-dim model-free lagged features."""

    def __init__(self, cfg: LeachBenchmarkConfig):
        self.cfg = cfg
        self.H = int(cfg.history_len)
        self.expose_m3 = bool(cfg.instrument.expose_m3_meas)
        self.n_cols = 8 if self.expose_m3 else len(HISTORY_COLUMNS)
        self._ring: deque[np.ndarray] = deque(maxlen=self.H)
        self._dph_ema = 0.0

        # Purely hydraulic residence-time proxy filters (3 tanks ~ 3x33m, 2 tanks ~ 2x32m, 1 tank ~ 1x32m)
        self._aob_1 = _CascadeLagFilter(3, 33.0)
        self._aob_2 = _CascadeLagFilter(2, 32.0)
        self._mob_1 = _CascadeLagFilter(3, 33.0)
        self._mob_2 = _CascadeLagFilter(2, 32.0)
        self._mob_3 = _CascadeLagFilter(1, 32.0)
        self._sup_lag = _CascadeLagFilter(3, 33.0)
        self._mix_lag = _CascadeLagFilter(3, 33.0)

    def reset(self, dcs0: DCSMeasurement) -> dict[str, np.ndarray]:
        self._ring.clear()
        v0 = dcs0.as_vector()
        self._ring.append(v0)
        self._dph_ema = 0.0

        pcfg = self.cfg.plant
        fa1_n = dcs0.fa1_meas_m3h / (pcfg.alpha_acid_nom * pcfg.fa_nom_m3h)
        fa2_n = dcs0.fa2_meas_m3h / ((1.0 - pcfg.alpha_acid_nom) * pcfg.fa_nom_m3h)
        m1_nom = pcfg.alpha_calc_nom * pcfg.m_tot_nom_th
        m2_nom = max(1.0, (1.0 - pcfg.alpha_calc_nom - pcfg.calcine_f3_frac) * pcfg.m_tot_nom_th)

        self._aob_1.reset(fa1_n)
        self._aob_2.reset(fa2_n)
        self._mob_1.reset(dcs0.m1_meas_th / m1_nom)
        self._mob_2.reset(dcs0.m2_meas_th / m2_nom)
        self._mob_3.reset((dcs0.m3_meas_th / 10.0) if self.expose_m3 else 0.0)
        self._sup_lag.reset(dcs0.fsup_meas_m3h / pcfg.fsup_nom_m3h)
        self._mix_lag.reset(dcs0.fmix_meas_m3h / pcfg.fmix_nom_m3h)
        return self._build_obs(advance_filters=False)

    def push(self, dcs: DCSMeasurement) -> dict[str, np.ndarray]:
        prev_ph = float(self._ring[-1][0])
        v = dcs.as_vector()
        self._ring.append(v)
        raw_dph = float(v[0]) - prev_ph
        self._dph_ema = 0.75 * self._dph_ema + 0.25 * raw_dph
        return self._build_obs(advance_filters=True)

    def _slope_over(self, arr_ph: np.ndarray, lookback: int) -> float:
        n = len(arr_ph)
        if n <= 1:
            return 0.0
        k = min(lookback, n - 1)
        return float((arr_ph[-1] - arr_ph[-1 - k]) / float(k))

    def _build_obs(self, *, advance_filters: bool) -> dict[str, np.ndarray]:
        valid_len = len(self._ring)
        hist = np.zeros((self.H, self.n_cols), dtype=np.float32)
        mask = np.zeros(self.H, dtype=np.bool_)
        arr = np.stack(list(self._ring), axis=0)
        hist[-valid_len:] = arr
        if valid_len < self.H:
            hist[: self.H - valid_len] = arr[0]
        mask[-valid_len:] = True

        cur = arr[-1]
        ph3 = float(cur[0])
        if self.expose_m3:
            fa1, fa2, m1, m2, m3, fsup, fmix = (float(cur[i]) for i in range(1, 8))
        else:
            fa1, fa2, m1, m2, fsup, fmix = (float(cur[i]) for i in range(1, 7))
            m3 = 0.0
        phs = arr[:, 0].astype(np.float64)

        pcfg = self.cfg.plant
        fa1_nom = pcfg.alpha_acid_nom * pcfg.fa_nom_m3h
        fa2_nom = (1.0 - pcfg.alpha_acid_nom) * pcfg.fa_nom_m3h
        m1_nom = pcfg.alpha_calc_nom * pcfg.m_tot_nom_th
        m2_nom = max(1.0, (1.0 - pcfg.alpha_calc_nom - pcfg.calcine_f3_frac) * pcfg.m_tot_nom_th)

        if advance_filters:
            aob1 = self._aob_1.update(fa1 / fa1_nom)
            aob2 = self._aob_2.update(fa2 / fa2_nom)
            mob1 = self._mob_1.update(m1 / m1_nom)
            mob2 = self._mob_2.update(m2 / m2_nom)
            mob3 = self._mob_3.update(m3 / 10.0) if self.expose_m3 else 0.0
            supl = self._sup_lag.update(fsup / pcfg.fsup_nom_m3h)
            mixl = self._mix_lag.update(fmix / pcfg.fmix_nom_m3h)
        else:
            aob1 = float(self._aob_1.buf[-1])
            aob2 = float(self._aob_2.buf[-1])
            mob1 = float(self._mob_1.buf[-1])
            mob2 = float(self._mob_2.buf[-1])
            mob3 = float(self._mob_3.buf[-1]) if self.expose_m3 else 0.0
            supl = float(self._sup_lag.buf[-1])
            mixl = float(self._mix_lag.buf[-1])

        rcfg = self.cfg.reward
        ph_err = ph3 - rcfg.target_ph
        ph_norm = ph_err / 0.25
        band_excess = max(0.0, ph3 - rcfg.band_high) - max(0.0, rcfg.band_low - ph3)
        w30 = phs[-min(30, len(phs)) :]
        ph_std30 = float(np.std(w30)) if len(w30) > 1 else 0.0

        fa_tot = fa1 + fa2
        m_tot = m1 + m2 + m3
        fa_lag_tot = fa1_nom * aob1 + fa2_nom * aob2
        m_lag_tot = m1_nom * mob1 + m2_nom * mob2 + (10.0 * mob3 if self.expose_m3 else 0.0)

        feat_list = [
            ph_norm,
            ph_err,
            band_excess,
            self._dph_ema,
            self._slope_over(phs, 5),
            self._slope_over(phs, 15),
            self._slope_over(phs, 30),
            self._slope_over(phs, 60),
            ph_std30,
            fa_tot / pcfg.fa_nom_m3h,
            fa1 / max(fa_tot, 1e-3),
            aob1,
            aob2,
            m1 / m1_nom,
            m2 / m2_nom,
            m1 / max(m_tot, 1e-3),
            mob1,
            mob2,
            fsup / pcfg.fsup_nom_m3h,
            fmix / pcfg.fmix_nom_m3h,
            supl,
            mixl,
            fa_tot / max(m_tot, 1e-3),
            fa_lag_tot / max(m_lag_tot, 1e-3),
        ]
        if self.expose_m3:
            feat_list.extend([m3 / 10.0, mob3])
        feats = np.array(feat_list, dtype=np.float32)
        return {"features": feats, "history": hist, "history_mask": mask}


class ZhuyeNeutralLeachEnv:
    """Zero-leakage industrial simulation environment for Tanks 1# -> 2# -> 3# (dt = 1 min)."""

    def __init__(self, cfg: LeachBenchmarkConfig | None = None):
        self.cfg = cfg or LeachBenchmarkConfig()
        self.cfg.validate()

        self.dual_valve_mode = bool(self.cfg.disturbance.enable_v21_dual_valve_and_m3)
        self.expose_m3 = bool(self.cfg.instrument.expose_m3_meas)

        self.plant = ZhuyeThreeTankPlant(self.cfg.plant)
        if getattr(self.cfg.disturbance, "enable_v22_regime_week", False):
            self.exo_gen = RegimeWeekGenerator(
                self.cfg.plant,
                self.cfg.disturbance,
                total_minutes=self.cfg.max_steps + 35,
            )
        elif self.dual_valve_mode:
            self.exo_gen = Async120hDualValveGenerator(
                self.cfg.plant,
                self.cfg.disturbance,
                total_minutes=self.cfg.max_steps + 35,
            )
        else:
            self.exo_gen = ExogenousRegimeGenerator(self.cfg.plant, self.cfg.disturbance)
        self.actuator = SpentAcidActuator(self.cfg.plant, self.cfg.instrument)
        self.dual_actuator = DualSpentAcidActuator(self.cfg.plant, self.cfg.instrument)
        self.ph_sensor = BypassPHSensor(self.cfg.instrument)
        self.flow_sensors = DCSFlowSensorBank(self.cfg.instrument)
        self.historian = CausalLeachHistorian(self.cfg)

        self._rng_plant = np.random.default_rng(0)
        self._rng_exo = np.random.default_rng(1)
        self._rng_ph = np.random.default_rng(2)
        self._rng_flow = np.random.default_rng(3)
        self._rng_act = np.random.default_rng(4)

        self._step_idx = 0
        self._cur_exo: ExogenousSample | None = None
        self._cur_dcs: DCSMeasurement | None = None
        self._prev_fa_exec = self.cfg.plant.fa_nom_m3h
        self._diagnostics: list[dict[str, float | int | bool]] = []

    def reset(self, *, seed: int = 0) -> tuple[dict[str, np.ndarray], dict]:
        ss = np.random.SeedSequence(int(seed))
        s_plant, s_exo, s_ph, s_flow = ss.spawn(4)
        self._rng_plant = np.random.default_rng(s_plant)
        self._rng_exo = np.random.default_rng(s_exo)
        self._rng_ph = np.random.default_rng(s_ph)
        self._rng_flow = np.random.default_rng(s_flow)
        # Independent actuator-drift stream (never alters ss.spawn(4) indices!)
        self._rng_act = np.random.default_rng(np.random.SeedSequence([int(seed), 202609, 555]))

        self._step_idx = 0
        self._diagnostics.clear()

        exo0 = self.exo_gen.reset(self._rng_exo)
        is_s5 = self.cfg.disturbance.scenario == "S5_ood_combined"
        if is_s5:
            self.plant.set_episode_mismatch((0.82, 0.82, 0.82), 0.92)
        elif self.cfg.disturbance.enable_v2_vessel_mismatch:
            s_mis = ss.spawn(1)[0]
            rng_mis = np.random.default_rng(s_mis)
            v_lo, v_hi = self.cfg.disturbance.vessel_vol_mult_bounds
            k_lo, k_hi = self.cfg.disturbance.kinetic_prefactor_mult_bounds
            v_mults = (
                float(rng_mis.uniform(v_lo, v_hi)),
                float(rng_mis.uniform(v_lo, v_hi)),
                float(rng_mis.uniform(v_lo, v_hi)),
            )
            k_mult = float(rng_mis.uniform(k_lo, k_hi))
            self.plant.set_episode_mismatch(v_mults, k_mult)
        else:
            self.plant.set_episode_mismatch((1.0, 1.0, 1.0), 1.0)

        if self.cfg.disturbance.enable_v21_wide_regimes:
            # Two-stage reaction-invariant steady-state solver (350m + 250m = 600m total, zero extra cost):
            # Stage 1 integrates initial stoichiometric guess to read actual unreacted slow-ZnO carryover under
            # this episode's exact (exo0, V_eff, k_kin, theta_fast, mult_slow); Stage 2 solves exact invariant Fa*
            # so t = -100m starts cleanly anchored around pH3 ~ 3.25 across ALL LOW/MID/HIGH & OOD combinations.
            fa_guess = float(np.clip(self.exo_gen.initial_fa_est_m3h, self.cfg.plant.fa_min_m3h, self.cfg.plant.fa_max_m3h))

            def _split_dual_ss(fa_tot_val: float) -> tuple[float, float]:
                lo1, hi1 = self.cfg.plant.fa1_bounds_m3h
                lo2, hi2 = self.cfg.plant.fa2_bounds_m3h
                is_v22 = bool(getattr(self.cfg.disturbance, "enable_v22_regime_week", False))
                min_ore_guard = float(self.cfg.multi_rate.fa1_min_acid_ore_ratio) + (0.05 if is_v22 else 0.10)
                max_r2_ss = float(self.cfg.multi_rate.fa2_split_comfort_max)
                if is_v22:
                    b_ss = 58.4 + 1.65 * (exo0.m1_true_th - 22.5) - 1.35 * (exo0.m2_true_th - 18.5) - 1.8 * exo0.m3_true_th
                else:
                    b_ss = 54.0 + 1.65 * (exo0.m1_true_th - 23.0) - 1.35 * (exo0.m2_true_th - 17.5)
                f1_v = max(lo1, min_ore_guard * exo0.m1_true_th, 0.5 * (fa_tot_val + b_ss))
                f1_v = float(np.clip(f1_v, lo1, hi1))
                f2_v = fa_tot_val - f1_v
                if f2_v > max_r2_ss * fa_tot_val and exo0.m3_true_th < 1.0:
                    shift_ss = f2_v - max_r2_ss * fa_tot_val
                    f1_v = float(np.clip(f1_v + shift_ss, lo1, hi1))
                    f2_v = fa_tot_val - f1_v
                if f2_v < 5.5:
                    f1_v = float(np.clip(fa_tot_val, lo1, hi1))
                    f2_v = float(np.clip(fa_tot_val - f1_v, lo2, hi2))
                elif f2_v > hi2:
                    f1_v = float(np.clip(f1_v + (f2_v - hi2), lo1, hi1))
                    f2_v = hi2
                return f1_v, float(np.clip(f2_v, lo2, hi2))

            def _make_u(fa_val: float) -> PlantStepInputs:
                if self.dual_valve_mode:
                    fa1_u, fa2_u = _split_dual_ss(fa_val)
                else:
                    fa1_u = exo0.alpha_acid_true * fa_val
                    fa2_u = (1.0 - exo0.alpha_acid_true) * fa_val
                return PlantStepInputs(
                    fa1_m3h=fa1_u,
                    fa2_m3h=fa2_u,
                    fsup_m3h=exo0.fsup_true_m3h,
                    fmix_m3h=exo0.fmix_true_m3h,
                    m1_th=exo0.m1_true_th,
                    m2_th=exo0.m2_true_th,
                    m3_th=exo0.m3_true_th,
                    cf_gl=exo0.cf_true_gl,
                    csup_gl=exo0.csup_true_gl,
                    cmix_gl=exo0.cmix_true_gl,
                    beta_sol=exo0.beta_sol_true,
                    temp_c=exo0.temp_true_c,
                    theta_fast_zno=exo0.theta_fast_true,
                    mult_fast=exo0.mult_fast_true,
                    mult_slow=exo0.mult_slow_true,
                    f_unmeas_m3h=exo0.f_unmeas_true_m3h,
                    cf_unmeas_gl=self.cfg.disturbance.cf_unmeas_gl,
                    zn_unmeas_gl=self.cfg.disturbance.zn_unmeas_gl,
                    fe3_sup_gl=exo0.fe3_sup_true_gl,
                )

            ss_pre = self.plant.compute_steady_state(_make_u(fa_guess), horizon_min=350)
            x3 = ss_pre[2]
            pc = self.cfg.plant
            h_tgt = (10.0 ** (-self.cfg.controller.target_ph)) / pc.gamma_h
            dt_k = exo0.temp_true_c - pc.temp_nom_c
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
            w_zn_ox = max(0.01, pc.w_zn_tot * exo0.beta_sol_true - pc.w_zn_sulf)
            w_zno_act = w_zn_ox * (M_ZNO / M_ZN)
            m_tot_kg_min = (exo0.m1_true_th + exo0.m2_true_th + exo0.m3_true_th) * (1000.0 / 60.0)
            j_solid_inv = -m_tot_kg_min * (2.0 * w_zno_act / M_ZNO + 6.0 * pc.w_fe2o3_react / M_FE2O3)
            q_sup = exo0.fsup_true_m3h / 60.0
            q_mix = exo0.fmix_true_m3h / 60.0
            q_unm = max(0.0, exo0.f_unmeas_true_m3h) / 60.0
            ch_fa = 2.0 * exo0.cf_true_gl / M_H2SO4
            ch_sup = 2.0 * exo0.csup_true_gl / M_H2SO4
            ch_mix = 2.0 * exo0.cmix_true_gl / M_H2SO4
            ch_unm = 2.0 * self.cfg.disturbance.cf_unmeas_gl / M_H2SO4
            num = (q_sup + q_mix + q_unm) * inv_star - (q_sup * ch_sup + q_mix * ch_mix + q_unm * ch_unm + j_solid_inv)
            den = max(0.5, ch_fa - inv_star)
            fa_exact = float(np.clip((num / den) * 60.0, pc.fa_min_m3h, pc.fa_max_m3h))

            if self.dual_valve_mode:
                f1_r, f2_r = _split_dual_ss(fa_exact)
                fa1_0, fa2_0 = self.dual_actuator.reset(f1_r, f2_r, rng=self._rng_act)
                fa0 = fa1_0 + fa2_0
                self.exo_gen.initial_fa_est_m3h = fa0
                u_dual0 = PlantStepInputs(
                    fa1_m3h=fa1_0,
                    fa2_m3h=fa2_0,
                    fsup_m3h=exo0.fsup_true_m3h,
                    fmix_m3h=exo0.fmix_true_m3h,
                    m1_th=exo0.m1_true_th,
                    m2_th=exo0.m2_true_th,
                    m3_th=exo0.m3_true_th,
                    cf_gl=exo0.cf_true_gl,
                    csup_gl=exo0.csup_true_gl,
                    cmix_gl=exo0.cmix_true_gl,
                    beta_sol=exo0.beta_sol_true,
                    temp_c=exo0.temp_true_c,
                    theta_fast_zno=exo0.theta_fast_true,
                    mult_fast=exo0.mult_fast_true,
                    mult_slow=exo0.mult_slow_true,
                    f_unmeas_m3h=exo0.f_unmeas_true_m3h,
                    cf_unmeas_gl=self.cfg.disturbance.cf_unmeas_gl,
                    zn_unmeas_gl=self.cfg.disturbance.zn_unmeas_gl,
                    fe3_sup_gl=exo0.fe3_sup_true_gl,
                )
                snap0 = self.plant.reset_to_inputs(
                    u_dual0,
                    self._rng_plant,
                    jitter_std=self.cfg.warm_jitter_std,
                    cache_key=None,
                )
            else:
                fa0 = self.actuator.reset(fa_exact)
                self.exo_gen.initial_fa_est_m3h = fa0
                snap0 = self.plant.reset_to_inputs(
                    _make_u(fa0),
                    self._rng_plant,
                    jitter_std=self.cfg.warm_jitter_std,
                    cache_key=None,
                )
                fa1_0 = exo0.alpha_acid_true * fa0
                fa2_0 = (1.0 - exo0.alpha_acid_true) * fa0
        else:
            snap0 = self.plant.reset(self._rng_plant, jitter_std=self.cfg.warm_jitter_std)
            fa0 = self.actuator.reset(self.cfg.plant.fa_nom_m3h)
            fa1_0 = exo0.alpha_acid_true * fa0
            fa2_0 = (1.0 - exo0.alpha_acid_true) * fa0
        self._prev_fa_exec = fa0

        if getattr(self.cfg.disturbance, "enable_v22_regime_week", False):
            enable_ph_drift = bool(self.cfg.disturbance.enable_secondary_disturbances)
        else:
            enable_ph_drift = self.cfg.disturbance.scenario != "S1_stationary_grade"
        ph3_m0 = self.ph_sensor.reset(
            self._rng_ph, snap0["pH3_true"], enable_drift=enable_ph_drift, is_s5_ood=is_s5
        )
        self.flow_sensors.reset(self._rng_flow, enable_drift=exo0.enable_belt_drift)
        fl0 = self.flow_sensors.measure_flows(
            self._rng_flow, fa1_true=fa1_0, fa2_true=fa2_0, exo=exo0, advance_drift=False
        )

        dcs0 = DCSMeasurement(
            ph3_meas=ph3_m0,
            fa1_meas_m3h=fl0["fa1_meas"],
            fa2_meas_m3h=fl0["fa2_meas"],
            m1_meas_th=fl0["m1_meas"],
            m2_meas_th=fl0["m2_meas"],
            fsup_meas_m3h=fl0["fsup_meas"],
            fmix_meas_m3h=fl0["fmix_meas"],
            m3_meas_th=fl0["m3_meas"],
            expose_m3=self.expose_m3,
        )
        self._cur_exo = exo0
        self._cur_dcs = dcs0
        obs = self.historian.reset(dcs0)
        return obs, {
            "step": 0,
            "pH3_meas": ph3_m0,
            "fa0_m3h": fa0,
            "fa1_0_m3h": fa1_0,
            "fa2_0_m3h": fa2_0,
        }

    def _compute_reward_and_cost(self, ph3_true: float, fa_exec: float) -> tuple[float, float]:
        rc = self.cfg.reward
        norm_dev = (ph3_true - rc.target_ph) / (0.5 * (rc.band_high - rc.band_low))
        in_band = rc.band_low <= ph3_true <= rc.band_high
        r_track = (1.0 - rc.in_band_quad_weight * (norm_dev ** 2)) if in_band else (1.0 - rc.in_band_quad_weight)

        over_acid = max(0.0, rc.band_low - ph3_true)
        under_acid = max(0.0, ph3_true - rc.band_high)
        slew = (fa_exec - self._prev_fa_exec) / rc.slew_norm_m3h

        reward = (
            r_track
            - rc.over_acid_weight * (over_acid ** 2)
            - rc.under_acid_weight * (under_acid ** 2)
            - rc.slew_penalty_weight * (slew ** 2)
        )
        cost = 0.0 if in_band else 1.0
        return float(reward), float(cost)

    def step(self, fa_cmd_m3h: float | tuple[float, float] | np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict]:
        if self._cur_exo is None or self._cur_dcs is None:
            raise RuntimeError("Environment must be reset() before step().")

        exo_k = self._cur_exo
        k_exo_idx = self._step_idx
        pc = self.cfg.plant

        if self.dual_valve_mode:
            arr_cmd = np.asarray(fa_cmd_m3h, dtype=np.float64).reshape(-1)
            if arr_cmd.size >= 2:
                fa1_req = float(np.clip(arr_cmd[0], *pc.fa1_bounds_m3h))
                fa2_req = float(np.clip(arr_cmd[1], *pc.fa2_bounds_m3h))
            else:
                tot_req = float(np.clip(arr_cmd[0], pc.fa_min_m3h, pc.fa_max_m3h))
                fa1_req = float(np.clip(pc.alpha_acid_nom * tot_req, *pc.fa1_bounds_m3h))
                fa2_req = float(np.clip(tot_req - fa1_req, *pc.fa2_bounds_m3h))
            fa_req = fa1_req + fa2_req
            fa_true, fa1_true, fa2_true = self.dual_actuator.step(fa1_req, fa2_req, rng=self._rng_act)
        else:
            fa_req = float(np.clip(float(np.asarray(fa_cmd_m3h).reshape(-1)[0]), pc.fa_min_m3h, pc.fa_max_m3h))
            fa1_req = exo_k.alpha_acid_true * fa_req
            fa2_req = (1.0 - exo_k.alpha_acid_true) * fa_req
            fa_true, fa1_true, fa2_true = self.actuator.step(fa_req, exo_k.alpha_acid_true)

        # 2. Integrate 24-state 3-tank CSTR ODE by 1.0 min (6 x 10s RK4)
        p_in = PlantStepInputs(
            fa1_m3h=fa1_true,
            fa2_m3h=fa2_true,
            fsup_m3h=exo_k.fsup_true_m3h,
            fmix_m3h=exo_k.fmix_true_m3h,
            m1_th=exo_k.m1_true_th,
            m2_th=exo_k.m2_true_th,
            m3_th=exo_k.m3_true_th,
            cf_gl=exo_k.cf_true_gl,
            csup_gl=exo_k.csup_true_gl,
            cmix_gl=exo_k.cmix_true_gl,
            beta_sol=exo_k.beta_sol_true,
            temp_c=exo_k.temp_true_c,
            theta_fast_zno=exo_k.theta_fast_true,
            mult_fast=exo_k.mult_fast_true,
            mult_slow=exo_k.mult_slow_true,
            f_unmeas_m3h=exo_k.f_unmeas_true_m3h,
            cf_unmeas_gl=self.cfg.disturbance.cf_unmeas_gl,
            zn_unmeas_gl=self.cfg.disturbance.zn_unmeas_gl,
            fe3_sup_gl=exo_k.fe3_sup_true_gl,
        )
        snap_next = self.plant.step_one_minute(p_in)

        # 3. Compute step reward and safety violation cost
        reward, cost = self._compute_reward_and_cost(snap_next["pH3_true"], fa_true)
        delta_fa = abs(fa_true - self._prev_fa_exec)
        self._prev_fa_exec = fa_true
        self._step_idx += 1

        # 4. Sample causal DCS measurement & advance exogenous feeds to t_{k+1}
        if getattr(self.cfg.disturbance, "enable_v22_regime_week", False):
            enable_ph_drift = bool(self.cfg.disturbance.enable_secondary_disturbances)
        else:
            enable_ph_drift = self.cfg.disturbance.scenario != "S1_stationary_grade"
        ph3_m_next = self.ph_sensor.measure(
            self._rng_ph, snap_next["pH3_true"], enable_drift=enable_ph_drift, advance=True
        )
        if self.dual_valve_mode:
            # Measure exact 1-min flows over [t_k, t_{k+1}) (zero 1-min future peek, exact _diagnostics sync)
            fl_next = self.flow_sensors.measure_flows(
                self._rng_flow, fa1_true=fa1_true, fa2_true=fa2_true, exo=exo_k, advance_drift=True
            )
            exo_next = self.exo_gen.step(self._rng_exo)
        else:
            exo_next = self.exo_gen.step(self._rng_exo)
            fl_next = self.flow_sensors.measure_flows(
                self._rng_flow, fa1_true=fa1_true, fa2_true=fa2_true, exo=exo_next, advance_drift=True
            )
        dcs_next = DCSMeasurement(
            ph3_meas=ph3_m_next,
            fa1_meas_m3h=fl_next["fa1_meas"],
            fa2_meas_m3h=fl_next["fa2_meas"],
            m1_meas_th=fl_next["m1_meas"],
            m2_meas_th=fl_next["m2_meas"],
            fsup_meas_m3h=fl_next["fsup_meas"],
            fmix_meas_m3h=fl_next["fmix_meas"],
            m3_meas_th=fl_next["m3_meas"],
            expose_m3=self.expose_m3,
        )

        self._cur_exo = exo_next
        self._cur_dcs = dcs_next
        next_obs = self.historian.push(dcs_next)

        terminated = False
        truncated = self._step_idx >= self.cfg.max_steps

        iso_mask = getattr(self.exo_gen, "iso_shift_mask", None)
        iso_active = bool(iso_mask[min(k_exo_idx, len(iso_mask) - 1)]) if iso_mask is not None else False
        s_zno_1 = float(self.plant.state[0, IDX_S_ZNO_F] + self.plant.state[0, IDX_S_ZNO_S])
        s_zno_3 = float(self.plant.state[2, IDX_S_ZNO_F] + self.plant.state[2, IDX_S_ZNO_S])

        # 5. Log full privileged diagnostics strictly outside `next_obs`
        self._diagnostics.append(
            {
                "step": self._step_idx,
                "time_min": float(self._step_idx),
                "time_hr": float(self._step_idx) / 60.0,
                # True vs measured pH across tanks
                "pH1_true": snap_next["pH1_true"],
                "pH2_true": snap_next["pH2_true"],
                "pH3_true": snap_next["pH3_true"],
                "pH3_meas": ph3_m_next,
                # Commanded, true, and measured spent acid flows
                "fa_cmd_m3h": fa_req,
                "fa1_cmd_m3h": fa1_req,
                "fa2_cmd_m3h": fa2_req,
                "fa_true_m3h": fa_true,
                "fa1_true_m3h": fa1_true,
                "fa2_true_m3h": fa2_true,
                "fa1_meas_m3h": fl_next["fa1_meas"],
                "fa2_meas_m3h": fl_next["fa2_meas"],
                "valve_gain1_mult": float(self.dual_actuator.gain1_mult) if self.dual_valve_mode else 1.0,
                "valve_gain2_mult": float(self.dual_actuator.gain2_mult) if self.dual_valve_mode else 1.0,
                "alpha_acid_true": fa1_true / max(fa_true, 1e-6) if self.dual_valve_mode else exo_k.alpha_acid_true,
                # True and measured calcine & liquor feeds (applied during step k)
                "m_tot_true_th": exo_k.m_tot_th,
                "m1_true_th": exo_k.m1_true_th,
                "m2_true_th": exo_k.m2_true_th,
                "m3_true_th": exo_k.m3_true_th,
                "m1_meas_th": fl_next["m1_meas"],
                "m2_meas_th": fl_next["m2_meas"],
                "m3_meas_th": fl_next["m3_meas"],
                "iso_shift_active": iso_active,
                "iso_wake_active": bool(getattr(exo_k, "iso_wake_active", False)),
                "fmix_off_active": bool(getattr(exo_k, "fmix_off_active", False)),
                "fmix_wake_active": bool(getattr(exo_k, "fmix_wake_active", False)),
                "regime_id": int(exo_k.regime_id),
                "regime_flag": int(getattr(exo_k, "regime_flag", 0)),
                "regime_name": REGIME_ID_TO_NAME.get(int(exo_k.regime_id), "R1"),
                "macro_regime_id": int(exo_k.macro_regime_id),
                "mins_since_hidden_switch": int(exo_k.mins_since_hidden_switch),
                "alpha_calc_true": exo_k.alpha_calc_true,
                "fsup_true_m3h": exo_k.fsup_true_m3h,
                "fmix_true_m3h": exo_k.fmix_true_m3h,
                "fsup_meas_m3h": fl_next["fsup_meas"],
                "fmix_meas_m3h": fl_next["fmix_meas"],
                # Hidden compositions, temperature & process KPIs
                "cf_true_gl": exo_k.cf_true_gl,
                "csup_true_gl": exo_k.csup_true_gl,
                "fe3_sup_true_gl": exo_k.fe3_sup_true_gl,
                "cmix_true_gl": exo_k.cmix_true_gl,
                "beta_sol_true": exo_k.beta_sol_true,
                "theta_fast_true": exo_k.theta_fast_true,
                "mult_slow_true": exo_k.mult_slow_true,
                "f_unmeas_true_m3h": exo_k.f_unmeas_true_m3h,
                "ph_is_holding": bool(self.ph_sensor.is_holding),
                "temp_true_c": exo_k.temp_true_c,
                "c_fe3_3_gl": snap_next["c_fe3_3_gl"],
                "c_zn_3_gl": snap_next["c_zn_3_gl"],
                "s_zno_1_gl": s_zno_1,
                "s_zno_3_gl": s_zno_3,
                "s_zno_s_3_gl": snap_next["s_zno_s_3"],
                "zn_leach_eff_pct": snap_next["zn_leach_eff_pct"],
                # Control metrics
                "delta_fa_m3h": delta_fa,
                "reward": reward,
                "cost": cost,
                "terminated": terminated,
                "truncated": truncated,
            }
        )

        info = {
            "step": self._step_idx,
            "executed_action": (fa1_true, fa2_true) if self.dual_valve_mode else fa_true,
            "cost": cost,
            "pH3_meas": ph3_m_next,
        }
        return next_obs, reward, terminated, truncated, info

    def get_diagnostics(self) -> list[dict]:
        return list(self._diagnostics)
