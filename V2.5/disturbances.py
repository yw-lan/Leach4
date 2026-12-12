"""Continuous 48-hour non-shutdown exogenous feed and hidden drift generators.

Implements the four progressive scenarios:
    - S1_stationary_grade : Shift load changes + split fluctuations; ALL hidden compositions fixed.
    - S2_acid_tank_switch : S1 + piecewise spent-acid tank switching Cf(t) every 6-9 hours.
    - S3_multi_ou_drift   : S1 + simultaneous bounded OU drifts in Cf, Csup, Cmix, beta_sol, T, belt bias.
    - S4_compound_stress  : Counter-phase high-amplitude shift surges + tank switching + multi-OU drifts.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from config import DisturbanceConfig, PlantConfig


@dataclass
class ExogenousSample:
    """True exogenous operating conditions at minute k (strictly continuous, non-zero)."""

    m_tot_th: float
    m1_true_th: float
    m2_true_th: float
    m3_true_th: float
    fsup_true_m3h: float
    fmix_true_m3h: float
    alpha_acid_true: float
    alpha_calc_true: float
    cf_true_gl: float
    csup_true_gl: float
    cmix_true_gl: float
    beta_sol_true: float
    temp_true_c: float
    enable_belt_drift: bool
    theta_fast_true: float = 0.78
    mult_fast_true: float = 1.0
    mult_slow_true: float = 1.0
    f_unmeas_true_m3h: float = 0.0
    fe3_sup_true_gl: float = 2.45
    regime_id: int = 1
    macro_regime_id: int = 1
    mins_since_hidden_switch: int = 9999
    regime_flag: int = 0
    iso_wake_active: bool = False
    fmix_off_active: bool = False
    fmix_wake_active: bool = False
    latent_cluster_id: int = 0
    delta_fa_star_m3h: float = 0.0


class BoundedOUProcess:
    """Exact discrete-time Ornstein-Uhlenbeck process smoothly reflected/clamped to [low, high]."""

    def __init__(self, mean: float, bounds: tuple[float, float], tau_min: float, sigma: float):
        self.mean = float(mean)
        self.low = float(bounds[0])
        self.high = float(bounds[1])
        self.tau = max(1.0, float(tau_min))
        self.sigma = float(sigma)
        self.value = self.mean

    def reset(self, rng: np.random.Generator, *, start_at_mean: bool = False) -> float:
        if start_at_mean or self.sigma <= 0.0:
            self.value = self.mean
        else:
            init_std = min(0.35 * self.sigma, 0.25 * (self.high - self.low))
            self.value = float(np.clip(rng.normal(self.mean, init_std), self.low, self.high))
        return self.value

    def step(self, rng: np.random.Generator, dt_min: float = 1.0) -> float:
        if self.sigma <= 0.0:
            return self.value
        rho = math.exp(-dt_min / self.tau)
        step_std = self.sigma * math.sqrt(max(0.0, 1.0 - rho * rho))
        cand = self.mean + rho * (self.value - self.mean) + rng.normal(0.0, step_std)
        # Soft reflection near boundaries prevents artificial boundary pile-up
        if cand < self.low:
            cand = self.low + 0.4 * (self.low - cand)
        elif cand > self.high:
            cand = self.high - 0.4 * (cand - self.high)
        self.value = float(np.clip(cand, self.low, self.high))
        return self.value


class SmoothPlateauSchedule:
    """Shift-level piecewise-plateau schedule with smooth cosine transition ramps."""

    def __init__(
        self,
        nominal: float,
        bounds: tuple[float, float],
        hold_range_min: tuple[int, int],
        ramp_min: float,
        spread_frac: float = 0.68,
        force_alternate: bool = False,
    ):
        self.nominal = float(nominal)
        self.low = float(bounds[0])
        self.high = float(bounds[1])
        self.hold_range = hold_range_min
        self.ramp_min = max(1.0, float(ramp_min))
        self.spread_frac = float(spread_frac)
        self.force_alternate = bool(force_alternate)

        self._cur_target = self.nominal
        self._prev_target = self.nominal
        self._steps_in_seg = 0
        self._seg_len = 360

    def reset(self, rng: np.random.Generator, *, start_nominal: bool = True) -> float:
        if start_nominal:
            self._cur_target = self.nominal
        else:
            half_span = 0.5 * (self.high - self.low) * self.spread_frac
            self._cur_target = float(np.clip(self.nominal + rng.uniform(-half_span, half_span), self.low, self.high))
        self._prev_target = self._cur_target
        self._steps_in_seg = 0
        self._seg_len = int(rng.integers(self.hold_range[0] // 2, self.hold_range[1] // 2 + 1))
        return self._cur_target

    def step(self, rng: np.random.Generator, *, bias_hint: float | None = None) -> float:
        self._steps_in_seg += 1
        if self._steps_in_seg >= self._seg_len:
            self._prev_target = self._cur_target
            half_span = 0.5 * (self.high - self.low) * self.spread_frac
            if bias_hint is not None:
                center = self.nominal + bias_hint * half_span * 0.68
                raw = rng.normal(center, 0.34 * half_span)
            elif self.force_alternate:
                sign = -1.0 if (self._cur_target >= self.nominal) else 1.0
                if rng.random() < 0.20:
                    sign *= -1.0
                mag = rng.uniform(0.45 * half_span, 0.98 * half_span)
                raw = self.nominal + sign * mag
            else:
                raw = self.nominal + rng.uniform(-half_span, half_span)
            self._cur_target = float(np.clip(raw, self.low, self.high))
            self._steps_in_seg = 0
            self._seg_len = int(rng.integers(self.hold_range[0], self.hold_range[1] + 1))

        if self._steps_in_seg < self.ramp_min:
            w = 0.5 * (1.0 - math.cos(math.pi * self._steps_in_seg / self.ramp_min))
            return self._prev_target + w * (self._cur_target - self._prev_target)
        return self._cur_target


class ExogenousRegimeGenerator:
    """Generates strictly continuous 48h feeds, branch split drifts, and S1-S4 hidden states."""

    def __init__(self, plant_cfg: PlantConfig, dist_cfg: DisturbanceConfig):
        self.pcfg = plant_cfg
        self.dcfg = dist_cfg

        is_stress = dist_cfg.scenario in ("S4_compound_stress", "S5_ood_combined")
        load_spread = 0.85 if is_stress else 0.68
        hold_rng = (200, 340) if is_stress else dist_cfg.shift_hold_min_range

        # Shift-level plateau + short-term OU fluctuations for measurable feeds
        self.m_sched = SmoothPlateauSchedule(
            plant_cfg.m_tot_nom_th, dist_cfg.m_tot_bounds_th, hold_rng, dist_cfg.shift_ramp_min, load_spread
        )
        self.fsup_sched = SmoothPlateauSchedule(
            plant_cfg.fsup_nom_m3h, dist_cfg.fsup_bounds_m3h, hold_rng, dist_cfg.shift_ramp_min, load_spread
        )
        self.fmix_sched = SmoothPlateauSchedule(
            plant_cfg.fmix_nom_m3h, dist_cfg.fmix_bounds_m3h, hold_rng, dist_cfg.shift_ramp_min, load_spread
        )

        self.m_ripple = BoundedOUProcess(0.0, (-2.2, 2.2), tau_min=18.0, sigma=0.85)
        self.fsup_ripple = BoundedOUProcess(0.0, (-14.0, 14.0), tau_min=22.0, sigma=5.5)
        self.fmix_ripple = BoundedOUProcess(0.0, (-9.0, 9.0), tau_min=25.0, sigma=3.8)

        # Branch split OU fluctuations (always active in S1-S4 per design specification)
        self.alpha_acid_ou = BoundedOUProcess(
            plant_cfg.alpha_acid_nom,
            dist_cfg.alpha_acid_bounds,
            dist_cfg.alpha_acid_tau_min,
            dist_cfg.alpha_acid_sigma,
        )
        self.alpha_calc_ou = BoundedOUProcess(
            plant_cfg.alpha_calc_nom,
            dist_cfg.alpha_calc_bounds,
            dist_cfg.alpha_calc_tau_min,
            dist_cfg.alpha_calc_sigma,
        )

        # Hidden drift processes
        self.cf_tank_sched = SmoothPlateauSchedule(
            plant_cfg.cf_nom_gl,
            dist_cfg.cf_bounds_gl,
            dist_cfg.cf_switch_hold_min_range,
            dist_cfg.cf_switch_ramp_min,
            spread_frac=0.90,
            force_alternate=True,
        )
        self.cf_ou = BoundedOUProcess(
            plant_cfg.cf_nom_gl, dist_cfg.cf_bounds_gl, dist_cfg.cf_ou_tau_min, dist_cfg.cf_ou_sigma_gl
        )
        self.csup_ou = BoundedOUProcess(
            plant_cfg.csup_nom_gl, dist_cfg.csup_bounds_gl, dist_cfg.csup_ou_tau_min, dist_cfg.csup_ou_sigma_gl
        )
        self.cmix_ou = BoundedOUProcess(
            plant_cfg.cmix_nom_gl, dist_cfg.cmix_bounds_gl, dist_cfg.cmix_ou_tau_min, dist_cfg.cmix_ou_sigma_gl
        )
        self.beta_ou = BoundedOUProcess(
            plant_cfg.beta_sol_nom, dist_cfg.beta_sol_bounds, dist_cfg.beta_sol_ou_tau_min, dist_cfg.beta_sol_ou_sigma
        )
        self.temp_ou = BoundedOUProcess(
            plant_cfg.temp_nom_c, dist_cfg.temp_bounds_c, dist_cfg.temp_ou_tau_min, dist_cfg.temp_ou_sigma_c
        )

        # V2 additional batch / regime schedules (only stepped when V2 flags or S5 are active)
        self._v2_active = bool(
            dist_cfg.enable_v2_calcine_batches
            or dist_cfg.enable_v2_acid_jumps
            or dist_cfg.enable_v2_unmeasured_water
            or dist_cfg.scenario == "S5_ood_combined"
        )
        is_s5 = dist_cfg.scenario == "S5_ood_combined"
        cf_b = (136.0, 196.0) if is_s5 else dist_cfg.cf_bounds_gl
        cf_nom = 164.0 if is_s5 else plant_cfg.cf_nom_gl
        if is_s5:
            self.cf_tank_sched = SmoothPlateauSchedule(
                cf_nom, cf_b, (210, 360), dist_cfg.cf_switch_ramp_min, 0.92, True
            )
            self.cf_ou = BoundedOUProcess(cf_nom, cf_b, dist_cfg.cf_ou_tau_min, 8.5)

        self.csup_sched = SmoothPlateauSchedule(
            plant_cfg.csup_nom_gl,
            dist_cfg.csup_bounds_gl,
            dist_cfg.csup_switch_hold_min_range,
            dist_cfg.csup_switch_ramp_min,
            spread_frac=0.80,
        )
        self.csup_ripple = BoundedOUProcess(0.0, (-4.5, 4.5), tau_min=dist_cfg.csup_ou_tau_min, sigma=1.8)

        beta_b = (0.83, 0.95) if is_s5 else dist_cfg.beta_sol_bounds
        theta_b = (0.46, 0.62) if is_s5 else dist_cfg.theta_fast_batch_bounds
        theta_nom = 0.54 if is_s5 else plant_cfg.theta_fast_zno
        mslow_b = (0.62, 0.90) if is_s5 else dist_cfg.mult_slow_batch_bounds
        mslow_nom = 0.76 if is_s5 else 1.0

        self.beta_batch_sched = SmoothPlateauSchedule(
            plant_cfg.beta_sol_nom,
            beta_b,
            dist_cfg.calcine_batch_hold_min_range,
            dist_cfg.calcine_batch_ramp_min,
            spread_frac=0.92,
        )
        self.beta_ripple = BoundedOUProcess(0.0, (-0.014, 0.014), tau_min=90.0, sigma=0.006)
        self.theta_batch_sched = SmoothPlateauSchedule(
            theta_nom,
            theta_b,
            dist_cfg.calcine_batch_hold_min_range,
            dist_cfg.calcine_batch_ramp_min,
            spread_frac=0.92,
        )
        self.mult_slow_sched = SmoothPlateauSchedule(
            mslow_nom,
            mslow_b,
            dist_cfg.calcine_batch_hold_min_range,
            dist_cfg.calcine_batch_ramp_min,
            spread_frac=0.90,
        )
        self.mult_fast_sched = SmoothPlateauSchedule(
            1.0,
            dist_cfg.mult_fast_batch_bounds,
            dist_cfg.calcine_batch_hold_min_range,
            dist_cfg.calcine_batch_ramp_min,
            spread_frac=0.85,
        )
        unm_b = (6.0, 18.0) if is_s5 else dist_cfg.f_unmeas_bounds_m3h
        unm_nom = 11.0 if is_s5 else 0.45 * (unm_b[0] + unm_b[1])
        self.unmeas_sched = SmoothPlateauSchedule(
            unm_nom, unm_b, (180, 360), ramp_min=8.0, spread_frac=0.95
        )
        self.unmeas_ripple = BoundedOUProcess(0.0, (-3.0, 3.0), tau_min=35.0, sigma=1.4)
        self.fe3_sup_ou = BoundedOUProcess(
            0.0, (-0.85, 0.85), tau_min=dist_cfg.fe3_sup_ou_tau_min, sigma=dist_cfg.fe3_sup_ou_sigma_gl
        )

        self._cur_theta_fast = plant_cfg.theta_fast_zno
        self._cur_mult_fast = 1.0
        self._cur_mult_slow = 1.0
        self._cur_f_unmeas = 0.0
        self._cur_csup = plant_cfg.csup_nom_gl
        self._cur_beta = plant_cfg.beta_sol_nom
        self._cur_fe3_sup = plant_cfg.fe3_sup_gl

        # V2.1 Stage-A Industrial Realism switches (zero impact when False)
        self._v21_active = bool(
            dist_cfg.enable_v21_wide_regimes
            or dist_cfg.enable_v21_nonstationary_drift
            or dist_cfg.enable_v21_discrete_shocks
        )
        self.initial_regime_tag: str = "MID"
        self.initial_fa_est_m3h: float = float(plant_cfg.fa_nom_m3h)
        self.initial_regime_center: tuple[float, float, float, float] = (
            float(plant_cfg.m_tot_nom_th),
            float(plant_cfg.fsup_nom_m3h),
            float(plant_cfg.fmix_nom_m3h),
            float(plant_cfg.fa_nom_m3h),
        )
        # V2.1 internal runtime state (initialized in _reset_v21)
        self._v21_reg_idx: int = 1
        self._v21_reg_steps: int = 0
        self._v21_reg_hold: int = 480
        self._v21_m_prev: float = float(plant_cfg.m_tot_nom_th)
        self._v21_m_tgt: float = float(plant_cfg.m_tot_nom_th)
        self._v21_sup_prev: float = float(plant_cfg.fsup_nom_m3h)
        self._v21_sup_tgt: float = float(plant_cfg.fsup_nom_m3h)
        self._v21_mix_prev: float = float(plant_cfg.fmix_nom_m3h)
        self._v21_mix_tgt: float = float(plant_cfg.fmix_nom_m3h)
        self._v21_t_in_ramp: int = 999
        self._v21_ramp_len: float = float(dist_cfg.v21_regime_ramp_min)

        # V2.1 non-stationary dual-timescale hidden state variables
        self._v21_cf_ep_base: float = float(plant_cfg.cf_nom_gl)
        self._v21_beta_ep_base: float = float(plant_cfg.beta_sol_nom)
        self._v21_csup_ep_base: float = float(plant_cfg.csup_nom_gl)
        self._v21_cf_sched: SmoothPlateauSchedule | None = None
        self._v21_beta_sched: SmoothPlateauSchedule | None = None
        self._v21_csup_sched: SmoothPlateauSchedule | None = None
        self._v21_cf_ou: BoundedOUProcess | None = None
        self._v21_beta_ou: BoundedOUProcess | None = None
        self._v21_csup_ou: BoundedOUProcess | None = None

        # V2.1 discrete shock state machines (Fmix OFF, Fsup surge/drop, Calcine cutback)
        self._v21_mix_off_rem: int = 0
        self._v21_mix_next_off: int = 600
        self._v21_mix_gate: float = 1.0

        self._v21_sup_shock_rem: int = 0
        self._v21_sup_next_shock: int = 500
        self._v21_sup_shock_tgt: float = 0.0
        self._v21_sup_shock_cur: float = 0.0

        self._v21_m_drop_rem: int = 0
        self._v21_m_next_drop: int = 900
        self._v21_m_drop_frac: float = 0.0
        self._v21_m_drop_cur: float = 0.0

        # Orthogonal child RNG streams for paired Common Random Numbers (CRN) across M1->M6 ablations
        self._r_load = np.random.default_rng(0)
        self._r_acid = np.random.default_rng(1)
        self._r_grade = np.random.default_rng(2)
        self._r_mineral = np.random.default_rng(3)
        self._r_unmeas = np.random.default_rng(4)
        self._r_fe = np.random.default_rng(5)

    def reset(self, rng: np.random.Generator) -> ExogenousSample:
        if self._v21_active:
            return self._reset_v21(rng)

        scen = self.dcfg.scenario
        stationary = scen == "S1_stationary_grade"

        self._cur_theta_fast = self.pcfg.theta_fast_zno
        self._cur_mult_fast = 1.0
        self._cur_mult_slow = 1.0
        self._cur_f_unmeas = 0.0
        self._cur_csup = self.pcfg.csup_nom_gl
        self._cur_beta = self.pcfg.beta_sol_nom
        self._cur_fe3_sup = self.pcfg.fe3_sup_gl

        if not self._v2_active:
            self.m_sched.reset(rng, start_nominal=True)
            self.fsup_sched.reset(rng, start_nominal=True)
            self.fmix_sched.reset(rng, start_nominal=True)
            self.m_ripple.reset(rng, start_at_mean=True)
            self.fsup_ripple.reset(rng, start_at_mean=True)
            self.fmix_ripple.reset(rng, start_at_mean=True)
            self.alpha_acid_ou.reset(rng)
            self.alpha_calc_ou.reset(rng)
            self.cf_tank_sched.reset(rng, start_nominal=True)
            self.cf_ou.reset(rng, start_at_mean=stationary)
            self.csup_ou.reset(rng, start_at_mean=stationary)
            self.cmix_ou.reset(rng, start_at_mean=stationary)
            self.beta_ou.reset(rng, start_at_mean=stationary)
            self.temp_ou.reset(rng, start_at_mean=stationary)
            return self._current_sample(
                m_base=self.pcfg.m_tot_nom_th,
                fsup_base=self.pcfg.fsup_nom_m3h,
                fmix_base=self.pcfg.fmix_nom_m3h,
                cf_val=self.pcfg.cf_nom_gl,
            )

        # V2 paired-CRN initialization: spawn 6 strictly independent child streams from `rng`
        base_seed = int(rng.integers(0, 2**31 - 1))
        s_load, s_acid, s_grade, s_min, s_unm, s_fe = np.random.SeedSequence(base_seed).spawn(6)
        self._r_load = np.random.default_rng(s_load)
        self._r_acid = np.random.default_rng(s_acid)
        self._r_grade = np.random.default_rng(s_grade)
        self._r_mineral = np.random.default_rng(s_min)
        self._r_unmeas = np.random.default_rng(s_unm)
        self._r_fe = np.random.default_rng(s_fe)

        rl = self._r_load
        self.m_sched.reset(rl, start_nominal=True)
        self.fsup_sched.reset(rl, start_nominal=True)
        self.fmix_sched.reset(rl, start_nominal=True)
        self.m_ripple.reset(rl, start_at_mean=True)
        self.fsup_ripple.reset(rl, start_at_mean=True)
        self.fmix_ripple.reset(rl, start_at_mean=True)
        self.alpha_acid_ou.reset(rl)
        self.alpha_calc_ou.reset(rl)
        self.cmix_ou.reset(rl, start_at_mean=stationary)
        self.temp_ou.reset(rl, start_at_mean=stationary)

        is_s5 = scen == "S5_ood_combined"
        has_sec = scen in ("S3_multi_ou_drift", "S4_compound_stress", "S5_ood_combined")

        ra = self._r_acid
        self.cf_tank_sched.reset(ra, start_nominal=True)
        self.cf_ou.reset(ra, start_at_mean=stationary)
        self.csup_ou.reset(ra, start_at_mean=stationary)
        if self.dcfg.enable_v2_acid_jumps or is_s5:
            cf0 = self.cf_tank_sched.reset(ra, start_nominal=(scen == "S1_stationary_grade"))
            self._cur_csup = self.csup_sched.reset(ra, start_nominal=not has_sec)
            self.csup_ripple.reset(ra, start_at_mean=not has_sec)
        else:
            cf0 = self.pcfg.cf_nom_gl

        rg = self._r_grade
        self.beta_ou.reset(rg, start_at_mean=stationary)
        if self.dcfg.enable_v2_calcine_batches or is_s5:
            self._cur_beta = self.beta_batch_sched.reset(rg, start_nominal=not has_sec)
            self.beta_ripple.reset(rg, start_at_mean=not has_sec)

        rm = self._r_mineral
        if (self.dcfg.enable_v2_calcine_batches and self.dcfg.enable_v2_mineralogy_jumps) or is_s5:
            self._cur_theta_fast = (
                self.theta_batch_sched.reset(rm, start_nominal=False) if has_sec else self.pcfg.theta_fast_zno
            )
            self._cur_mult_slow = self.mult_slow_sched.reset(rm, start_nominal=False) if has_sec else 1.0
            self._cur_mult_fast = self.mult_fast_sched.reset(rm, start_nominal=False) if has_sec else 1.0

        ru = self._r_unmeas
        if self.dcfg.enable_v2_unmeasured_water or is_s5:
            if scen == "S1_stationary_grade":
                self._cur_f_unmeas = 0.0
            elif scen == "S2_acid_tank_switch":
                self._cur_f_unmeas = 0.4 * self.unmeas_sched.reset(ru, start_nominal=False)
            else:
                self._cur_f_unmeas = self.unmeas_sched.reset(ru, start_nominal=False)
            self.unmeas_ripple.reset(ru, start_at_mean=stationary)

        if self.dcfg.enable_v2_fe_sup_coupling:
            fe_jit = self.fe3_sup_ou.reset(self._r_fe, start_at_mean=not has_sec)
            if has_sec:
                fe_b = (1.20, 3.85) if is_s5 else self.dcfg.fe3_sup_bounds_gl
                fe_raw = self.pcfg.fe3_sup_gl + self.dcfg.fe3_sup_csup_slope * (self._cur_csup - self.pcfg.csup_nom_gl) + fe_jit
                self._cur_fe3_sup = float(np.clip(fe_raw, *fe_b))
            else:
                self._cur_fe3_sup = self.pcfg.fe3_sup_gl

        return self._current_sample(
            m_base=self.pcfg.m_tot_nom_th,
            fsup_base=self.pcfg.fsup_nom_m3h,
            fmix_base=self.pcfg.fmix_nom_m3h,
            cf_val=cf0 if scen != "S1_stationary_grade" else self.pcfg.cf_nom_gl,
        )

    def step(self, rng: np.random.Generator) -> ExogenousSample:
        if self._v21_active:
            return self._step_v21(rng)

        scen = self.dcfg.scenario
        if not self._v2_active:
            m_base = self.m_sched.step(rng)
            m_dev_sign = -1.0 if (m_base > self.pcfg.m_tot_nom_th) else 1.0
            hint = m_dev_sign if scen == "S4_compound_stress" else None
            fsup_base = self.fsup_sched.step(rng, bias_hint=hint)
            fmix_base = self.fmix_sched.step(rng)
            m_tot = float(np.clip(m_base + self.m_ripple.step(rng), *self.dcfg.m_tot_bounds_th))
            fsup = float(np.clip(fsup_base + self.fsup_ripple.step(rng), *self.dcfg.fsup_bounds_m3h))
            fmix = float(np.clip(fmix_base + self.fmix_ripple.step(rng), *self.dcfg.fmix_bounds_m3h))
            self.alpha_acid_ou.step(rng)
            self.alpha_calc_ou.step(rng)
            if scen == "S1_stationary_grade":
                cf_val = self.pcfg.cf_nom_gl
            elif scen == "S2_acid_tank_switch":
                cf_val = self.cf_tank_sched.step(rng)
            elif scen == "S3_multi_ou_drift":
                cf_val = self.cf_ou.step(rng)
                self.csup_ou.step(rng)
                self.cmix_ou.step(rng)
                self.beta_ou.step(rng)
                self.temp_ou.step(rng)
            elif scen == "S4_compound_stress":
                cf_jump = self.cf_tank_sched.step(rng)
                cf_rip = self.cf_ou.step(rng) - self.pcfg.cf_nom_gl
                cf_val = float(np.clip(cf_jump + 0.45 * cf_rip, *self.dcfg.cf_bounds_gl))
                self.csup_ou.step(rng)
                self.cmix_ou.step(rng)
                self.beta_ou.step(rng)
                self.temp_ou.step(rng)
            else:
                raise ValueError(f"Unknown scenario: {scen}")
            return self._current_sample(m_tot, fsup, fmix, cf_val)

        # V2 / S5 orthogonal-stream step branch
        rl, ra, rg, rm, ru = self._r_load, self._r_acid, self._r_grade, self._r_mineral, self._r_unmeas
        is_s5 = scen == "S5_ood_combined"
        has_sec = scen in ("S3_multi_ou_drift", "S4_compound_stress", "S5_ood_combined")

        m_base = self.m_sched.step(rl)
        m_dev_sign = -1.0 if (m_base > self.pcfg.m_tot_nom_th) else 1.0
        hint = m_dev_sign if scen in ("S4_compound_stress", "S5_ood_combined") else None
        fsup_base = self.fsup_sched.step(rl, bias_hint=hint)
        fmix_base = self.fmix_sched.step(rl)

        m_bounds = (39.5, 51.5) if is_s5 else self.dcfg.m_tot_bounds_th
        m_tot = float(np.clip(m_base + self.m_ripple.step(rl), *m_bounds))
        fsup = float(np.clip(fsup_base + self.fsup_ripple.step(rl), *self.dcfg.fsup_bounds_m3h))
        fmix = float(np.clip(fmix_base + self.fmix_ripple.step(rl), *self.dcfg.fmix_bounds_m3h))
        self.alpha_acid_ou.step(rl)
        self.alpha_calc_ou.step(rl)

        cf_b = (136.0, 196.0) if is_s5 else self.dcfg.cf_bounds_gl
        cf_center = 164.0 if is_s5 else self.pcfg.cf_nom_gl
        if scen == "S1_stationary_grade":
            cf_val = self.pcfg.cf_nom_gl
        elif self.dcfg.enable_v2_acid_jumps or is_s5 or scen in ("S2_acid_tank_switch", "S4_compound_stress"):
            cf_jump = self.cf_tank_sched.step(ra)
            cf_rip = self.cf_ou.step(ra) - cf_center
            cf_val = float(np.clip(cf_jump + 0.35 * cf_rip, *cf_b))
        else:
            cf_val = self.cf_ou.step(ra)

        if has_sec:
            self.cmix_ou.step(rl)
            self.temp_ou.step(rl)
            if self.dcfg.enable_v2_acid_jumps or is_s5:
                cs_base = self.csup_sched.step(ra)
                self._cur_csup = float(np.clip(cs_base + self.csup_ripple.step(ra), *self.dcfg.csup_bounds_gl))
            else:
                self._cur_csup = self.csup_ou.step(ra)

            if self.dcfg.enable_v2_calcine_batches or is_s5:
                beta_b = (0.83, 0.95) if is_s5 else self.dcfg.beta_sol_bounds
                b_base = self.beta_batch_sched.step(rg)
                self._cur_beta = float(np.clip(b_base + self.beta_ripple.step(rg), *beta_b))
                if self.dcfg.enable_v2_mineralogy_jumps or is_s5:
                    self._cur_theta_fast = self.theta_batch_sched.step(rm)
                    self._cur_mult_slow = self.mult_slow_sched.step(rm)
                    self._cur_mult_fast = self.mult_fast_sched.step(rm)
                else:
                    self._cur_theta_fast = self.pcfg.theta_fast_zno
                    self._cur_mult_slow = 1.0
                    self._cur_mult_fast = 1.0
            else:
                self._cur_beta = self.beta_ou.step(rg)
                self._cur_theta_fast = self.pcfg.theta_fast_zno
                self._cur_mult_slow = 1.0
                self._cur_mult_fast = 1.0
        else:
            self._cur_csup = self.pcfg.csup_nom_gl
            self._cur_beta = self.pcfg.beta_sol_nom
            self._cur_theta_fast = self.pcfg.theta_fast_zno
            self._cur_mult_slow = 1.0
            self._cur_mult_fast = 1.0

        # Physical actuator feasibility guard on S5: guarantee steady-state Fa*(3.25) <= 212 m3/h (< 230 max)
        if self.dcfg.enable_v2_fe_sup_coupling:
            if has_sec:
                fe_jit = self.fe3_sup_ou.step(self._r_fe)
                fe_b = (1.20, 3.85) if is_s5 else self.dcfg.fe3_sup_bounds_gl
                fe_raw = self.pcfg.fe3_sup_gl + self.dcfg.fe3_sup_csup_slope * (self._cur_csup - self.pcfg.csup_nom_gl) + fe_jit
                self._cur_fe3_sup = float(np.clip(fe_raw, *fe_b))
            else:
                self._cur_fe3_sup = self.pcfg.fe3_sup_gl
        else:
            self._cur_fe3_sup = self.pcfg.fe3_sup_gl

        if is_s5:
            fe_hyd_eq = max(0.0, (self._cur_fe3_sup - 1.0) * 2.63) if self.dcfg.enable_v2_fe_sup_coupling else 0.0
            req_acid_kg_h = 770.0 * m_tot * self._cur_beta - fsup * (self._cur_csup + fe_hyd_eq) - fmix * 2.0
            cf_floor = max(136.0, req_acid_kg_h / 210.0)
            if cf_val < cf_floor:
                cf_val = float(cf_floor)

        if self.dcfg.enable_v2_unmeasured_water or is_s5:
            unm_b = (6.0, 16.0) if is_s5 else self.dcfg.f_unmeas_bounds_m3h
            if scen == "S1_stationary_grade":
                self._cur_f_unmeas = 0.0
            elif scen == "S2_acid_tank_switch":
                raw_u = 0.45 * self.unmeas_sched.step(ru) + 0.5 * self.unmeas_ripple.step(ru)
                self._cur_f_unmeas = float(np.clip(raw_u, 0.0, 8.0))
            else:
                raw_u = self.unmeas_sched.step(ru) + self.unmeas_ripple.step(ru)
                self._cur_f_unmeas = float(np.clip(raw_u, unm_b[0], unm_b[1]))
        else:
            self._cur_f_unmeas = 0.0

        return self._current_sample(m_tot, fsup, fmix, cf_val)

    def _current_sample(self, m_base: float, fsup_base: float, fmix_base: float, cf_val: float) -> ExogenousSample:
        scen = self.dcfg.scenario
        a_acid = self.alpha_acid_ou.value
        a_calc = self.alpha_calc_ou.value
        f3 = self.pcfg.calcine_f3_frac
        a_calc_2 = max(0.0, 1.0 - a_calc - f3)

        stationary_secondary = scen in ("S1_stationary_grade", "S2_acid_tank_switch")
        csup_v = (
            self.pcfg.csup_nom_gl
            if stationary_secondary
            else (self._cur_csup if self._v2_active else self.csup_ou.value)
        )
        beta_v = (
            self.pcfg.beta_sol_nom
            if stationary_secondary
            else (self._cur_beta if self._v2_active else self.beta_ou.value)
        )
        return ExogenousSample(
            m_tot_th=m_base,
            m1_true_th=a_calc * m_base,
            m2_true_th=a_calc_2 * m_base,
            m3_true_th=f3 * m_base,
            fsup_true_m3h=fsup_base,
            fmix_true_m3h=fmix_base,
            alpha_acid_true=a_acid,
            alpha_calc_true=a_calc,
            cf_true_gl=cf_val,
            csup_true_gl=csup_v,
            cmix_true_gl=self.pcfg.cmix_nom_gl if stationary_secondary else self.cmix_ou.value,
            beta_sol_true=beta_v,
            temp_true_c=self.pcfg.temp_nom_c if stationary_secondary else self.temp_ou.value,
            enable_belt_drift=scen in ("S3_multi_ou_drift", "S4_compound_stress", "S5_ood_combined"),
            theta_fast_true=self._cur_theta_fast if self._v2_active else self.pcfg.theta_fast_zno,
            mult_fast_true=self._cur_mult_fast if self._v2_active else 1.0,
            mult_slow_true=self._cur_mult_slow if self._v2_active else 1.0,
            f_unmeas_true_m3h=self._cur_f_unmeas if self._v2_active else 0.0,
            fe3_sup_true_gl=self._cur_fe3_sup if self.dcfg.enable_v2_fe_sup_coupling else self.pcfg.fe3_sup_gl,
        )

    # ------------------------------------------------------------------
    # V2.1 Stage-A: Wide 3-tier macro regimes + Non-stationary drift + Discrete shocks
    # ------------------------------------------------------------------
    _V21_REGIME_SPECS: tuple[dict[str, tuple[float, float] | float | str], ...] = (
        # (tag, M_range, Fsup_range, Fmix_range, nominal_center=(M, Fsup, Fmix))
        {"tag": "LOW",  "m": (20.0, 30.0), "sup": (195.0, 255.0), "mix": (75.0, 125.0),  "center": (25.0, 225.0, 100.0)},
        {"tag": "MID",  "m": (38.0, 50.0), "sup": (260.0, 350.0), "mix": (110.0, 170.0), "center": (45.0, 305.0, 140.0)},
        {"tag": "HIGH", "m": (54.0, 65.0), "sup": (340.0, 430.0), "mix": (130.0, 200.0), "center": (60.0, 385.0, 165.0)},
    )

    def _estimate_fa_star(
        self,
        m_tot: float,
        fsup: float,
        fmix: float,
        cf_gl: float,
        csup_gl: float,
        cmix_gl: float,
        beta_sol: float,
        f_unmeas: float = 0.0,
    ) -> float:
        pc = self.pcfg
        c_res = 0.81
        nom_net = (
            pc.fa_nom_m3h * (pc.cf_nom_gl - c_res)
            + pc.fsup_nom_m3h * (pc.csup_nom_gl - c_res)
            + pc.fmix_nom_m3h * (pc.cmix_nom_gl - c_res)
        )
        k_zn = nom_net / (pc.m_tot_nom_th * pc.beta_sol_nom)
        req_net = (
            k_zn * m_tot * beta_sol
            - (csup_gl - c_res) * fsup
            - (cmix_gl - c_res) * fmix
            - (self.dcfg.cf_unmeas_gl - c_res) * f_unmeas
        )
        return float(req_net / max(50.0, cf_gl - c_res))

    def _sample_v21_regime_targets(self, reg_idx: int, rng: np.random.Generator) -> tuple[float, float, float]:
        spec = self._V21_REGIME_SPECS[reg_idx]
        m_lo, m_hi = spec["m"]  # type: ignore[misc]
        s_lo, s_hi = spec["sup"]  # type: ignore[misc]
        x_lo, x_hi = spec["mix"]  # type: ignore[misc]
        # Snap calcine target to realistic 2.5 t/h disc-feeder notches
        raw_m = float(rng.uniform(m_lo, m_hi))
        m_t = float(np.clip(round(raw_m / 2.5) * 2.5, m_lo, m_hi))
        s_t = float(rng.uniform(s_lo, s_hi))
        x_t = float(rng.uniform(x_lo, x_hi))
        return m_t, s_t, x_t

    def _reset_v21(self, rng: np.random.Generator) -> ExogenousSample:
        scen = self.dcfg.scenario
        is_s1 = scen == "S1_stationary_grade"
        is_s4 = scen == "S4_compound_stress"
        is_s5 = scen == "S5_ood_combined"
        has_hidden = not is_s1

        base_seed = int(rng.integers(0, 2**31 - 1))
        scen_salt = {
            "S1_stationary_grade": 101,
            "S2_acid_tank_switch": 202,
            "S3_multi_ou_drift": 303,
            "S4_compound_stress": 404,
            "S5_ood_combined": 505,
        }.get(scen, 606)
        s_load, s_acid, s_grade, s_min, s_unm, s_fe = np.random.SeedSequence([base_seed, scen_salt]).spawn(6)
        self._r_load = np.random.default_rng(s_load)
        self._r_acid = np.random.default_rng(s_acid)
        self._r_grade = np.random.default_rng(s_grade)
        self._r_mineral = np.random.default_rng(s_min)
        self._r_unmeas = np.random.default_rng(s_unm)
        self._r_fe = np.random.default_rng(s_fe)

        rl, ra, rg, rm, ru = self._r_load, self._r_acid, self._r_grade, self._r_mineral, self._r_unmeas

        # 1. Macro load regime initialization (LOW 25%, MID 45%, HIGH 30%)
        if self.dcfg.enable_v21_wide_regimes:
            reg_idx = int(rl.choice([0, 1, 2], p=[0.25, 0.45, 0.30]))
        else:
            reg_idx = 1
        self._v21_reg_idx = reg_idx
        spec = self._V21_REGIME_SPECS[reg_idx]
        m_c, sup_c, mix_c = spec["center"]  # type: ignore[misc]
        self.initial_regime_tag = str(spec["tag"])

        self._v21_m_prev = self._v21_m_tgt = float(m_c)
        self._v21_sup_prev = self._v21_sup_tgt = float(sup_c)
        self._v21_mix_prev = self._v21_mix_tgt = float(mix_c)
        self._v21_t_in_ramp = 999
        self._v21_ramp_len = float(self.dcfg.v21_regime_ramp_min)
        self._v21_reg_steps = 0
        h_lo, h_hi = self.dcfg.v21_regime_hold_min_range
        # First switch happens after warmup + 2.5..8 h so episodes visit multiple regimes cleanly
        self._v21_reg_hold = int(rl.integers(max(220, h_lo // 2), max(420, int(h_hi * 0.75))))

        self.m_ripple.reset(rl, start_at_mean=True)
        self.fsup_ripple.reset(rl, start_at_mean=True)
        self.fmix_ripple.reset(rl, start_at_mean=True)
        self.alpha_acid_ou.reset(rl)
        self.alpha_calc_ou.reset(rl)
        self.cmix_ou.reset(rl, start_at_mean=is_s1)
        self.temp_ou.reset(rl, start_at_mean=is_s1)

        # 2. Non-stationary dual-timescale hidden drift (NO 6h ping-pong force_alternate!)
        if has_hidden and self.dcfg.enable_v21_nonstationary_drift:
            if is_s5:
                # Unilateral extreme persistent ore/acid batch (50% high-acid-demand vs 50% low-acid-demand)
                if float(ra.random()) < 0.50:
                    cf_base = float(ra.uniform(142.0, 155.0))
                    beta_base = float(rg.uniform(0.922, 0.946))
                    csup_base = float(ra.uniform(18.5, 23.5))
                else:
                    cf_base = float(ra.uniform(182.0, 195.0))
                    beta_base = float(rg.uniform(0.855, 0.882))
                    csup_base = float(ra.uniform(27.5, 33.0))
            else:
                cf_base = float(ra.uniform(*self.dcfg.v21_episode_cf_base_bounds))
                beta_base = float(rg.uniform(*self.dcfg.v21_episode_beta_base_bounds))
                csup_base = float(ra.uniform(*self.dcfg.v21_episode_csup_base_bounds))

            self._v21_cf_ep_base = cf_base
            self._v21_beta_ep_base = beta_base
            self._v21_csup_ep_base = csup_base

            cf_lo, cf_hi = self.dcfg.cf_bounds_gl
            b_lo, b_hi = self.dcfg.beta_sol_bounds
            cs_lo, cs_hi = self.dcfg.csup_bounds_gl

            # Medium-timescale non-alternating Markov tank/batch switches around episode base (4-12h hold)
            self._v21_cf_sched = SmoothPlateauSchedule(
                cf_base, (max(cf_lo, cf_base - 17.0), min(cf_hi, cf_base + 17.0)),
                (300, 780), ramp_min=15.0, spread_frac=0.92, force_alternate=False,
            )
            self._v21_beta_sched = SmoothPlateauSchedule(
                beta_base, (max(b_lo, beta_base - 0.026), min(b_hi, beta_base + 0.026)),
                (360, 780), ramp_min=12.0, spread_frac=0.92, force_alternate=False,
            )
            self._v21_csup_sched = SmoothPlateauSchedule(
                csup_base, (max(cs_lo, csup_base - 4.5), min(cs_hi, csup_base + 4.5)),
                (240, 660), ramp_min=12.0, spread_frac=0.92, force_alternate=False,
            )
            self._v21_cf_ou = BoundedOUProcess(0.0, (-10.0, 10.0), tau_min=260.0, sigma=5.5)
            self._v21_beta_ou = BoundedOUProcess(0.0, (-0.015, 0.015), tau_min=260.0, sigma=0.007)
            self._v21_csup_ou = BoundedOUProcess(0.0, (-3.5, 3.5), tau_min=200.0, sigma=1.8)

            cf0 = float(np.clip(self._v21_cf_sched.reset(ra, start_nominal=False) + self._v21_cf_ou.reset(ra, start_at_mean=True), cf_lo, cf_hi))
            self._cur_beta = float(np.clip(self._v21_beta_sched.reset(rg, start_nominal=False) + self._v21_beta_ou.reset(rg, start_at_mean=True), b_lo, b_hi))
            self._cur_csup = float(np.clip(self._v21_csup_sched.reset(ra, start_nominal=False) + self._v21_csup_ou.reset(ra, start_at_mean=True), cs_lo, cs_hi))
            # Ensure first discrete tank/batch step occurs after 100-min warm-up
            self._v21_cf_sched._seg_len = max(150, self._v21_cf_sched._seg_len)
            self._v21_beta_sched._seg_len = max(160, self._v21_beta_sched._seg_len)
            self._v21_csup_sched._seg_len = max(150, self._v21_csup_sched._seg_len)
            self._cur_theta_fast = self.theta_batch_sched.reset(rm, start_nominal=False)
            self._cur_mult_slow = self.mult_slow_sched.reset(rm, start_nominal=False)
            self._cur_mult_fast = self.mult_fast_sched.reset(rm, start_nominal=False)
            self._cur_f_unmeas = self.unmeas_sched.reset(ru, start_nominal=False)
            self.unmeas_ripple.reset(ru, start_at_mean=True)
        else:
            cf0 = self.pcfg.cf_nom_gl
            self._cur_beta = self.pcfg.beta_sol_nom
            self._cur_csup = self.pcfg.csup_nom_gl
            self._cur_theta_fast = self.pcfg.theta_fast_zno
            self._cur_mult_slow = 1.0
            self._cur_mult_fast = 1.0
            self._cur_f_unmeas = 0.0

        self._cur_fe3_sup = self.pcfg.fe3_sup_gl

        # 3. Discrete shock state machines (delayed until after 100-min warmup!)
        freq_mult = 0.72 if (is_s4 or is_s5) else 1.0
        self._v21_mix_off_rem = 0
        self._v21_mix_gate = 1.0
        mi_lo, mi_hi = self.dcfg.v21_fmix_off_interval_range_min
        self._v21_mix_next_off = int(rl.integers(140, max(240, int(mi_hi * 0.65 * freq_mult))))

        self._v21_sup_shock_rem = 0
        self._v21_sup_shock_tgt = 0.0
        self._v21_sup_shock_cur = 0.0
        si_lo, si_hi = self.dcfg.v21_fsup_surge_interval_range_min
        self._v21_sup_next_shock = int(rl.integers(150, max(260, int(si_hi * 0.65 * freq_mult))))

        self._v21_m_drop_rem = 0
        self._v21_m_drop_frac = 0.0
        self._v21_m_drop_cur = 0.0
        ci_lo, ci_hi = self.dcfg.v21_calc_drop_interval_range_min
        self._v21_m_next_drop = int(rl.integers(240, max(420, int(ci_hi * 0.75 * freq_mult))))

        # Guard initial balance inside feasible actuator window
        fa_lo_g, fa_hi_g = self.dcfg.v21_fa_feasible_bounds_m3h
        fa0_est = self._estimate_fa_star(
            m_c, sup_c, mix_c, cf0, self._cur_csup, self.pcfg.cmix_nom_gl, self._cur_beta, self._cur_f_unmeas
        )
        if fa0_est > fa_hi_g:
            cf0 = float(np.clip(cf0 * (fa0_est / fa_hi_g), *self.dcfg.cf_bounds_gl))
            fa0_est = self._estimate_fa_star(
                m_c, sup_c, mix_c, cf0, self._cur_csup, self.pcfg.cmix_nom_gl, self._cur_beta, self._cur_f_unmeas
            )
        elif fa0_est < fa_lo_g:
            cf0 = float(np.clip(cf0 * (fa0_est / fa_lo_g), *self.dcfg.cf_bounds_gl))
            fa0_est = self._estimate_fa_star(
                m_c, sup_c, mix_c, cf0, self._cur_csup, self.pcfg.cmix_nom_gl, self._cur_beta, self._cur_f_unmeas
            )

        # Cache nominal-composition center Fa* for plant steady-state cold start
        fa_center_nom = float(
            np.clip(
                self._estimate_fa_star(
                    m_c, sup_c, mix_c, self.pcfg.cf_nom_gl, self.pcfg.csup_nom_gl, self.pcfg.cmix_nom_gl, self.pcfg.beta_sol_nom
                ),
                fa_lo_g,
                fa_hi_g,
            )
        )
        self.initial_regime_center = (float(m_c), float(sup_c), float(mix_c), fa_center_nom)
        self.initial_fa_est_m3h = float(np.clip(fa0_est, self.pcfg.fa_min_m3h, self.pcfg.fa_max_m3h))

        return self._current_sample_v21(float(m_c), float(sup_c), float(mix_c), cf0)

    def _step_v21(self, rng: np.random.Generator) -> ExogenousSample:
        del rng
        scen = self.dcfg.scenario
        is_s1 = scen == "S1_stationary_grade"
        is_s4 = scen == "S4_compound_stress"
        is_s5 = scen == "S5_ood_combined"
        has_hidden = not is_s1
        freq_mult = 0.72 if (is_s4 or is_s5) else 1.0

        rl, ra, rg, rm, ru = self._r_load, self._r_acid, self._r_grade, self._r_mineral, self._r_unmeas

        # 1. Advance 3-tier macro load regime state machine
        if self.dcfg.enable_v21_wide_regimes:
            self._v21_reg_steps += 1
            if self._v21_reg_steps >= self._v21_reg_hold:
                # Transition to another macro regime (favors realistic multi-regime coverage)
                if self._v21_reg_idx == 0:
                    next_reg = int(rl.choice([1, 2], p=[0.75, 0.25]))
                elif self._v21_reg_idx == 1:
                    next_reg = int(rl.choice([0, 2], p=[0.45, 0.55]))
                else:
                    next_reg = int(rl.choice([1, 0], p=[0.75, 0.25]))
                self._v21_reg_idx = next_reg
                self._v21_m_prev = self._v21_m_tgt
                self._v21_sup_prev = self._v21_sup_tgt
                self._v21_mix_prev = self._v21_mix_tgt
                self._v21_m_tgt, self._v21_sup_tgt, self._v21_mix_tgt = self._sample_v21_regime_targets(next_reg, rl)
                self._v21_t_in_ramp = 0
                self._v21_reg_steps = 0
                h_lo, h_hi = self.dcfg.v21_regime_hold_min_range
                self._v21_reg_hold = int(rl.integers(int(h_lo * freq_mult), int(h_hi * freq_mult) + 1))

            if self._v21_t_in_ramp < self._v21_ramp_len:
                self._v21_t_in_ramp += 1
                w = 0.5 * (1.0 - math.cos(math.pi * min(1.0, self._v21_t_in_ramp / max(1.0, self._v21_ramp_len))))
                m_base = self._v21_m_prev + w * (self._v21_m_tgt - self._v21_m_prev)
                sup_base = self._v21_sup_prev + w * (self._v21_sup_tgt - self._v21_sup_prev)
                mix_base = self._v21_mix_prev + w * (self._v21_mix_tgt - self._v21_mix_prev)
            else:
                m_base = self._v21_m_tgt
                sup_base = self._v21_sup_tgt
                mix_base = self._v21_mix_tgt
        else:
            m_base, sup_base, mix_base = self.pcfg.m_tot_nom_th, self.pcfg.fsup_nom_m3h, self.pcfg.fmix_nom_m3h

        # 2. Discrete switch shock overlays (Fmix ON/OFF, Fsup surge, controllable calcine cutback)
        if self.dcfg.enable_v21_discrete_shocks:
            # 2a. Fmix ON/OFF pump gate (2-min fast ramp)
            if self._v21_mix_off_rem > 0:
                self._v21_mix_off_rem -= 1
                self._v21_mix_gate = max(0.0, self._v21_mix_gate - 0.5)
            else:
                self._v21_mix_gate = min(1.0, self._v21_mix_gate + 0.5)
                self._v21_mix_next_off -= 1
                if self._v21_mix_next_off <= 0:
                    d_lo, d_hi = self.dcfg.v21_fmix_off_dur_range_min
                    i_lo, i_hi = self.dcfg.v21_fmix_off_interval_range_min
                    self._v21_mix_off_rem = int(rl.integers(d_lo, d_hi + 1))
                    self._v21_mix_next_off = int(rl.integers(int(i_lo * freq_mult), int(i_hi * freq_mult) + 1))

            # 2b. Fsup fast-front surge/drop pulse (3-min ramp, 65% upward surge bias like real workshop)
            if self._v21_sup_shock_rem > 0:
                self._v21_sup_shock_rem -= 1
                tgt = self._v21_sup_shock_tgt
                step_r = abs(tgt) / 3.0
                if self._v21_sup_shock_cur < tgt:
                    self._v21_sup_shock_cur = min(tgt, self._v21_sup_shock_cur + step_r)
                else:
                    self._v21_sup_shock_cur = max(tgt, self._v21_sup_shock_cur - step_r)
            else:
                if abs(self._v21_sup_shock_cur) > 1e-6:
                    step_r = max(25.0, abs(self._v21_sup_shock_tgt) / 4.0)
                    if self._v21_sup_shock_cur > 0:
                        self._v21_sup_shock_cur = max(0.0, self._v21_sup_shock_cur - step_r)
                    else:
                        self._v21_sup_shock_cur = min(0.0, self._v21_sup_shock_cur + step_r)
                self._v21_sup_next_shock -= 1
                if self._v21_sup_next_shock <= 0:
                    m_lo, m_hi = self.dcfg.v21_fsup_surge_mag_range_m3h
                    d_lo, d_hi = self.dcfg.v21_fsup_surge_dur_range_min
                    i_lo, i_hi = self.dcfg.v21_fsup_surge_interval_range_min
                    sign = 1.0 if float(rl.random()) < 0.78 else -1.0
                    self._v21_sup_shock_tgt = sign * float(rl.uniform(m_lo, m_hi))
                    self._v21_sup_shock_rem = int(rl.integers(d_lo, d_hi + 1))
                    self._v21_sup_next_shock = int(rl.integers(int(i_lo * freq_mult), int(i_hi * freq_mult) + 1))

            # 2c. Controllable abrupt calcine cutback (3-min ramp down, only when not already in LOW)
            if self._v21_m_drop_rem > 0:
                self._v21_m_drop_rem -= 1
                self._v21_m_drop_cur = min(self._v21_m_drop_frac, self._v21_m_drop_cur + self._v21_m_drop_frac / 3.0)
            else:
                if self._v21_m_drop_cur > 1e-6:
                    self._v21_m_drop_cur = max(0.0, self._v21_m_drop_cur - max(0.10, self._v21_m_drop_frac / 4.0))
                self._v21_m_next_drop -= 1
                if self._v21_m_next_drop <= 0:
                    f_lo, f_hi = self.dcfg.v21_calc_drop_frac_range
                    d_lo, d_hi = self.dcfg.v21_calc_drop_dur_range_min
                    i_lo, i_hi = self.dcfg.v21_calc_drop_interval_range_min
                    if m_base >= 32.0:
                        self._v21_m_drop_frac = float(rl.uniform(f_lo, f_hi))
                        self._v21_m_drop_rem = int(rl.integers(d_lo, d_hi + 1))
                    self._v21_m_next_drop = int(rl.integers(int(i_lo * freq_mult), int(i_hi * freq_mult) + 1))

        m_tot = float(np.clip(m_base * (1.0 - self._v21_m_drop_cur) + 0.55 * self.m_ripple.step(rl), *self.dcfg.m_tot_bounds_th))
        fsup = float(np.clip(sup_base + self._v21_sup_shock_cur + self.fsup_ripple.step(rl), *self.dcfg.fsup_bounds_m3h))
        fmix_on = float(np.clip(mix_base + self.fmix_ripple.step(rl), 0.0, self.dcfg.fmix_bounds_m3h[1]))
        fmix = float(np.clip(self._v21_mix_gate * fmix_on, *self.dcfg.fmix_bounds_m3h))

        self.alpha_acid_ou.step(rl)
        self.alpha_calc_ou.step(rl)

        # 3. Advance non-stationary dual-timescale hidden drifts
        if has_hidden and self.dcfg.enable_v21_nonstationary_drift:
            assert self._v21_cf_sched is not None and self._v21_cf_ou is not None
            assert self._v21_beta_sched is not None and self._v21_beta_ou is not None
            assert self._v21_csup_sched is not None and self._v21_csup_ou is not None
            cf_val = float(np.clip(self._v21_cf_sched.step(ra) + self._v21_cf_ou.step(ra), *self.dcfg.cf_bounds_gl))
            self._cur_beta = float(np.clip(self._v21_beta_sched.step(rg) + self._v21_beta_ou.step(rg), *self.dcfg.beta_sol_bounds))
            self._cur_csup = float(np.clip(self._v21_csup_sched.step(ra) + self._v21_csup_ou.step(ra), *self.dcfg.csup_bounds_gl))
            self.cmix_ou.step(rl)
            self.temp_ou.step(rl)
            self._cur_theta_fast = self.theta_batch_sched.step(rm)
            self._cur_mult_slow = self.mult_slow_sched.step(rm)
            self._cur_mult_fast = self.mult_fast_sched.step(rm)
            raw_u = self.unmeas_sched.step(ru) + self.unmeas_ripple.step(ru)
            self._cur_f_unmeas = float(np.clip(raw_u, *self.dcfg.f_unmeas_bounds_m3h))
        else:
            cf_val = self.pcfg.cf_nom_gl
            self._cur_beta = self.pcfg.beta_sol_nom
            self._cur_csup = self.pcfg.csup_nom_gl
            self._cur_theta_fast = self.pcfg.theta_fast_zno
            self._cur_mult_slow = 1.0
            self._cur_mult_fast = 1.0
            self._cur_f_unmeas = 0.0

        # 4. Physical controllability guard: keep equilibrium Fa* inside [26, 242] m3/h (< [15, 260] actuator bounds)
        fa_lo_g, fa_hi_g = self.dcfg.v21_fa_feasible_bounds_m3h
        cmix_v = self.pcfg.cmix_nom_gl if is_s1 else self.cmix_ou.value
        fa_est = self._estimate_fa_star(m_tot, fsup, fmix, cf_val, self._cur_csup, cmix_v, self._cur_beta, self._cur_f_unmeas)
        if fa_est < fa_lo_g:
            # First relieve excessive Fsup surge, then gently lift M_tot if still below controllable floor
            if fsup > sup_base + 5.0:
                c_res = 0.81
                excess_acid = (fa_lo_g - fa_est) * max(50.0, cf_val - c_res)
                dfsup = excess_acid / max(5.0, self._cur_csup - c_res)
                fsup = float(max(sup_base, fsup - dfsup))
                fa_est = self._estimate_fa_star(m_tot, fsup, fmix, cf_val, self._cur_csup, cmix_v, self._cur_beta, self._cur_f_unmeas)
            if fa_est < fa_lo_g:
                c_res = 0.81
                pc = self.pcfg
                nom_net = pc.fa_nom_m3h * (pc.cf_nom_gl - c_res) + pc.fsup_nom_m3h * (pc.csup_nom_gl - c_res) + pc.fmix_nom_m3h * (pc.cmix_nom_gl - c_res)
                k_zn = nom_net / (pc.m_tot_nom_th * pc.beta_sol_nom)
                dm = (fa_lo_g - fa_est) * max(50.0, cf_val - c_res) / max(100.0, k_zn * self._cur_beta)
                m_tot = float(np.clip(m_tot + dm, *self.dcfg.m_tot_bounds_th))
        elif fa_est > fa_hi_g:
            # Gently relieve extreme high-end combinations so actuator ceiling [260] remains controllable
            if has_hidden and cf_val < self.dcfg.cf_bounds_gl[1]:
                cf_val = float(min(self.dcfg.cf_bounds_gl[1], cf_val * (fa_est / fa_hi_g)))
                fa_est = self._estimate_fa_star(m_tot, fsup, fmix, cf_val, self._cur_csup, cmix_v, self._cur_beta, self._cur_f_unmeas)
            if fa_est > fa_hi_g:
                c_res = 0.81
                pc = self.pcfg
                nom_net = pc.fa_nom_m3h * (pc.cf_nom_gl - c_res) + pc.fsup_nom_m3h * (pc.csup_nom_gl - c_res) + pc.fmix_nom_m3h * (pc.cmix_nom_gl - c_res)
                k_zn = nom_net / (pc.m_tot_nom_th * pc.beta_sol_nom)
                dm = (fa_est - fa_hi_g) * max(50.0, cf_val - c_res) / max(100.0, k_zn * self._cur_beta)
                m_tot = float(np.clip(m_tot - dm, *self.dcfg.m_tot_bounds_th))

        return self._current_sample_v21(m_tot, fsup, fmix, cf_val)

    def _current_sample_v21(self, m_base: float, fsup_base: float, fmix_base: float, cf_val: float) -> ExogenousSample:
        is_s1 = self.dcfg.scenario == "S1_stationary_grade"
        a_acid = self.alpha_acid_ou.value
        a_calc = self.alpha_calc_ou.value
        f3 = self.pcfg.calcine_f3_frac
        a_calc_2 = max(0.0, 1.0 - a_calc - f3)
        return ExogenousSample(
            m_tot_th=m_base,
            m1_true_th=a_calc * m_base,
            m2_true_th=a_calc_2 * m_base,
            m3_true_th=f3 * m_base,
            fsup_true_m3h=fsup_base,
            fmix_true_m3h=fmix_base,
            alpha_acid_true=a_acid,
            alpha_calc_true=a_calc,
            cf_true_gl=cf_val,
            csup_true_gl=self._cur_csup,
            cmix_true_gl=self.pcfg.cmix_nom_gl if is_s1 else self.cmix_ou.value,
            beta_sol_true=self._cur_beta,
            temp_true_c=self.pcfg.temp_nom_c if is_s1 else self.temp_ou.value,
            enable_belt_drift=not is_s1,
            theta_fast_true=self._cur_theta_fast,
            mult_fast_true=self._cur_mult_fast,
            mult_slow_true=self._cur_mult_slow,
            f_unmeas_true_m3h=self._cur_f_unmeas,
            fe3_sup_true_gl=self._cur_fe3_sup,
        )


def smooth_second_order_drift(
    rng: np.random.Generator,
    total_min: int,
    *,
    tau_ou_min: float,
    tau_smooth_min: float,
    sigma: float,
    bounds: tuple[float, float],
) -> np.ndarray:
    """Generate C^1-smooth (burr-free) physical tank/pump drift via 2nd-order low-pass filtered OU."""
    ou = BoundedOUProcess(mean=0.0, bounds=bounds, tau_min=tau_ou_min, sigma=sigma)
    ou.reset(rng, start_at_mean=True)
    out = np.zeros(total_min, dtype=np.float64)
    alpha = 1.0 - math.exp(-1.0 / max(1.0, float(tau_smooth_min)))
    y = 0.0
    lo, hi = float(bounds[0]), float(bounds[1])
    for t in range(total_min):
        raw = ou.step(rng)
        y += alpha * (raw - y)
        out[t] = float(np.clip(y, lo, hi))
    return out


def _piecewise_async_channel(
    rng: np.random.Generator,
    total_min: int,
    *,
    v0: float,
    bounds: tuple[float, float],
    hold_range: tuple[int, int],
    ramp_range: tuple[int, int],
    sampler_fn,
) -> np.ndarray:
    """Generate a continuous 1-min trajectory starting in stationary random excess-life phase from t=0."""
    arr = np.empty(total_min, dtype=np.float64)
    lo, hi = float(bounds[0]), float(bounds[1])
    cur = float(np.clip(v0, lo, hi))
    t = min(total_min, int(rng.integers(15, max(50, int(hold_range[1] * 0.50)))))
    arr[:t] = cur

    while t < total_min:
        nxt = float(np.clip(sampler_fn(t, cur, rng), lo, hi))
        ramp = int(rng.integers(ramp_range[0], ramp_range[1] + 1))
        end_r = min(total_min, t + ramp)
        if end_r > t:
            idx = np.arange(1, end_r - t + 1, dtype=np.float64)
            w = 0.5 * (1.0 - np.cos(math.pi * np.minimum(1.0, idx / max(1.0, float(ramp)))))
            arr[t:end_r] = cur + w * (nxt - cur)
            cur = float(arr[end_r - 1])
        else:
            cur = nxt
        t = end_r
        if t >= total_min:
            break
        hold = int(rng.integers(hold_range[0], hold_range[1] + 1))
        end_h = min(total_min, t + hold)
        arr[t:end_h] = cur
        t = end_h
    return arr


def _std_norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0)))


class Async120hDualValveGenerator(ExogenousRegimeGenerator):
    """Asynchronous 124h->120h 3-tank calcine (M1, M2, M3) & C^1-smooth multi-channel generator.

    Key mechanisms:
      1. Gaussian Copula (rho=0.68) continuous feeders M1 in [13, 32.5] & M2 in [9, 27] t/h with
         2.5-8.5h active holds (75% joint shifts, 25% single-tank ratio shifts) and 3 transition morphologies.
      2. Tank 3# calcine M3 (~30%-36% ON in [4.5, 12] t/h):
         - Mode A (High-load overflow): turns ON (~74% prob) when M1 + M2 >= 45 t/h (and ~18% at 39-45 t/h).
         - Mode B (Iso-Total Cross-Tank Shift): 2-4 clean windows per 120h transferring 5-8 t/h from M1/M2
           directly into M3 while keeping M1 + M2 + M3 strictly invariant!
      3. C^1-smooth 2nd-order tank/pump fluctuations (zero 1-min Brownian burrs) + <10% Poisson shocks.
    """

    def __init__(self, plant_cfg: PlantConfig, dist_cfg: DisturbanceConfig, *, total_minutes: int = 7465):
        super().__init__(plant_cfg, dist_cfg)
        self.total_min = max(400, int(total_minutes))
        self._t_min = 0

        self.week_profile_desc: str = ""
        self.mode_timeline: list[str] = ["W1_calm"] * self.total_min
        self.shock_active_mask = np.zeros(self.total_min, dtype=np.bool_)
        self.fmix_off_mask = np.zeros(self.total_min, dtype=np.bool_)
        self.iso_shift_mask = np.zeros(self.total_min, dtype=np.bool_)
        self.iso_shift_windows: list[tuple[int, int, float, str]] = []

        self._m1_traj = np.zeros(self.total_min, dtype=np.float64)
        self._m2_traj = np.zeros(self.total_min, dtype=np.float64)
        self._m3_traj = np.zeros(self.total_min, dtype=np.float64)
        self._m_tot_traj = np.zeros(self.total_min, dtype=np.float64)
        self._fsup_traj = np.zeros(self.total_min, dtype=np.float64)
        self._fmix_traj = np.zeros(self.total_min, dtype=np.float64)
        self._cf_traj = np.zeros(self.total_min, dtype=np.float64)
        self._csup_traj = np.zeros(self.total_min, dtype=np.float64)
        self._cmix_traj = np.zeros(self.total_min, dtype=np.float64)
        self._beta_traj = np.zeros(self.total_min, dtype=np.float64)
        self._theta_traj = np.zeros(self.total_min, dtype=np.float64)
        self._mslow_traj = np.zeros(self.total_min, dtype=np.float64)
        self._mfast_traj = np.zeros(self.total_min, dtype=np.float64)
        self._unmeas_traj = np.zeros(self.total_min, dtype=np.float64)
        self._fe3_traj = np.zeros(self.total_min, dtype=np.float64)
        self._temp_traj = np.zeros(self.total_min, dtype=np.float64)
        self._aacid_traj = np.zeros(self.total_min, dtype=np.float64)

    def _draw_copula_m12(
        self,
        rng: np.random.Generator,
        z_center: float,
        z_std: float,
    ) -> tuple[float, float]:
        dc = self.dcfg
        rho = float(np.clip(dc.m12_copula_rho, 0.0, 0.95))
        e1 = float(rng.normal(0.0, 1.0))
        e2 = float(rng.normal(0.0, 1.0))
        z1 = z_center + z_std * e1
        z2 = z_center + z_std * (rho * e1 + math.sqrt(max(0.0, 1.0 - rho * rho)) * e2)
        u1 = _std_norm_cdf(z1)
        u2 = _std_norm_cdf(z2)
        lo1, hi1 = dc.m1_bounds_th
        lo2, hi2 = dc.m2_bounds_th
        m1 = float(np.clip(lo1 + (hi1 - lo1) * (0.04 + 0.92 * u1), lo1, hi1))
        m2 = float(np.clip(lo2 + (hi2 - lo2) * (0.04 + 0.92 * u2), lo2, hi2))
        return m1, m2

    def _apply_single_feeder_transition(
        self,
        rng: np.random.Generator,
        arr: np.ndarray,
        t_start: int,
        cur: float,
        nxt: float,
        bounds: tuple[float, float],
    ) -> tuple[int, float]:
        """Apply realistic single-feeder transition morphology (smooth ramp / multi-step dial / medium ramp)."""
        T = len(arr)
        lo, hi = float(bounds[0]), float(bounds[1])
        dm = abs(nxt - cur)
        u_morph = float(rng.random())
        t = t_start

        if u_morph < 0.44:
            ramp = max(int(dm * 3.5), int(rng.integers(24, 92)))
            end_r = min(T, t + ramp)
            if end_r > t:
                idx = np.arange(1, end_r - t + 1, dtype=np.float64)
                w = 0.5 * (1.0 - np.cos(math.pi * np.minimum(1.0, idx / float(ramp))))
                arr[t:end_r] = cur + w * (nxt - cur)
                cur = float(arr[end_r - 1])
            t = end_r
        elif u_morph < 0.80 and dm >= 3.2:
            n_sub = max(2, min(4, int(round(dm / float(rng.uniform(2.4, 4.2))))))
            for s_i in range(1, n_sub + 1):
                if t >= T:
                    break
                frac = 1.0 / max(1, n_sub - s_i + 1)
                s_val = cur + (nxt - cur) * frac + (float(rng.normal(0.0, 0.32)) if s_i < n_sub else 0.0)
                s_val = float(np.clip(s_val, lo, hi))
                settle = min(T - t, int(rng.integers(3, 7)))
                if settle > 0:
                    arr[t : t + settle] = np.linspace(cur, s_val, settle)
                    t += settle
                cur = s_val
                if s_i < n_sub and t < T:
                    dwell = min(T - t, int(rng.integers(15, 34)))
                    arr[t : t + dwell] = cur
                    t += dwell
        else:
            ramp = max(int(dm * 2.6), int(rng.integers(10, 32)))
            end_r = min(T, t + ramp)
            if end_r > t:
                idx = np.arange(1, end_r - t + 1, dtype=np.float64)
                w = 0.5 * (1.0 - np.cos(math.pi * np.minimum(1.0, idx / float(ramp))))
                arr[t:end_r] = cur + w * (nxt - cur)
                cur = float(arr[end_r - 1])
            t = end_r
        return t, cur

    def reset(self, rng: np.random.Generator) -> ExogenousSample:
        scen = self.dcfg.scenario
        is_s1 = scen == "S1_stationary_grade"
        is_s2 = scen == "S2_acid_tank_switch"
        is_s4 = scen == "S4_compound_stress"
        is_s5 = scen == "S5_ood_combined"

        base_seed = int(rng.integers(0, 2**31 - 1))
        scen_salt = {
            "S1_stationary_grade": 11,
            "S2_acid_tank_switch": 22,
            "S3_multi_ou_drift": 33,
            "S4_compound_stress": 44,
            "S5_ood_combined": 55,
        }.get(scen, 66)
        ss = np.random.SeedSequence([base_seed, 20261205, scen_salt])
        r_macro, r_m12, r_m3, r_liq, r_chem, r_shock, r_rip = [np.random.default_rng(s) for s in ss.spawn(7)]

        T = self.total_min
        cut_min = min(max(0, T - 140), int(self.dcfg.v21_cut_head_minutes))
        horizon_min = max(120, T - cut_min - 25)
        pc = self.pcfg
        dc = self.dcfg

        # 1. Campaign macro archetype with explicit S1 / S2 / S3 / S4 / S5 physical differentiation
        z_week_center = float(r_macro.uniform(-0.55, 0.65))
        z_week_std = float(r_macro.uniform(0.58, 0.96))
        z_week_trend = float(r_macro.uniform(-0.75, 0.75))
        shock_rate_mult = float(np.clip(r_macro.gamma(shape=2.6, scale=1.0 / 2.6), 0.40, 1.55))
        if is_s1:
            shock_rate_mult *= 0.55
        elif is_s2:
            shock_rate_mult *= 0.80
        elif is_s4:
            shock_rate_mult = min(1.85, shock_rate_mult * 1.40)
            z_week_std = min(1.12, z_week_std * 1.15)
        elif is_s5:
            shock_rate_mult = min(1.75, shock_rate_mult * 1.25)

        if is_s5:
            if float(r_macro.random()) < 0.50:
                cf_week_center = float(r_macro.uniform(143.0, 154.0))
                beta_week_center = float(r_macro.uniform(0.918, 0.944))
                csup_week_center = float(r_macro.uniform(19.5, 23.5))
            else:
                cf_week_center = float(r_macro.uniform(182.0, 194.0))
                beta_week_center = float(r_macro.uniform(0.856, 0.882))
                csup_week_center = float(r_macro.uniform(27.5, 32.5))
        elif is_s4:
            if float(r_macro.random()) < 0.52:
                cf_week_center = float(r_macro.uniform(148.5, 161.5))
                beta_week_center = float(r_macro.uniform(0.902, 0.938))
            else:
                cf_week_center = float(r_macro.uniform(176.5, 189.5))
                beta_week_center = float(r_macro.uniform(0.868, 0.902))
            csup_week_center = float(r_macro.uniform(21.0, 29.5))
        else:
            cf_week_center = float(r_macro.uniform(155.0, 184.0))
            beta_week_center = float(r_macro.uniform(0.878, 0.932))
            csup_week_center = float(r_macro.uniform(22.5, 28.0))

        # Prior macro feasibility alignment (avoids warping Cf(t) against M(t) minute-by-minute!)
        if cf_week_center < 153.5 and beta_week_center > 0.915:
            z_week_center = min(z_week_center, 0.35)

        # 2. Exogenous Chemistry & Mineralogy Channels FIRST (100% independent of calcine feeders!)
        if is_s1:
            cf_sched = np.full(T, pc.cf_nom_gl, dtype=np.float64)
            beta_sched = np.full(T, pc.beta_sol_nom, dtype=np.float64)
            csup_sched = np.full(T, pc.csup_nom_gl, dtype=np.float64)
            theta_sched = np.full(T, pc.theta_fast_zno, dtype=np.float64)
            mslow_sched = np.ones(T, dtype=np.float64)
            mfast_sched = np.ones(T, dtype=np.float64)
            unmeas_sched = np.zeros(T, dtype=np.float64)
        elif is_s2:
            cf0 = float(np.clip(cf_week_center + r_chem.normal(0.0, 11.0), 144.0, 195.0))
            cf_sched = _piecewise_async_channel(
                r_chem, T, v0=cf0, bounds=(142.0, 196.0), hold_range=(320, 660), ramp_range=(8, 18),
                sampler_fn=lambda _t, _c, rg: cf_week_center + float(rg.normal(0.0, 14.5)),
            )
            beta_sched = _piecewise_async_channel(
                r_chem, T, v0=pc.beta_sol_nom, bounds=(0.885, 0.935), hold_range=(560, 1600), ramp_range=(35, 95),
                sampler_fn=lambda _t, _c, rg: pc.beta_sol_nom + float(rg.normal(0.0, 0.008)),
            )
            csup0 = float(np.clip(csup_week_center + r_chem.normal(0.0, 3.8), 17.5, 33.5))
            csup_sched = _piecewise_async_channel(
                r_chem, T, v0=csup0, bounds=(16.5, 34.5), hold_range=(280, 580), ramp_range=(8, 18),
                sampler_fn=lambda _t, _c, rg: csup_week_center + float(rg.normal(0.0, 4.8)),
            )
            theta_sched = np.full(T, pc.theta_fast_zno, dtype=np.float64)
            mslow_sched = np.ones(T, dtype=np.float64)
            mfast_sched = np.ones(T, dtype=np.float64)
            unmeas_sched = _piecewise_async_channel(
                r_chem, T, v0=float(r_chem.uniform(1.0, 5.0)), bounds=(0.0, 8.0), hold_range=(450, 1300), ramp_range=(20, 65),
                sampler_fn=lambda _t, _c, rg: float(rg.uniform(0.5, 6.5)),
            )
        else:
            cf_sig = 15.2 if is_s4 else 12.2
            beta_sig = 0.025 if is_s4 else 0.021
            csup_sig = 4.9 if is_s4 else 4.2
            cf_hold = (360, 1180) if is_s4 else (540, 1680)
            cf0 = float(np.clip(cf_week_center + r_chem.normal(0.0, 9.5), 144.0, 195.0))
            cf_sched = _piecewise_async_channel(
                r_chem, T, v0=cf0, bounds=(142.0, 196.0), hold_range=cf_hold, ramp_range=(22, 80),
                sampler_fn=lambda _t, _c, rg: cf_week_center + float(rg.normal(0.0, cf_sig)),
            )
            beta0 = float(np.clip(beta_week_center + r_chem.normal(0.0, 0.016), 0.850, 0.950))
            beta_sched = _piecewise_async_channel(
                r_chem, T, v0=beta0, bounds=(0.845, 0.954), hold_range=(460, 1520), ramp_range=(30, 100),
                sampler_fn=lambda _t, _c, rg: beta_week_center + float(rg.normal(0.0, beta_sig)),
            )
            csup0 = float(np.clip(csup_week_center + r_chem.normal(0.0, 3.4), 17.5, 33.5))
            csup_sched = _piecewise_async_channel(
                r_chem, T, v0=csup0, bounds=(16.5, 34.5), hold_range=(400, 1320), ramp_range=(28, 100),
                sampler_fn=lambda _t, _c, rg: csup_week_center + float(rg.normal(0.0, csup_sig)),
            )
            theta_sched = _piecewise_async_channel(
                r_chem, T, v0=float(r_chem.uniform(0.57, 0.77)), bounds=(0.52, 0.81), hold_range=(480, 1560), ramp_range=(30, 95),
                sampler_fn=lambda _t, _c, rg: float(rg.uniform(0.53, 0.80)),
            )
            mslow_sched = _piecewise_async_channel(
                r_chem, T, v0=float(r_chem.uniform(0.75, 1.22)), bounds=(0.65, 1.32), hold_range=(480, 1560), ramp_range=(30, 95),
                sampler_fn=lambda _t, _c, rg: float(rg.uniform(0.68, 1.28)),
            )
            mfast_sched = _piecewise_async_channel(
                r_chem, T, v0=float(r_chem.uniform(0.88, 1.14)), bounds=(0.82, 1.18), hold_range=(540, 1680), ramp_range=(30, 95),
                sampler_fn=lambda _t, _c, rg: float(rg.uniform(0.84, 1.16)),
            )
            unmeas_sched = _piecewise_async_channel(
                r_chem, T, v0=float(r_chem.uniform(1.5, 7.5)), bounds=(0.0, 10.5), hold_range=(400, 1240), ramp_range=(20, 70),
                sampler_fn=lambda _t, _c, rg: float(rg.uniform(0.5, 9.5)),
            )

        if is_s1:
            cf_wave = np.zeros(T, dtype=np.float64)
            beta_wave = np.zeros(T, dtype=np.float64)
            csup_wave = np.zeros(T, dtype=np.float64)
            cmix_wave = np.zeros(T, dtype=np.float64)
            temp_wave = np.zeros(T, dtype=np.float64)
            fe_wave = np.zeros(T, dtype=np.float64)
        else:
            cf_wave = smooth_second_order_drift(r_rip, T, tau_ou_min=420.0, tau_smooth_min=55.0, sigma=4.8, bounds=(-12.5, 12.5))
            beta_wave = smooth_second_order_drift(
                r_rip, T, tau_ou_min=360.0, tau_smooth_min=50.0, sigma=(0.003 if is_s2 else 0.009), bounds=(-0.022, 0.022)
            )
            csup_wave = smooth_second_order_drift(r_rip, T, tau_ou_min=260.0, tau_smooth_min=45.0, sigma=1.6, bounds=(-4.4, 4.4))
            cmix_wave = smooth_second_order_drift(r_rip, T, tau_ou_min=240.0, tau_smooth_min=45.0, sigma=0.52, bounds=(-1.3, 1.3))
            temp_wave = smooth_second_order_drift(r_rip, T, tau_ou_min=300.0, tau_smooth_min=50.0, sigma=1.4, bounds=(-3.8, 3.8))
            fe_wave = smooth_second_order_drift(r_rip, T, tau_ou_min=180.0, tau_smooth_min=40.0, sigma=0.35, bounds=(-0.90, 0.90))

        cf_true_arr = np.clip(cf_sched + cf_wave, *dc.cf_bounds_gl)
        beta_true_arr = np.clip(beta_sched + beta_wave, *dc.beta_sol_bounds)
        csup_true_arr = np.clip(csup_sched + csup_wave, *dc.csup_bounds_gl)
        cmix_true_arr = np.clip(pc.cmix_nom_gl + cmix_wave, *dc.cmix_bounds_gl)
        temp_true_arr = np.clip(pc.temp_nom_c + temp_wave, *dc.temp_bounds_c)
        fe_true_arr = np.clip(
            pc.fe3_sup_gl + dc.fe3_sup_csup_slope * (csup_true_arr - pc.csup_nom_gl) + fe_wave,
            *dc.fe3_sup_bounds_gl,
        )

        # 3. Asynchronous Dual-Clock Spatial Calcine Feeders M1(t) & M2(t) Driven by Shared Macro Target Z_macro(t)
        #    Preserves macro Corr(M1, M2) ~ 0.75-0.85 while keeping <=15-min simultaneous shifts ~9-12% (real plant: 9.5%)!
        r_m1, r_m2, r_zmac = [np.random.default_rng(s) for s in np.random.SeedSequence(int(r_m12.integers(1, 2**31 - 1))).spawn(3)]
        z_mac0 = z_week_center - 0.35 * z_week_trend + float(r_zmac.normal(0.0, 0.45 * z_week_std))
        def _sample_z_macro(tk: int, cur_z: float, rg: np.random.Generator) -> float:
            z_tr = z_week_center + z_week_trend * (((tk - cut_min) / float(max(1, horizon_min))) - 0.5)
            cand = z_tr + (
                float(rg.uniform(-1.25, 1.30))
                if float(rg.random()) < 0.28
                else float(rg.normal(0.0, 0.95 * z_week_std))
            )
            if abs(cand - cur_z) < 0.45:
                sgn = 1.0 if (cand >= cur_z and cur_z < 1.05) or cur_z <= -1.05 else -1.0
                cand = cur_z + sgn * float(rg.uniform(0.50, 0.95))
            return cand

        z_macro = _piecewise_async_channel(
            r_zmac,
            T,
            v0=z_mac0,
            bounds=(-1.65, 1.75),
            hold_range=(260, 680),
            ramp_range=(12, 38),
            sampler_fn=_sample_z_macro,
        )

        lo1, hi1 = dc.m1_bounds_th
        lo2, hi2 = dc.m2_bounds_th
        h_lo, h_hi = dc.m12_hold_min_range
        idio_std = 0.32

        def _z_to_feeder(z_val: float, lo_b: float, hi_b: float) -> float:
            u_val = _std_norm_cdf(z_val)
            return float(np.clip(lo_b + (hi_b - lo_b) * (0.04 + 0.92 * u_val), lo_b, hi_b))

        m1_base = np.empty(T, dtype=np.float64)
        cur1 = _z_to_feeder(float(z_macro[0]) + float(r_m1.normal(0.0, idio_std)), lo1, hi1)
        t1 = min(T, int(r_m1.integers(20, max(75, int(h_hi * 0.45)))))
        m1_base[:t1] = cur1
        while t1 < T:
            t_look1 = min(T - 1, t1 + 45)
            z1_cand = float(z_macro[t_look1]) + float(r_m1.normal(0.0, idio_std))
            nxt1 = _z_to_feeder(z1_cand, lo1, hi1)
            if abs(nxt1 - cur1) < 1.4:
                sgn1 = 1.0 if (_z_to_feeder(float(z_macro[t_look1]), lo1, hi1) >= cur1) else -1.0
                nxt1 = float(np.clip(cur1 + sgn1 * float(r_m1.uniform(1.4, 2.6)), lo1, hi1))
            t1, cur1 = self._apply_single_feeder_transition(r_m1, m1_base, t1, cur1, nxt1, (lo1, hi1))
            if t1 >= T:
                break
            hold1 = int(r_m1.integers(h_lo, h_hi + 1))
            end1 = min(T, t1 + hold1)
            m1_base[t1:end1] = cur1
            t1 = end1

        m2_base = np.empty(T, dtype=np.float64)
        cur2 = _z_to_feeder(float(z_macro[0]) + float(r_m2.normal(0.0, idio_std)), lo2, hi2)
        t2 = min(T, int(r_m2.integers(35, max(95, int(h_hi * 0.55)))))
        m2_base[:t2] = cur2
        while t2 < T:
            t_look2 = min(T - 1, t2 + 45)
            z2_cand = float(z_macro[t_look2]) + float(r_m2.normal(0.0, idio_std))
            nxt2 = _z_to_feeder(z2_cand, lo2, hi2)
            if abs(nxt2 - cur2) < 1.2:
                sgn2 = 1.0 if (_z_to_feeder(float(z_macro[t_look2]), lo2, hi2) >= cur2) else -1.0
                nxt2 = float(np.clip(cur2 + sgn2 * float(r_m2.uniform(1.2, 2.3)), lo2, hi2))
            t2, cur2 = self._apply_single_feeder_transition(r_m2, m2_base, t2, cur2, nxt2, (lo2, hi2))
            if t2 >= T:
                break
            hold2 = int(r_m2.integers(h_lo + 10, h_hi + 20))
            end2 = min(T, t2 + hold2)
            m2_base[t2:end2] = cur2
            t2 = end2

        # 4. Tank 3# Calcine M3 Mode-A (High-load overflow when M1+M2 >= 45.5 t/h, ~30-36% total ON)
        fa_lo_g, fa_hi_g = dc.v21_fa_feasible_bounds_m3h
        m3_mode_a = np.zeros(T, dtype=np.float64)
        m3_lo, m3_hi = dc.m3_on_bounds_th
        t_m3 = int(r_m3.integers(15, 110))
        cur_m3 = 0.0
        while t_m3 < T:
            hold_m3 = int(r_m3.integers(130, 380))
            end_seg = min(T, t_m3 + hold_m3)
            m12_avg = float(np.mean(m1_base[t_m3:end_seg] + m2_base[t_m3:end_seg]))
            if m12_avg >= dc.m3_high_load_thr_th:
                turn_on = float(r_m3.random()) < dc.m3_high_load_on_prob
            elif m12_avg >= 40.0:
                turn_on = float(r_m3.random()) < 0.11
            else:
                turn_on = False

            if turn_on:
                load_excess = max(0.0, (m12_avg - 42.0) / 14.0)
                center_m3 = m3_lo + min(1.0, load_excess) * (m3_hi - m3_lo - 1.5) + 0.8
                nxt_m3 = float(np.clip(r_m3.normal(center_m3, 1.3), m3_lo, m3_hi))
                nxt_m3 = round(nxt_m3 * 2.0) / 2.0
                # Segment-level prior feasibility cap (never touches Cf(t)!)
                cf_seg_min = float(np.min(cf_true_arr[t_m3:end_seg]))
                beta_seg_max = float(np.max(beta_true_arr[t_m3:end_seg]))
                fa_chk = self._estimate_fa_star(
                    m12_avg + 0.86 * nxt_m3, 255.0, 115.0, cf_seg_min, 22.0, pc.cmix_nom_gl, beta_seg_max, 4.0
                )
                if fa_chk > fa_hi_g:
                    nxt_m3 = 0.0 if fa_chk - fa_hi_g > 18.0 else max(m3_lo, round((nxt_m3 - 2.5) * 2.0) / 2.0)
            else:
                nxt_m3 = 0.0

            ramp_m3 = int(r_m3.integers(5, 10))
            end_r = min(end_seg, t_m3 + ramp_m3)
            if end_r > t_m3:
                idx = np.arange(1, end_r - t_m3 + 1, dtype=np.float64)
                w = 0.5 * (1.0 - np.cos(math.pi * idx / float(ramp_m3)))
                m3_mode_a[t_m3:end_r] = cur_m3 + w * (nxt_m3 - cur_m3)
            if end_seg > end_r:
                m3_mode_a[end_r:end_seg] = nxt_m3
            cur_m3 = nxt_m3
            t_m3 = end_seg

        # 5. Asynchronous Fsup(t) & Fmix(t) Channels
        m_pre_tot = m1_base + m2_base + m3_mode_a
        fsup0 = float(np.clip(282.0 + 1.85 * (m_pre_tot[0] - 46.0) + r_liq.normal(0.0, 30.0), 205.0, 395.0))
        fsup_base = _piecewise_async_channel(
            r_liq,
            T,
            v0=fsup0,
            bounds=(192.0, 425.0),
            hold_range=(260, 1080),
            ramp_range=(8, 60),
            sampler_fn=lambda tk, _c, rg: 282.0 + 1.85 * (m_pre_tot[min(T - 1, tk)] - 46.0) + float(rg.normal(0.0, 38.0)),
        )
        fmix0 = float(np.clip(128.0 + 0.70 * (m_pre_tot[0] - 46.0) + r_liq.normal(0.0, 24.0), 78.0, 192.0))
        fmix_base = _piecewise_async_channel(
            r_liq,
            T,
            v0=fmix0,
            bounds=(72.0, 198.0),
            hold_range=(300, 1260),
            ramp_range=(6, 50),
            sampler_fn=lambda tk, _c, rg: 128.0 + 0.72 * (m_pre_tot[min(T - 1, tk)] - 46.0) + float(rg.normal(0.0, 30.0)),
        )

        # 6. Sparse Independent Poisson Discrete Shocks (< 10% in S1-S3, <= 11.8% in S4)
        mix_gate = np.ones(T, dtype=np.float64)
        sup_pulse = np.zeros(T, dtype=np.float64)
        m_cut_frac = np.zeros(T, dtype=np.float64)
        shock_raw = np.zeros(T, dtype=np.bool_)
        shock_cap_frac = 0.118 if is_s4 else 0.092
        max_shock_min = int(shock_cap_frac * horizon_min)

        if dc.enable_v21_discrete_shocks:
            t_cur = int(r_shock.exponential(1050.0 / shock_rate_mult)) + 30
            while t_cur < cut_min + horizon_min - 60:
                dur = int(r_shock.integers(28, 80))
                kept_add = int(np.sum(~shock_raw[max(cut_min, t_cur) : min(cut_min + horizon_min, t_cur + dur)]))
                if int(shock_raw[cut_min : cut_min + horizon_min].sum()) + kept_add <= max_shock_min:
                    ramp_dn = int(r_shock.integers(2, 5))
                    ramp_up = int(r_shock.integers(3, 7))
                    e0 = min(T, t_cur + dur)
                    for k in range(t_cur, e0):
                        mix_gate[k] = max(0.0, 1.0 - (k - t_cur + 1) / float(ramp_dn))
                    for k in range(e0, min(T, e0 + ramp_up)):
                        mix_gate[k] = min(1.0, (k - e0 + 1) / float(ramp_up))
                    shock_raw[t_cur:e0] = True
                t_cur += dur + int(r_shock.exponential(1650.0 / shock_rate_mult)) + 260

            t_cur = int(r_shock.exponential(1350.0 / shock_rate_mult)) + 45
            while t_cur < cut_min + horizon_min - 70:
                dur = int(r_shock.integers(32, 82))
                e0 = min(T, t_cur + dur)
                kept_add = int(np.sum(~shock_raw[max(cut_min, t_cur) : min(cut_min + horizon_min, e0)]))
                if int(shock_raw[cut_min : cut_min + horizon_min].sum()) + kept_add <= max_shock_min:
                    sign = 1.0 if float(r_shock.random()) < 0.72 else -1.0
                    mag = sign * float(r_shock.uniform(65.0, 108.0))
                    # Event-level prior bound on positive Fsup surge so low-load Fa* stays >= fa_lo_g without bumping M1/M2!
                    if mag > 0.0:
                        m_seg_min = float(np.min(m_pre_tot[t_cur:e0]))
                        fa_surge_est = self._estimate_fa_star(
                            m_seg_min,
                            float(np.max(fsup_base[t_cur:e0])) + mag,
                            float(np.max(fmix_base[t_cur:e0])),
                            float(np.max(cf_true_arr[t_cur:e0])),
                            float(np.max(csup_true_arr[t_cur:e0])),
                            pc.cmix_nom_gl,
                            float(np.min(beta_true_arr[t_cur:e0])),
                            float(np.max(unmeas_sched[t_cur:e0])),
                        )
                        if fa_surge_est < fa_lo_g + 4.0:
                            mag = 0.0
                    if abs(mag) >= 35.0:
                        r_f = int(r_shock.integers(3, 9))
                        r_b = int(r_shock.integers(5, 12))
                        for k in range(t_cur, e0):
                            sup_pulse[k] += mag * min(1.0, (k - t_cur + 1) / float(r_f))
                        for k in range(e0, min(T, e0 + r_b)):
                            sup_pulse[k] += mag * max(0.0, 1.0 - (k - e0 + 1) / float(r_b))
                        shock_raw[t_cur:e0] = True
                t_cur += dur + int(r_shock.exponential(2150.0 / shock_rate_mult)) + 320

            t_cur = int(r_shock.exponential(2200.0 / shock_rate_mult)) + 60
            while t_cur < cut_min + horizon_min - 60:
                dur = int(r_shock.integers(24, 58))
                e0 = min(T, t_cur + dur)
                kept_add = int(np.sum(~shock_raw[max(cut_min, t_cur) : min(cut_min + horizon_min, e0)]))
                if (m1_base[t_cur] + m2_base[t_cur]) >= 36.0 and int(shock_raw[cut_min : cut_min + horizon_min].sum()) + kept_add <= max_shock_min:
                    frac = float(r_shock.uniform(0.15, 0.25))
                    r_f = int(r_shock.integers(3, 8))
                    r_b = int(r_shock.integers(4, 10))
                    for k in range(t_cur, e0):
                        m_cut_frac[k] = max(m_cut_frac[k], frac * min(1.0, (k - t_cur + 1) / float(r_f)))
                    for k in range(e0, min(T, e0 + r_b)):
                        m_cut_frac[k] = max(m_cut_frac[k], frac * max(0.0, 1.0 - (k - e0 + 1) / float(r_b)))
                    shock_raw[t_cur:e0] = True
                t_cur += dur + int(r_shock.exponential(3300.0 / shock_rate_mult)) + 420

        # 7. Assemble C^1-smooth trajectories (ZERO mutation of Cf(t) / beta_sol(t) / Csup(t)!)
        m1_wave = smooth_second_order_drift(r_rip, T, tau_ou_min=95.0, tau_smooth_min=38.0, sigma=0.05, bounds=(-0.15, 0.15))
        m2_wave = smooth_second_order_drift(r_rip, T, tau_ou_min=95.0, tau_smooth_min=38.0, sigma=0.04, bounds=(-0.12, 0.12))
        sup_wave = smooth_second_order_drift(r_rip, T, tau_ou_min=110.0, tau_smooth_min=36.0, sigma=9.0, bounds=(-25.0, 25.0))
        mix_wave = smooth_second_order_drift(r_rip, T, tau_ou_min=95.0, tau_smooth_min=32.0, sigma=7.2, bounds=(-19.0, 19.0))
        aacid_wave = smooth_second_order_drift(r_rip, T, tau_ou_min=120.0, tau_smooth_min=35.0, sigma=0.010, bounds=(-0.03, 0.03))

        scale_vec = 1.0 - m_cut_frac
        m1_g = np.clip(m1_base * scale_vec + m1_wave, 10.5, hi1)
        m2_g = np.clip(m2_base * scale_vec + m2_wave, 7.0, hi2)
        m3_g = m3_mode_a * scale_vec
        fst_arr = np.clip(fsup_base + sup_pulse + sup_wave, *dc.fsup_bounds_m3h)
        fmix_on_arr = np.clip(fmix_base + mix_wave, 0.0, dc.fmix_bounds_m3h[1])
        fmt_arr = np.clip(mix_gate * fmix_on_arr, *dc.fmix_bounds_m3h)

        # Campaign-level uniform scalar cap ONLY if peak Fa* exceeds physical dual-valve headroom (preserves flat plateaus & zero Cf correlation!)
        c_res = 0.81
        net_cf_vec = np.maximum(50.0, cf_true_arr - c_res)
        csup_eff_nom = pc.csup_nom_gl + pc.csup_fe_hydrolysis_equiv_gl
        nom_net = (
            pc.fa_nom_m3h * (pc.cf_nom_gl - c_res)
            + pc.fsup_nom_m3h * (csup_eff_nom - c_res)
            + pc.fmix_nom_m3h * (pc.cmix_nom_gl - c_res)
        )
        k_zn = nom_net / (pc.m_tot_nom_th * pc.beta_sol_nom)
        req_vec = (
            k_zn * beta_true_arr * (m1_g + m2_g + 0.86 * m3_g)
            - (csup_true_arr - c_res) * fst_arr
            - (cmix_true_arr - c_res) * fmt_arr
            - unmeas_sched * (dc.cf_unmeas_gl - c_res)
        )
        fa_est_vec = req_vec / net_cf_vec
        peak_fa = float(np.percentile(fa_est_vec, 99.5))
        if peak_fa > fa_hi_g:
            # Uniformly trim high-end calcine excess by a single campaign constant (zero minute-by-minute tracking!)
            excess_m = (peak_fa - fa_hi_g) * float(np.median(net_cf_vec)) / max(100.0, k_zn * float(np.median(beta_true_arr)))
            m1_g = np.clip(m1_g - 0.58 * excess_m * np.maximum(0.0, (m1_g - 18.0) / 14.0), 10.5, hi1)
            m2_g = np.clip(m2_g - 0.42 * excess_m * np.maximum(0.0, (m2_g - 13.0) / 14.0), 7.0, hi2)

        self._fsup_traj[:] = fst_arr
        self._fmix_traj[:] = fmt_arr
        self._cf_traj[:] = cf_true_arr
        self._csup_traj[:] = csup_true_arr
        self._cmix_traj[:] = cmix_true_arr
        self._beta_traj[:] = beta_true_arr
        self._theta_traj[:] = theta_sched
        self._mslow_traj[:] = mslow_sched
        self._mfast_traj[:] = mfast_sched
        self._unmeas_traj[:] = unmeas_sched
        self._fe3_traj[:] = fe_true_arr
        self._temp_traj[:] = temp_true_arr
        self._aacid_traj[:] = np.clip(pc.alpha_acid_nom + aacid_wave, *dc.alpha_acid_bounds)

        # 8. Mode-B Iso-Total Cross-Tank Shifts (strictly zero-sum delta on M1 + M2 + M3!)
        self.iso_shift_mask.fill(False)
        self.iso_shift_windows.clear()
        c_lo, c_hi = dc.m3_iso_shift_count_range
        if is_s4:
            c_lo, c_hi = c_lo + 1, c_hi + 1
        elif is_s1:
            c_lo, c_hi = max(1, c_lo - 1), max(2, c_hi - 1)
        if horizon_min >= 3600:
            n_iso = int(r_m3.integers(c_lo, c_hi + 1))
        elif horizon_min >= 360:
            n_iso = max(1, int(round(c_lo * horizon_min / 7200.0)))
        else:
            n_iso = 0

        if n_iso > 0:
            usable_lo = cut_min + 45
            usable_hi = min(T - 40, cut_min + horizon_min - 55)
            span_each = max(180, (usable_hi - usable_lo) // n_iso)
            d_lo, d_hi = dc.m3_iso_shift_dur_range_min
            mag_lo, mag_hi = dc.m3_iso_shift_mag_bounds_th
            if is_s5:
                mag_lo, mag_hi = mag_lo + 0.8, mag_hi + 1.0

            for idx_iso in range(n_iso):
                sec_s = usable_lo + idx_iso * span_each
                sec_e = min(usable_hi, sec_s + span_each - 35)
                dur = min(max(60, sec_e - sec_s - 10), int(r_m3.integers(d_lo, d_hi + 1)))
                if sec_e - dur <= sec_s + 5:
                    continue

                # Score candidate starts: strictly require M3_mode_a == 0 (zero hard-chop notches!) and zero discrete shocks
                best_ts = None
                best_score = -1e9
                for cand in range(sec_s, sec_e - dur, 10):
                    sl = slice(cand, cand + dur)
                    if np.any(shock_raw[max(0, cand - 20) : min(T, cand + dur + 20)]):
                        continue
                    if np.any(m3_g[max(0, cand - 20) : min(T, cand + dur + 20)] > 0.02):
                        continue
                    m12_sl = m1_g[sl] + m2_g[sl]
                    if float(np.min(m12_sl)) < 27.5:
                        continue
                    flat_pen = 2.5 * float(np.max(m12_sl) - np.min(m12_sl))
                    mid_bonus = -0.15 * abs(float(np.mean(m12_sl)) - 41.0)
                    sc = -flat_pen + mid_bonus + float(r_m3.normal(0.0, 0.30))
                    if sc > best_score:
                        best_score = sc
                        best_ts = cand

                if best_ts is None:
                    # Fallback: search anywhere in usable horizon with M3_mode_a == 0 and >= 200m spacing from existing shifts
                    for cand in range(usable_lo, usable_hi - dur, 15):
                        if np.any(shock_raw[max(0, cand - 15) : min(T, cand + dur + 15)]):
                            continue
                        if np.any(m3_g[max(0, cand - 15) : min(T, cand + dur + 15)] > 0.02):
                            continue
                        if any(abs(cand - prev_s) < 260 for prev_s, _, _, _ in self.iso_shift_windows):
                            continue
                        m12_sl = m1_g[cand : cand + dur] + m2_g[cand : cand + dur]
                        if float(np.min(m12_sl)) < 27.5:
                            continue
                        best_ts = cand
                        break

                if best_ts is None:
                    continue

                te = best_ts + dur

                u_src = float(r_m3.random())
                if u_src < 0.60:
                    alpha_src, src_lbl = 1.0, "1#->3#"
                    max_avail = float(np.min(m1_g[best_ts:te]) - 11.5)
                elif u_src < 0.85:
                    alpha_src, src_lbl = 0.0, "2#->3#"
                    max_avail = float(np.min(m2_g[best_ts:te]) - 7.5)
                else:
                    alpha_src, src_lbl = 0.65, "1&2#->3#"
                    max_avail = min(
                        float(np.min(m1_g[best_ts:te]) - 11.5) / 0.65,
                        float(np.min(m2_g[best_ts:te]) - 7.5) / 0.35,
                    )

                dm_iso = float(np.clip(round(float(r_m3.uniform(mag_lo, mag_hi)) * 2.0) / 2.0, 4.5, max(4.5, max_avail)))
                if max_avail < 4.5:
                    continue

                r_in = int(r_m3.integers(6, 11))
                r_out = int(r_m3.integers(6, 11))
                env = np.ones(dur, dtype=np.float64)
                idx_in = np.arange(1, min(dur, r_in) + 1, dtype=np.float64)
                env[: len(idx_in)] = 0.5 * (1.0 - np.cos(math.pi * idx_in / float(r_in)))
                idx_out = np.arange(1, min(dur, r_out) + 1, dtype=np.float64)
                env[dur - len(idx_out) :] = np.minimum(
                    env[dur - len(idx_out) :],
                    0.5 * (1.0 + np.cos(math.pi * idx_out / float(r_out))),
                )

                delta_vec = dm_iso * env
                m1_g[best_ts:te] -= alpha_src * delta_vec
                m2_g[best_ts:te] -= (1.0 - alpha_src) * delta_vec
                m3_g[best_ts:te] += delta_vec
                self.iso_shift_mask[best_ts:te] = True
                self.iso_shift_windows.append((int(best_ts), int(te), float(dm_iso), src_lbl))

        self._m1_traj[:] = m1_g
        self._m2_traj[:] = m2_g
        self._m3_traj[:] = m3_g
        self._m_tot_traj[:] = m1_g + m2_g + m3_g

        self.shock_active_mask = shock_raw
        self.fmix_off_mask = self._fmix_traj < 5.0
        self.mode_timeline = self._classify_regimes_posthoc(self._m_tot_traj, shock_raw)

        m_post = self._m_tot_traj[cut_min : cut_min + horizon_min]
        m3_on_pct = 100.0 * float(np.mean(self._m3_traj[cut_min : cut_min + horizon_min] > 0.5))
        self.week_profile_desc = (
            f"总矿均值{m_post.mean():.0f}t/h [{m_post.min():.0f}~{m_post.max():.0f}] "
            f"| 3#矿开启{m3_on_pct:.0f}% (等总量切槽{len(self.iso_shift_windows)}次)"
        )

        # Anchor t=0 steady-state solver
        mt0_eff = float(self._m1_traj[0] + self._m2_traj[0] + 0.86 * self._m3_traj[0])
        fa0_est = self._estimate_fa_star(
            mt0_eff,
            float(self._fsup_traj[0]),
            float(self._fmix_traj[0]),
            float(self._cf_traj[0]),
            float(self._csup_traj[0]),
            float(self._cmix_traj[0]),
            float(self._beta_traj[0]),
            float(self._unmeas_traj[0]),
        )
        fa_nom0 = float(
            np.clip(
                self._estimate_fa_star(
                    float(self._m_tot_traj[0]),
                    float(self._fsup_traj[0]),
                    float(self._fmix_traj[0]),
                    pc.cf_nom_gl,
                    pc.csup_nom_gl,
                    pc.cmix_nom_gl,
                    pc.beta_sol_nom,
                ),
                fa_lo_g,
                fa_hi_g,
            )
        )
        self.initial_regime_center = (
            float(self._m_tot_traj[0]),
            float(self._fsup_traj[0]),
            float(self._fmix_traj[0]),
            fa_nom0,
        )
        self.initial_fa_est_m3h = float(np.clip(fa0_est, pc.fa_min_m3h, pc.fa_max_m3h))
        self._t_min = 0
        return self._sample_at(0)

    def _classify_regimes_posthoc(self, m_tot_arr: np.ndarray, shock_raw: np.ndarray) -> list[str]:
        T = self.total_min
        pc = self.pcfg
        c_res = 0.81
        net_cf_nom = pc.cf_nom_gl - c_res
        k_sup = (pc.csup_nom_gl + pc.csup_fe_hydrolysis_equiv_gl - c_res) / net_cf_nom
        k_mix = (pc.cmix_nom_gl - c_res) / net_cf_nom
        gamma_m = (pc.fa_nom_m3h + k_sup * pc.fsup_nom_m3h + k_mix * pc.fmix_nom_m3h) / pc.m_tot_nom_th

        fa_true_eq = np.empty(T, dtype=np.float64)
        fa_stat_ff = np.empty(T, dtype=np.float64)
        for k in range(T):
            mt_eff = float(self._m1_traj[k] + self._m2_traj[k] + 0.86 * self._m3_traj[k])
            fa_true_eq[k] = self._estimate_fa_star(
                mt_eff,
                float(self._fsup_traj[k]),
                float(self._fmix_traj[k]),
                float(self._cf_traj[k]),
                float(self._csup_traj[k]),
                float(self._cmix_traj[k]),
                float(self._beta_traj[k]),
                float(self._unmeas_traj[k]),
            )
            fa_stat_ff[k] = gamma_m * float(m_tot_arr[k]) - k_sup * float(self._fsup_traj[k]) - k_mix * pc.fmix_nom_m3h
        fa_bias = fa_true_eq - fa_stat_ff

        raw_tags: list[str] = ["W1_calm"] * T
        for k in range(T):
            t_back = max(0, k - 75)
            t_fwd = min(T - 1, k + 15)
            m_win = m_tot_arr[t_back : t_fwd + 1]
            dm_transit = float(np.max(m_win) - np.min(m_win))
            m3_win = self._m3_traj[max(0, k - 45) : min(T, k + 10)]
            dm3_transit = float(np.max(m3_win) - np.min(m3_win))
            b_win = fa_bias[max(0, k - 75) : min(T, k + 20)]
            dbias_transit = float(np.max(b_win) - np.min(b_win))
            rel_bias = abs(float(fa_bias[k])) / max(65.0, abs(float(fa_stat_ff[k])))
            in_shock_prop = bool(np.any(shock_raw[max(0, k - 55) : k + 1]))

            if in_shock_prop and (rel_bias > 0.125 or dm_transit > 6.5):
                raw_tags[k] = "W5_compound_stress"
            elif dm_transit > 8.5 and (rel_bias > 0.135 or dbias_transit > 12.0):
                raw_tags[k] = "W5_compound_stress"
            elif in_shock_prop:
                raw_tags[k] = "W4_discrete_shock"
            elif dm_transit > 4.2 or dm3_transit > 3.5 or abs(float(m_tot_arr[k]) - 45.0) > 15.0:
                raw_tags[k] = "W2_load_shift"
            elif abs(float(fa_bias[k])) > 11.5 or rel_bias > 0.100 or dbias_transit > 7.5:
                raw_tags[k] = "W3_batch_drift"
            else:
                raw_tags[k] = "W1_calm"

        smoothed = list(raw_tags)
        for _ in range(2):
            i = 0
            while i < T:
                j = i + 1
                while j < T and smoothed[j] == smoothed[i]:
                    j += 1
                if (j - i) < 25 and smoothed[i] not in ("W4_discrete_shock", "W5_compound_stress"):
                    rep = smoothed[i - 1] if i > 0 else (smoothed[j] if j < T else smoothed[i])
                    for idx_k in range(i, j):
                        smoothed[idx_k] = rep
                i = j
        return smoothed

    def _sample_at(self, idx: int) -> ExogenousSample:
        k = max(0, min(self.total_min - 1, int(idx)))
        m1 = float(self._m1_traj[k])
        m2 = float(self._m2_traj[k])
        m3 = float(self._m3_traj[k])
        mt = m1 + m2 + m3
        ac = m1 / max(mt, 1e-6)
        return ExogenousSample(
            m_tot_th=mt,
            m1_true_th=m1,
            m2_true_th=m2,
            m3_true_th=m3,
            fsup_true_m3h=float(self._fsup_traj[k]),
            fmix_true_m3h=float(self._fmix_traj[k]),
            alpha_acid_true=float(self._aacid_traj[k]),
            alpha_calc_true=ac,
            cf_true_gl=float(self._cf_traj[k]),
            csup_true_gl=float(self._csup_traj[k]),
            cmix_true_gl=float(self._cmix_traj[k]),
            beta_sol_true=float(self._beta_traj[k]),
            temp_true_c=float(self._temp_traj[k]),
            enable_belt_drift=(self.dcfg.scenario != "S1_stationary_grade"),
            theta_fast_true=float(self._theta_traj[k]),
            mult_fast_true=float(self._mfast_traj[k]),
            mult_slow_true=float(self._mslow_traj[k]),
            f_unmeas_true_m3h=float(self._unmeas_traj[k]),
            fe3_sup_true_gl=float(self._fe3_traj[k]),
        )

    def step(self, rng: np.random.Generator) -> ExogenousSample:
        del rng
        self._t_min = min(self.total_min - 1, self._t_min + 1)
        return self._sample_at(self._t_min)


REGIME_ID_TO_NAME: dict[int, str] = {
    1: "R1",
    2: "R2",
    3: "R3",
    4: "R4a",
    5: "R4b",
}
REGIME_NAME_TO_ID: dict[str, int] = {v: k for k, v in REGIME_ID_TO_NAME.items()}


def _cosine_ramp(length: int) -> np.ndarray:
    if length <= 0:
        return np.empty(0, dtype=np.float64)
    idx = np.arange(1, length + 1, dtype=np.float64)
    return 0.5 * (1.0 - np.cos(math.pi * idx / float(length)))


def _generate_batch_channel_with_switches(
    rng: np.random.Generator,
    total_len: int,
    bounds: tuple[float, float],
    hold_range: tuple[int, int],
    ramp_range: tuple[int, int],
    *,
    warmup_offset: int = 720,
) -> tuple[np.ndarray, list[int]]:
    """Generate stationary piecewise-smooth batch trajectory and switch start indices in [0, total_len)."""
    lo, hi = float(bounds[0]), float(bounds[1])
    T_ext = int(total_len) + int(warmup_offset)
    arr = np.empty(T_ext, dtype=np.float64)
    switch_points_ext: list[int] = []

    cur = float(rng.uniform(lo, hi))
    t = 0
    first_hold = int(rng.integers(hold_range[0], hold_range[1] + 1))
    end0 = min(T_ext, first_hold)
    arr[:end0] = cur
    t = end0

    while t < T_ext:
        switch_points_ext.append(t)
        nxt = float(rng.uniform(lo, hi))
        # Mild anti-triviality: ensure an actual batch tank/silo switch changes composition noticeably
        if abs(nxt - cur) < 0.14 * (hi - lo):
            nxt = float(rng.uniform(lo, hi))
        ramp = int(rng.integers(ramp_range[0], ramp_range[1] + 1))
        end_r = min(T_ext, t + ramp)
        if end_r > t:
            w = _cosine_ramp(end_r - t)
            arr[t:end_r] = cur + w * (nxt - cur)
        t = end_r
        cur = nxt
        if t >= T_ext:
            break
        hold = int(rng.integers(hold_range[0], hold_range[1] + 1))
        end_h = min(T_ext, t + hold)
        arr[t:end_h] = cur
        t = end_h

    out = arr[warmup_offset : warmup_offset + total_len].copy()
    switches = [sp - warmup_offset for sp in switch_points_ext if 0 <= (sp - warmup_offset) < total_len]
    return out, switches


class RegimeWeekGenerator:
    """V2.2-2D asynchronous multi-axis weekly disturbance generator calibrated to Zhuzhou DCS data.

    Upgraded realism & physical attribution features:
      1. Multi-axis asynchronous stepping across empirical Zhuzhou Smelter feeder tiers (`浸出数据.xlsx`),
         eliminating simultaneous 5-channel jump walls and filling all load bands (`28..65 t/h`, including
         `35 t/h`, `45 t/h`, `48-50 t/h`) without artificial dead gaps.
      2. Causal Tank-3# calcine (`M3`) logic: high-load capacity overflow automatically triggered when
         `M1_sp + M2_sp >= 50 t/h` (`M3 in {5, 7, 10, 12} t/h`), minor shoulder steps when `44.5 <= M1+M2 < 50`,
         plus `R4a` iso-total cross-tank transfers (`1#/2# -> 3#`) preserving live belt micro-ripples.
      3. Hydraulic settling wake attribution (`+95~115 min` 3-tank residence memory):
           - `R4a` (`regime_id=4`) includes `+105 min` post-return acid-mismatch wake;
           - `R4b` (`regime_id=5`) includes `+95 min` post-restart mixed-liquor dilution wake;
           - `regime_flag` (4-bit mask: `bit0` high load `M1+M2>=50`, `bit1` `R4a+105m` wake,
             `bit2` hidden `Cf/beta/Csup` `+105-115m` wake, `bit3` feed step `+95m` wake).
      4. `preview_schedule` executes ONLY `rng_sched`, matching `ZhuyeNeutralLeachEnv` `regime_id` bit-for-bit,
         while `Cf` and `beta_sol` remain on an isolated `rng_prim` stream invariant to `enable_secondary_disturbances`.
    """

    # Ergodic throughput-campaign jump matrix on {0: R1 Nominal, 1: R2 Low-Load, 2: R3 High-Load}
    # Forbids direct R2 <-> R3 cliff jumps (every Low <-> High shift steps smoothly through R1!),
    # calibrated so stationary post-wake shares hit (R1=55%, R2=15%, R3=15%, R4a=8%, R4b=7%).
    MACRO_JUMP_MATRIX: tuple[tuple[float, float, float], ...] = (
        (0.675, 0.174, 0.151),  # from R1 (Nominal Dual-Tank; preserves ~8-9% calm weeks)
        (0.605, 0.395, 0.000),  # from R2 (Low-Load -> steps back via R1, zero R2->R3 cliff)
        (0.645, 0.000, 0.355),  # from R3 (High-Load -> steps back via R1, zero R3->R2 cliff)
    )

    # Plant-calibrated discrete calcine feeder tier tables from Zhuzhou DCS (`浸出数据.xlsx`, N=8,330)
    LOW_TIER_PAIRS: tuple[tuple[float, float], ...] = (
        (16.0, 12.0),
        (18.0, 12.0),
        (20.0, 12.0),
        (18.0, 15.0),
        (20.0, 14.0),
        (20.0, 15.0),
        (20.0, 16.0),
    )
    LOW_TIER_PROBS: tuple[float, ...] = (0.09, 0.14, 0.08, 0.19, 0.10, 0.28, 0.12)

    NOM_TIER_PAIRS: tuple[tuple[float, float], ...] = (
        (20.0, 18.0),
        (20.0, 20.0),
        (25.0, 15.0),
        (22.0, 18.0),
        (26.0, 15.0),
        (22.0, 20.0),
        (24.0, 18.0),
        (25.0, 18.0),
        (24.0, 20.0),
        (22.0, 22.0),
        (25.0, 20.0),
        (26.0, 20.0),
        (24.0, 22.0),
        (25.0, 22.0),
        (26.0, 22.0),
        (25.0, 24.0),
    )
    NOM_TIER_PROBS: tuple[float, ...] = (
        0.045,
        0.135,
        0.055,
        0.035,
        0.025,
        0.055,
        0.025,
        0.035,
        0.065,
        0.030,
        0.195,
        0.120,
        0.035,
        0.050,
        0.060,
        0.035,
    )

    HIGH_TIER_PAIRS: tuple[tuple[float, float], ...] = (
        (25.0, 25.0),
        (26.0, 25.0),
        (26.0, 26.0),
        (28.0, 25.0),
        (28.0, 26.0),
        (30.0, 25.0),
    )
    HIGH_TIER_PROBS: tuple[float, ...] = (0.26, 0.30, 0.14, 0.16, 0.08, 0.06)

    def __init__(self, plant_cfg: PlantConfig, dist_cfg: DisturbanceConfig, *, total_minutes: int = 7475):
        self.pcfg = plant_cfg
        self.dcfg = dist_cfg
        self.total_min = max(600, int(total_minutes))
        self._t_min = 0

        self.initial_fa_est_m3h: float = plant_cfg.fa_nom_m3h
        self.initial_regime_center: tuple[float, float, float, float] = (
            plant_cfg.m_tot_nom_th,
            plant_cfg.fsup_nom_m3h,
            plant_cfg.fmix_nom_m3h,
            plant_cfg.fa_nom_m3h,
        )
        self.week_profile_desc: str = ""
        self.week_archetype: str = "partial"
        self.iso_shift_mask = np.zeros(self.total_min, dtype=np.bool_)
        self.iso_wake_mask = np.zeros(self.total_min, dtype=np.bool_)
        self.fmix_off_mask = np.zeros(self.total_min, dtype=np.bool_)
        self.fmix_wake_mask = np.zeros(self.total_min, dtype=np.bool_)
        self.regime_id_traj = np.ones(self.total_min, dtype=np.int32)
        self.macro_id_traj = np.ones(self.total_min, dtype=np.int32)
        self.regime_flag_traj = np.zeros(self.total_min, dtype=np.int32)
        self.mins_since_switch_traj = np.full(self.total_min, 9999, dtype=np.int32)
        self.latent_cluster_id_traj = np.zeros(self.total_min, dtype=np.int32)
        self.delta_fa_star_traj = np.zeros(self.total_min, dtype=np.float64)
        self.guardrail_trigger_pct: float = 0.0

        self._m1_traj = np.zeros(self.total_min, dtype=np.float64)
        self._m2_traj = np.zeros(self.total_min, dtype=np.float64)
        self._m3_traj = np.zeros(self.total_min, dtype=np.float64)
        self._m_tot_traj = np.zeros(self.total_min, dtype=np.float64)
        self._fsup_traj = np.zeros(self.total_min, dtype=np.float64)
        self._fmix_traj = np.zeros(self.total_min, dtype=np.float64)
        self._cf_traj = np.zeros(self.total_min, dtype=np.float64)
        self._csup_traj = np.zeros(self.total_min, dtype=np.float64)
        self._cmix_traj = np.zeros(self.total_min, dtype=np.float64)
        self._beta_traj = np.zeros(self.total_min, dtype=np.float64)
        self._temp_traj = np.zeros(self.total_min, dtype=np.float64)
        self._theta_traj = np.zeros(self.total_min, dtype=np.float64)
        self._mfast_traj = np.ones(self.total_min, dtype=np.float64)
        self._mslow_traj = np.ones(self.total_min, dtype=np.float64)
        self._unmeas_traj = np.zeros(self.total_min, dtype=np.float64)
        self._fe3_traj = np.zeros(self.total_min, dtype=np.float64)
        self._aacid_traj = np.full(self.total_min, plant_cfg.alpha_acid_nom, dtype=np.float64)

    @staticmethod
    def _spawn_streams(rng: np.random.Generator) -> tuple[np.random.Generator, ...]:
        base_seed = int(rng.integers(0, 2**31 - 1))
        ss = np.random.SeedSequence([base_seed, 20261206, 22])
        return tuple(np.random.default_rng(s) for s in ss.spawn(4))

    def _macro_hold_range(self, macro_id: int) -> tuple[int, int]:
        dc = self.dcfg
        if macro_id == 1:
            return dc.v22_r1_hold_min_range
        if macro_id == 2:
            return dc.v22_r2_hold_min_range
        return dc.v22_r3_hold_min_range

    @classmethod
    def _tier_table_for_band(cls, macro_id: int) -> tuple[tuple[tuple[float, float], ...], np.ndarray]:
        if macro_id == 2:
            p = np.asarray(cls.LOW_TIER_PROBS, dtype=np.float64)
            return cls.LOW_TIER_PAIRS, p / np.sum(p)
        if macro_id == 3:
            p = np.asarray(cls.HIGH_TIER_PROBS, dtype=np.float64)
            return cls.HIGH_TIER_PAIRS, p / np.sum(p)
        p = np.asarray(cls.NOM_TIER_PROBS, dtype=np.float64)
        return cls.NOM_TIER_PAIRS, p / np.sum(p)

    @classmethod
    def _sample_band_pair(
        cls,
        rng: np.random.Generator,
        macro_id: int,
        prev_pair: tuple[float, float] | None = None,
        *,
        prefer_single_feeder: bool = False,
    ) -> tuple[float, float]:
        pairs, probs = cls._tier_table_for_band(macro_id)
        if prefer_single_feeder and prev_pair is not None:
            pm1, pm2 = prev_pair
            cand_idx = [
                i
                for i, (m1, m2) in enumerate(pairs)
                if ((abs(m1 - pm1) < 1e-6) != (abs(m2 - pm2) < 1e-6))
                and abs(m1 - pm1) <= 6.0
                and abs(m2 - pm2) <= 6.0
            ]
            if cand_idx:
                sub_p = probs[cand_idx]
                sub_p = sub_p / np.sum(sub_p)
                pick_i = int(rng.choice(cand_idx, p=sub_p))
                return pairs[pick_i]
        pick_i = int(rng.choice(len(pairs), p=probs))
        return pairs[pick_i]

    @staticmethod
    def _smooth_step_array_with_ramps(
        sp_arr: np.ndarray,
        rng: np.random.Generator,
        ramp_range: tuple[int, int],
    ) -> tuple[np.ndarray, list[int]]:
        """Smooth piecewise-constant feeder setpoints with cosine ramps and return step onset indices."""
        out = sp_arr.astype(np.float64).copy()
        n = len(out)
        diffs = np.abs(np.diff(sp_arr))
        chg_idx = [int(k + 1) for k in np.flatnonzero(diffs > 1e-6)]
        step_onsets: list[int] = []
        for idx_pos, k in enumerate(chg_idx):
            v_pre = float(sp_arr[k - 1])
            v_post = float(sp_arr[k])
            if abs(v_post - v_pre) >= 1.95:
                step_onsets.append(k)
            nxt_k = chg_idx[idx_pos + 1] if (idx_pos + 1) < len(chg_idx) else n
            rmp = min(max(1, nxt_k - k - 2), int(rng.integers(ramp_range[0], ramp_range[1] + 1)))
            if rmp > 1:
                out[k : k + rmp] = v_pre + _cosine_ramp(rmp) * (v_post - v_pre)
        return out, step_onsets

    def _build_discrete_schedule(self, rng_sched: np.random.Generator) -> dict[str, object]:
        """Build multi-axis discrete feeder tier schedule, causal M3 overflow, and wake-aware R4a/R4b regimes."""
        dc = self.dcfg
        T = self.total_min
        pre_warm = 2880  # 48h pre-warm so [0, T) is strictly in stationary equilibrium
        T_ext = T + pre_warm

        # 1. Stationary semi-Markov throughput campaigns on [0, T_ext) (no direct Low <-> High cliff!)
        cur_macro = int(rng_sched.choice([1, 2, 3], p=[0.660, 0.180, 0.160]))
        ext_segments: list[tuple[int, int, int]] = []
        t = 0
        while t < T_ext:
            h_lo, h_hi = self._macro_hold_range(cur_macro)
            dur = int(rng_sched.integers(h_lo, h_hi + 1))
            end_t = min(T_ext, t + dur)
            ext_segments.append((t, end_t, cur_macro))
            t = end_t
            probs = self.MACRO_JUMP_MATRIX[cur_macro - 1]
            cur_macro = int(rng_sched.choice([1, 2, 3], p=probs))

        # 2. Populate empirical discrete feeder tiers (M1_sp, M2_sp) with intra-campaign single-feeder steps
        m1_ext = np.zeros(T_ext, dtype=np.float64)
        m2_ext = np.zeros(T_ext, dtype=np.float64)
        prev_pair: tuple[float, float] | None = None
        tier_lo, tier_hi = dc.v22_calcine_tier_hold_min_range
        stg_lo, stg_hi = dc.v22_feeder_stagger_min_range

        for s0, s1, mid in ext_segments:
            cur_pair = self._sample_band_pair(rng_sched, mid, prev_pair, prefer_single_feeder=False)
            tc = s0
            first_sub = True
            while tc < s1:
                sub_dur = int(rng_sched.integers(tier_lo, tier_hi + 1))
                te = min(s1, tc + sub_dur)
                if (s1 - te) < 95:
                    te = s1
                if not first_sub:
                    single_only = float(rng_sched.random()) < 0.76
                    cur_pair = self._sample_band_pair(rng_sched, mid, prev_pair, prefer_single_feeder=single_only)
                m1_ext[tc:te] = cur_pair[0]
                m2_ext[tc:te] = cur_pair[1]
                # Occasional +-0.4 t/h fine belt-setpoint trim inside long plateaus (matches real DCS & V3)
                if (te - tc) > 250 and float(rng_sched.random()) < 0.14:
                    ts0 = tc + int(rng_sched.integers(65, max(70, (te - tc) - 95)))
                    ts1 = min(te - 25, ts0 + int(rng_sched.integers(60, 130)))
                    if ts1 > ts0 + 30:
                        d_trim = float(rng_sched.choice([-0.4, 0.4]))
                        if float(rng_sched.random()) < 0.5:
                            if 36.8 < (cur_pair[0] + d_trim + cur_pair[1]) < 49.7 or mid != 1:
                                m1_ext[ts0:ts1] = cur_pair[0] + d_trim
                        else:
                            if 36.8 < (cur_pair[0] + cur_pair[1] + d_trim) < 49.7 or mid != 1:
                                m2_ext[ts0:ts1] = cur_pair[1] + d_trim
                prev_pair = cur_pair
                first_sub = False
                tc = te

        # 3. Enforce asynchronous single-feeder stepping: M1 and M2 NEVER jump at the same timestamp,
        #    and any single-feeder step > 6.0 t/h splits into a two-step 5 t/h staircase!
        both_chg = np.flatnonzero((np.abs(np.diff(m1_ext)) > 0.45) & (np.abs(np.diff(m2_ext)) > 0.45)) + 1
        for idx_b, k in enumerate(both_chg):
            m1_a, m1_b = float(m1_ext[k - 1]), float(m1_ext[k])
            m2_a, m2_b = float(m2_ext[k - 1]), float(m2_ext[k])
            # Measure available steady plateau after k
            k_lim = k + 1
            while k_lim < T_ext and abs(m1_ext[k_lim] - m1_b) < 1e-6 and abs(m2_ext[k_lim] - m2_b) < 1e-6:
                k_lim += 1
            avail = k_lim - k
            if avail > stg_lo + 25:
                stg = min(avail - 25, int(rng_sched.integers(stg_lo, stg_hi + 1)))
                # Choose which feeder moves first so intermediate sum bridges smoothly through nominal band
                sum_m1_first = m1_b + m2_a
                sum_m2_first = m1_a + m2_b
                m1_in_r1 = 36.8 < sum_m1_first < 49.8
                m2_in_r1 = 36.8 < sum_m2_first < 49.8
                if m1_in_r1 and not m2_in_r1:
                    delay_m2 = True
                elif m2_in_r1 and not m1_in_r1:
                    delay_m2 = False
                else:
                    delay_m2 = bool(int(rng_sched.integers(0, 2)) == 0)
                if delay_m2:
                    m2_ext[k : k + stg] = m2_a
                else:
                    m1_ext[k : k + stg] = m1_a

        for arr_f in (m1_ext, m2_ext):
            big_jumps = np.flatnonzero(np.abs(np.diff(arr_f)) > 6.1) + 1
            for k in big_jumps:
                va, vb = float(arr_f[k - 1]), float(arr_f[k])
                if abs(vb - va) <= 6.1:
                    continue
                k_lim = k + 1
                while k_lim < T_ext and abs(arr_f[k_lim] - vb) < 1e-6:
                    k_lim += 1
                if (k_lim - k) > 85:
                    stg_half = min(k_lim - 35, int(rng_sched.integers(42, 76)))
                    vmid = float(round(0.5 * (va + vb)))
                    arr_f[k : k + stg_half] = vmid

        # 4. Physical load-band classification & causal M3 capacity-overflow schedule (M1+M2 >= 50 -> M3 > 0)
        m12_ext = m1_ext + m2_ext
        thr_hi = float(dc.v22_m3_overflow_threshold_th)
        macro_ext = np.ones(T_ext, dtype=np.int32)
        macro_ext[m12_ext <= 36.5] = 2
        macro_ext[m12_ext >= thr_hi] = 3

        # Merge any short (<35m) intermediate sliver into neighboring macro band
        idx_scan = 0
        while idx_scan < T_ext:
            j_scan = idx_scan + 1
            while j_scan < T_ext and macro_ext[j_scan] == macro_ext[idx_scan]:
                j_scan += 1
            if (j_scan - idx_scan) < 35 and idx_scan > 0:
                macro_ext[idx_scan:j_scan] = macro_ext[idx_scan - 1]
            idx_scan = j_scan

        m3_ext = np.zeros(T_ext, dtype=np.float64)
        m3_h_lo, m3_h_hi = dc.v22_m3_overflow_hold_min_range
        t = 0
        while t < T_ext:
            is_hi = bool(m12_ext[t] >= thr_hi)
            seg_end = t + 1
            while seg_end < T_ext and (bool(m12_ext[seg_end] >= thr_hi) == is_hi):
                seg_end += 1

            if is_hi:
                # Stagger 3# feeder start/stop by 16-36 min relative to M1/M2 steps (zero simultaneous 2-feeder jump!)
                dur_hi = seg_end - t
                stg_in = int(rng_sched.integers(16, 36)) if (t > 0 and dur_hi > 110) else 0
                stg_out = int(rng_sched.integers(15, 32)) if (seg_end < T_ext and dur_hi > 140) else 0
                tc = t + stg_in
                te_lim = seg_end - stg_out
                while tc < te_lim:
                    hd = int(rng_sched.integers(m3_h_lo, m3_h_hi + 1))
                    te = min(te_lim, tc + hd)
                    if (te_lim - te) < 55:
                        te = te_lim
                    m12_loc = float(np.mean(m12_ext[tc:te]))
                    if m12_loc >= 53.2:
                        val_m3 = float(rng_sched.choice([10.0, 12.0], p=[0.44, 0.56]))
                    elif m12_loc >= 51.2:
                        val_m3 = float(rng_sched.choice([5.0, 7.0, 10.0, 12.0], p=[0.18, 0.34, 0.34, 0.14]))
                    else:
                        val_m3 = float(rng_sched.choice([2.0, 5.0, 7.0, 10.0], p=[0.22, 0.40, 0.26, 0.12]))
                    m3_ext[tc:te] = val_m3
                    tc = te
            else:
                tc = t
                while tc < seg_end:
                    hd = int(rng_sched.integers(140, 320))
                    te = min(seg_end, tc + hd)
                    m12_loc = float(np.mean(m12_ext[tc:te]))
                    if (
                        m12_loc >= 44.5
                        and (te - tc) >= 75
                        and float(rng_sched.random()) < float(dc.v22_m3_shoulder_prob)
                    ):
                        t_sh0 = tc + 20 if tc == t and t > 0 else tc
                        t_sh1 = te - 20 if te == seg_end and seg_end < T_ext else te
                        if t_sh1 - t_sh0 >= 55:
                            m3_ext[t_sh0:t_sh1] = float(rng_sched.choice([2.0, 5.0], p=[0.55, 0.45]))
                    tc = te
            t = seg_end

        # Slice onto [0, T) after 48h pre-warm
        m1_sp = m1_ext[pre_warm : pre_warm + T].copy()
        m2_sp = m2_ext[pre_warm : pre_warm + T].copy()
        m3_sp = m3_ext[pre_warm : pre_warm + T].copy()
        macro_arr = macro_ext[pre_warm : pre_warm + T].copy()

        boundary_guard = np.zeros(T, dtype=np.bool_)
        macro_flips = np.flatnonzero(np.diff(macro_arr) != 0) + 1
        for s0 in macro_flips:
            boundary_guard[max(0, int(s0) - 32) : min(T, int(s0) + 32)] = True

        regime_arr = macro_arr.copy()
        iso_shift_mask = np.zeros(T, dtype=np.bool_)
        iso_wake_mask = np.zeros(T, dtype=np.bool_)
        fmix_off_mask = np.zeros(T, dtype=np.bool_)
        fmix_wake_mask = np.zeros(T, dtype=np.bool_)

        # 5. Cox / Zero-Inflated Poisson R4b: Mixed-Liquor Pump-Off + 95-min Post-Restart Wake (~7.0% overall)
        wake_4b = int(dc.v22_r4b_wake_min)
        r4b_events: list[tuple[int, int, int]] = []
        if float(rng_sched.random()) >= 0.40:
            mean_gap_4b = 1140.0
            t_cur = int(rng_sched.exponential(mean_gap_4b * 0.62))
            while t_cur < T - 165:
                dur_phys = int(
                    rng_sched.integers(dc.v22_r4b_phys_hold_min_range[0], dc.v22_r4b_phys_hold_min_range[1] + 1)
                )
                for shift in (0, 45, -45, 85):
                    cs = t_cur + shift
                    ce_phys = cs + dur_phys
                    ce_wake = min(T, ce_phys + wake_4b)
                    if 20 <= cs and ce_phys <= T - 35 and (ce_wake - cs) >= 60 and not np.any(boundary_guard[cs:ce_wake]):
                        chk0, chk1 = max(0, cs - 45), min(T, ce_wake + 45)
                        if np.all(regime_arr[chk0:chk1] == macro_arr[chk0:chk1]):
                            regime_arr[cs:ce_wake] = 5
                            fmix_off_mask[cs:ce_phys] = True
                            fmix_wake_mask[ce_phys:ce_wake] = True
                            r4b_events.append((cs, ce_phys, ce_wake))
                            t_cur = ce_wake
                            break
                t_cur += 160 + int(rng_sched.exponential(mean_gap_4b))

        # 6. Cox / Zero-Inflated Poisson R4a: Iso-Total Cross-Tank Shift + 105-min Post-Return Wake (~8.0% overall)
        wake_4a = int(dc.v22_r4a_wake_min)
        r4a_tiers = np.asarray(dc.v22_r4a_tiers_th, dtype=np.float64)
        r4a_events: list[tuple[int, int, int, float, float]] = []
        if float(rng_sched.random()) >= 0.42:
            mean_elig_gap_4a = 1045.0
            elig_wait = int(rng_sched.exponential(mean_elig_gap_4a * 0.56))
            pos = 25
            while pos < T - 290:
                while pos < T - 290 and elig_wait > 0:
                    if macro_arr[pos] in (1, 2) and regime_arr[pos] == macro_arr[pos] and not boundary_guard[pos]:
                        elig_wait -= 1
                    pos += 1
                if pos >= T - 290:
                    break
                dur_phys = int(
                    rng_sched.integers(dc.v22_r4a_phys_hold_min_range[0], dc.v22_r4a_phys_hold_min_range[1] + 1)
                )
                placed = False
                for scan in range(0, 180, 15):
                    cs = pos + scan
                    ce_phys = cs + dur_phys
                    ce_wake = min(T, ce_phys + wake_4a)
                    if ce_phys > T - 40:
                        break
                    host_ok = np.all((macro_arr[cs:ce_wake] == 1) | (macro_arr[cs:ce_wake] == 2))
                    bdy_ok = not np.any(boundary_guard[cs:ce_wake])
                    chk0, chk1 = max(0, cs - 45), min(T, ce_wake + 45)
                    free_ok = np.all(regime_arr[chk0:chk1] == macro_arr[chk0:chk1])
                    m3_free = np.all(m3_sp[max(0, cs - 20) : min(T, ce_phys + 20)] == 0.0)
                    if host_ok and bdy_ok and free_ok and m3_free:
                        # Hold discrete M1/M2 tier constant across [cs, ce_phys) so iso-total transfer is exact,
                        # while continuous belt ripples stay 100% live in reset()!
                        m1_hold = float(m1_sp[cs])
                        m2_hold = float(m2_sp[cs])
                        # Pick feasible discrete dm3 tier and transfer mode (single-tank 1#->3#, 2#->3#, or split)
                        valid_modes: list[tuple[float, float]] = []
                        for cand_dm in r4a_tiers:
                            dm_v = float(cand_dm)
                            if m1_hold - dm_v >= 11.4:
                                valid_modes.append((dm_v, 1.0))
                            if m2_hold - dm_v >= 8.4:
                                valid_modes.append((dm_v, 0.0))
                            a_sp = float(rng_sched.uniform(0.52, 0.62))
                            if (m1_hold - a_sp * dm_v >= 11.4) and (m2_hold - (1.0 - a_sp) * dm_v >= 8.4):
                                valid_modes.append((dm_v, a_sp))
                        if valid_modes:
                            dm3_pick, alpha_pick = valid_modes[int(rng_sched.integers(0, len(valid_modes)))]
                            m1_sp[cs:ce_phys] = m1_hold
                            m2_sp[cs:ce_phys] = m2_hold
                            regime_arr[cs:ce_wake] = 4
                            iso_shift_mask[cs:ce_phys] = True
                            iso_wake_mask[ce_phys:ce_wake] = True
                            r4a_events.append((cs, ce_phys, ce_wake, dm3_pick, alpha_pick))
                            pos = ce_wake + 110
                            placed = True
                            break
                if not placed:
                    pos += 85
                elig_wait = int(rng_sched.exponential(mean_elig_gap_4a))

        return {
            "m1_sp": m1_sp,
            "m2_sp": m2_sp,
            "m3_sp": m3_sp,
            "macro_arr": macro_arr,
            "regime_arr": regime_arr,
            "iso_shift_mask": iso_shift_mask,
            "iso_wake_mask": iso_wake_mask,
            "fmix_off_mask": fmix_off_mask,
            "fmix_wake_mask": fmix_wake_mask,
            "r4a_events": r4a_events,
            "r4b_events": r4b_events,
        }

    def _estimate_fa_star(
        self,
        m_tot_eff_th: float,
        fsup_m3h: float,
        fmix_m3h: float,
        cf_gl: float,
        csup_gl: float,
        cmix_gl: float,
        beta_sol: float,
        f_unmeas_m3h: float = 0.0,
    ) -> float:
        pc = self.pcfg
        c_res = 0.81
        csup_nom_eff = pc.csup_nom_gl + pc.csup_fe_hydrolysis_equiv_gl
        nom_net_acid = (
            pc.fa_nom_m3h * (pc.cf_nom_gl - c_res)
            + pc.fsup_nom_m3h * (csup_nom_eff - c_res)
            + pc.fmix_nom_m3h * (pc.cmix_nom_gl - c_res)
        )
        k_acid_per_sol_zn = nom_net_acid / max(1e-6, pc.m_tot_nom_th * pc.beta_sol_nom)
        req_net = (
            k_acid_per_sol_zn * float(beta_sol) * float(m_tot_eff_th)
            - (float(csup_gl) - c_res) * float(fsup_m3h)
            - (float(cmix_gl) - c_res) * float(fmix_m3h)
            - float(f_unmeas_m3h) * (self.dcfg.cf_unmeas_gl - c_res)
        )
        return float(req_net / max(50.0, float(cf_gl) - c_res))

    def reset(self, rng: np.random.Generator) -> ExogenousSample:
        rng_sched, rng_flows, rng_prim, rng_sec = self._spawn_streams(rng)
        sched = self._build_discrete_schedule(rng_sched)

        dc = self.dcfg
        pc = self.pcfg
        T = self.total_min
        cut_min = min(max(0, T - 140), int(dc.v21_cut_head_minutes))
        horizon_min = min(T - cut_min, 7200)

        m1_sp: np.ndarray = sched["m1_sp"]  # type: ignore[assignment]
        m2_sp: np.ndarray = sched["m2_sp"]  # type: ignore[assignment]
        m3_sp: np.ndarray = sched["m3_sp"]  # type: ignore[assignment]
        macro_arr: np.ndarray = sched["macro_arr"]  # type: ignore[assignment]
        regime_arr: np.ndarray = sched["regime_arr"]  # type: ignore[assignment]
        r4a_events: list[tuple[int, int, int, float, float]] = sched["r4a_events"]  # type: ignore[assignment]
        r4b_events: list[tuple[int, int, int]] = sched["r4b_events"]  # type: ignore[assignment]

        self.macro_id_traj[:] = macro_arr
        self.regime_id_traj[:] = regime_arr
        self.iso_shift_mask[:] = sched["iso_shift_mask"]  # type: ignore[assignment]
        self.iso_wake_mask[:] = sched["iso_wake_mask"]  # type: ignore[assignment]
        self.fmix_off_mask[:] = sched["fmix_off_mask"]  # type: ignore[assignment]
        self.fmix_wake_mask[:] = sched["fmix_wake_mask"]  # type: ignore[assignment]

        # 1. Multi-Axis Asynchronous Solid & Liquid Trajectories (Stream 2: rng_flows)
        m1_base, m1_steps = self._smooth_step_array_with_ramps(m1_sp, rng_flows, dc.v22_calcine_step_ramp_min_range)
        m2_base, m2_steps = self._smooth_step_array_with_ramps(m2_sp, rng_flows, dc.v22_calcine_step_ramp_min_range)
        m3_base, m3_steps = self._smooth_step_array_with_ramps(m3_sp, rng_flows, dc.v22_calcine_step_ramp_min_range)

        # Continuous C^1 feeder belt micro-ripples (preserved live even across R4a!)
        m1_rip = smooth_second_order_drift(rng_flows, T, tau_ou_min=46.0, tau_smooth_min=15.0, sigma=0.24, bounds=(-0.55, 0.55))
        m2_rip = smooth_second_order_drift(rng_flows, T, tau_ou_min=46.0, tau_smooth_min=15.0, sigma=0.20, bounds=(-0.45, 0.45))
        m3_rip = smooth_second_order_drift(rng_flows, T, tau_ou_min=42.0, tau_smooth_min=14.0, sigma=0.10, bounds=(-0.22, 0.22))
        m1_g = m1_base + m1_rip
        m2_g = m2_base + m2_rip
        m3_g = m3_base.copy()

        # Overlay R4a iso-total cross-tank transfer WITHOUT freezing live belt ripples!
        for cs, ce_phys, _ce_wake, dm3, alpha_cut in r4a_events:
            rmp_in = int(rng_flows.integers(dc.v22_r4a_ramp_min_range[0], dc.v22_r4a_ramp_min_range[1] + 1))
            rmp_out = int(rng_flows.integers(dc.v22_r4a_ramp_min_range[0], dc.v22_r4a_ramp_min_range[1] + 1))
            dur_ev = ce_phys - cs
            env = np.ones(dur_ev, dtype=np.float64)
            ri = min(dur_ev // 2, rmp_in)
            ro = min(dur_ev // 2, rmp_out)
            if ri > 0:
                env[:ri] = _cosine_ramp(ri)
            if ro > 0:
                env[-ro:] = 1.0 - _cosine_ramp(ro)
            delta_m = dm3 * env
            m1_g[cs:ce_phys] -= alpha_cut * delta_m
            m2_g[cs:ce_phys] -= (1.0 - alpha_cut) * delta_m
            m3_g[cs:ce_phys] += delta_m

        active_m3 = m3_g > 0.45
        m3_g[active_m3] = np.maximum(0.25, m3_g[active_m3] + m3_rip[active_m3])
        m1_g = np.maximum(10.2, m1_g)
        m2_g = np.maximum(7.2, m2_g)
        m_tot_approx = m1_g + m2_g + m3_g

        # Independent asynchronous Acid Supernatant axis `Fsup` (3.0-7.3h holds, decoupled from calcine clocks!)
        fsup_base = np.zeros(T, dtype=np.float64)
        fs_lo, fs_hi = dc.v22_fsup_async_bounds_m3h
        fsh_lo, fsh_hi = dc.v22_fsup_async_hold_min_range
        fsup_steps: list[int] = []
        tl = 0
        first_fs = int(rng_flows.integers(45, 260))
        cur_fs = float(
            np.clip(
                292.0 + dc.v22_fsup_load_coupling * (float(np.mean(m_tot_approx[:first_fs])) - 43.0) + rng_flows.normal(0.0, 22.0),
                fs_lo + 6.0,
                fs_hi - 6.0,
            )
        )
        fsup_base[: min(T, first_fs)] = cur_fs
        tl = min(T, first_fs)
        while tl < T:
            hd_fs = int(rng_flows.integers(fsh_lo, fsh_hi + 1))
            te_fs = min(T, tl + hd_fs)
            m_loc = float(np.mean(m_tot_approx[tl:te_fs]))
            center_fs = 292.0 + dc.v22_fsup_load_coupling * (m_loc - 43.0)
            nxt_fs = float(np.clip(rng_flows.normal(center_fs, 28.0), fs_lo, fs_hi))
            if abs(nxt_fs - cur_fs) >= 28.0:
                fsup_steps.append(tl)
            rmp_fs = min(te_fs - tl, int(rng_flows.integers(10, 19)))
            if rmp_fs > 1:
                fsup_base[tl : tl + rmp_fs] = cur_fs + _cosine_ramp(rmp_fs) * (nxt_fs - cur_fs)
                if tl + rmp_fs < te_fs:
                    fsup_base[tl + rmp_fs : te_fs] = nxt_fs
            else:
                fsup_base[tl:te_fs] = nxt_fs
            cur_fs = nxt_fs
            tl = te_fs

        # Independent asynchronous Mixed-Liquor axis `Fmix` (2.8-6.8h holds, decoupled from calcine & Fsup clocks!)
        fmix_base = np.zeros(T, dtype=np.float64)
        fm_lo, fm_hi = dc.v22_fmix_async_bounds_m3h
        fmh_lo, fmh_hi = dc.v22_fmix_async_hold_min_range
        tl = 0
        first_fm = int(rng_flows.integers(35, 235))
        cur_fm = float(np.clip(rng_flows.normal(136.0, 25.0), fm_lo + 5.0, fm_hi - 5.0))
        fmix_base[: min(T, first_fm)] = cur_fm
        tl = min(T, first_fm)
        while tl < T:
            hd_fm = int(rng_flows.integers(fmh_lo, fmh_hi + 1))
            te_fm = min(T, tl + hd_fm)
            nxt_fm = float(np.clip(rng_flows.normal(136.0, 30.0), fm_lo, fm_hi))
            rmp_fm = min(te_fm - tl, int(rng_flows.integers(10, 19)))
            if rmp_fm > 1:
                fmix_base[tl : tl + rmp_fm] = cur_fm + _cosine_ramp(rmp_fm) * (nxt_fm - cur_fm)
                if tl + rmp_fm < te_fm:
                    fmix_base[tl + rmp_fm : te_fm] = nxt_fm
            else:
                fmix_base[tl:te_fm] = nxt_fm
            cur_fm = nxt_fm
            tl = te_fm

        fsup_rip = smooth_second_order_drift(rng_flows, T, tau_ou_min=45.0, tau_smooth_min=15.0, sigma=2.6, bounds=(-5.2, 5.2))
        fmix_rip = smooth_second_order_drift(rng_flows, T, tau_ou_min=45.0, tau_smooth_min=15.0, sigma=2.0, bounds=(-4.0, 4.0))
        fsup_g = np.clip(fsup_base + fsup_rip, 195.0, 398.0)
        fmix_g = np.clip(fmix_base + fmix_rip, 68.0, 205.0)

        # Embed physical R4b Mixed-Liquor Pump-Off (`Fmix -> 0` over 3-6m; lagged asynchronous tank-level Fsup trim)
        for cs, ce_phys, _ce_wake in r4b_events:
            rmp_dn = int(rng_flows.integers(dc.v22_r4b_ramp_min_range[0], dc.v22_r4b_ramp_min_range[1] + 1))
            rmp_up = int(rng_flows.integers(dc.v22_r4b_ramp_min_range[0], dc.v22_r4b_ramp_min_range[1] + 1))
            dur_ev = ce_phys - cs
            env = np.ones(dur_ev, dtype=np.float64)
            ri = min(dur_ev // 2, rmp_dn)
            ro = min(dur_ev // 2, rmp_up)
            if ri > 0:
                env[:ri] = _cosine_ramp(ri)
            if ro > 0:
                env[-ro:] = 1.0 - _cosine_ramp(ro)
            fmix_g[cs:ce_phys] = (1.0 - env) * fmix_g[cs:ce_phys]

            # Lagged downstream level compensation on Fsup (10-24m after pump-off, only if Fsup has headroom)
            lag_fs = int(rng_flows.integers(10, 25))
            cs_fs = min(T - 15, cs + lag_fs)
            ce_fs = min(T, ce_phys + int(rng_flows.integers(8, 22)))
            if ce_fs - cs_fs >= 24 and float(np.mean(fsup_g[cs_fs:ce_fs])) < 342.0:
                d_fs_comp = float(rng_flows.uniform(22.0, 48.0))
                dur_fc = ce_fs - cs_fs
                env_fc = np.ones(dur_fc, dtype=np.float64)
                r_fc = min(dur_fc // 2, int(rng_flows.integers(10, 18)))
                if r_fc > 0:
                    env_fc[:r_fc] = _cosine_ramp(r_fc)
                    env_fc[-r_fc:] = 1.0 - _cosine_ramp(r_fc)
                fsup_g[cs_fs:ce_fs] = np.clip(fsup_g[cs_fs:ce_fs] + d_fs_comp * env_fc, 195.0, 398.0)
                if d_fs_comp >= 28.0:
                    fsup_steps.append(cs_fs)

        self._m1_traj[:] = m1_g
        self._m2_traj[:] = m2_g
        self._m3_traj[:] = m3_g
        self._m_tot_traj[:] = m1_g + m2_g + m3_g
        self._fsup_traj[:] = fsup_g
        self._fmix_traj[:] = fmix_g

        # 2. Primary Latent Batches: V2.5 7-Cluster Multi-Dim OR V2.2 Independent Cf & beta_sol
        csup_sw: list[int] = []
        self.guardrail_trigger_pct = 0.0
        if bool(getattr(dc, "enable_v25_latent_clusters", False)):
            kappa = float(getattr(dc, "v25_latent_scale", 1.0))
            cluster_probs = np.array([0.24, 0.16, 0.16, 0.12, 0.12, 0.10, 0.10], dtype=np.float64)
            # (Cf_gl, beta_sol, Csup_gl) anchor centers:
            #   C0: Nominal; C1/C2: Mod Acid-Rich/Deficient; C3/C4: Boundary High/Low-Acid;
            #   C5/C6: Orthogonal High-Csup+Low-Cf vs Low-Csup+High-Cf (nominal dFa* ~ 0, opposite Fsup response)
            anchors = (
                (170.0, 0.910, 25.0),
                (170.0 + 10.0 * kappa, 0.910 - 0.012 * kappa, 25.0 + 4.5 * kappa),
                (170.0 - 10.0 * kappa, 0.910 + 0.012 * kappa, 25.0 - 4.5 * kappa),
                (170.0 + 20.0 * kappa, 0.910 - 0.030 * kappa, 25.0 + 9.0 * kappa),
                (170.0 - 20.0 * kappa, 0.910 + 0.025 * kappa, 25.0 - 8.5 * kappa),
                (152.0, 0.920, 35.0),
                (190.0, 0.900, 15.0),
            )
            jit_scale = min(1.0, max(0.35, kappa))
            h_lo, h_hi = dc.v25_cluster_hold_min_range
            r_lo, r_hi = dc.v25_cluster_ramp_min_range

            cf_base = np.zeros(T, dtype=np.float64)
            beta_base = np.zeros(T, dtype=np.float64)
            csup_b = np.zeros(T, dtype=np.float64)
            cid_arr = np.zeros(T, dtype=np.int32)
            sw_list: list[int] = []

            def _sample_cluster_point(cid_i: int) -> tuple[float, float, float]:
                c0, b0, s0 = anchors[cid_i]
                cf_v = float(np.clip(c0 + rng_prim.uniform(-2.5, 2.5) * jit_scale, *dc.v25_cf_bounds_gl))
                be_v = float(np.clip(b0 + rng_prim.uniform(-0.004, 0.004) * jit_scale, *dc.v25_beta_bounds))
                su_v = float(np.clip(s0 + rng_prim.uniform(-1.5, 1.5) * jit_scale, *dc.v25_csup_bounds_gl))
                return cf_v, be_v, su_v

            cur_cid = int(rng_prim.choice(7, p=cluster_probs))
            cur_cf, cur_be, cur_su = _sample_cluster_point(cur_cid)
            t_cur = 0
            # Start first dwell aligned after cut-head phase variability
            first_hold = int(rng_prim.integers(max(90, h_lo // 2), h_hi + 1))
            t_end = min(T, first_hold)
            cf_base[t_cur:t_end] = cur_cf
            beta_base[t_cur:t_end] = cur_be
            csup_b[t_cur:t_end] = cur_su
            cid_arr[t_cur:t_end] = cur_cid
            t_cur = t_end

            while t_cur < T:
                p_next = cluster_probs.copy()
                p_next[cur_cid] = 0.0
                p_next /= float(np.sum(p_next))
                nxt_cid = int(rng_prim.choice(7, p=p_next))
                nxt_cf, nxt_be, nxt_su = _sample_cluster_point(nxt_cid)
                hold_m = int(rng_prim.integers(h_lo, h_hi + 1))
                t_end = min(T, t_cur + hold_m)
                rmp = min(t_end - t_cur, int(rng_prim.integers(r_lo, r_hi + 1)))
                sw_list.append(t_cur)
                if rmp > 1:
                    w_r = _cosine_ramp(rmp)
                    cf_base[t_cur : t_cur + rmp] = cur_cf + w_r * (nxt_cf - cur_cf)
                    beta_base[t_cur : t_cur + rmp] = cur_be + w_r * (nxt_be - cur_be)
                    csup_b[t_cur : t_cur + rmp] = cur_su + w_r * (nxt_su - cur_su)
                    if t_cur + rmp < t_end:
                        cf_base[t_cur + rmp : t_end] = nxt_cf
                        beta_base[t_cur + rmp : t_end] = nxt_be
                        csup_b[t_cur + rmp : t_end] = nxt_su
                else:
                    cf_base[t_cur:t_end] = nxt_cf
                    beta_base[t_cur:t_end] = nxt_be
                    csup_b[t_cur:t_end] = nxt_su
                cid_arr[t_cur:t_end] = nxt_cid
                cur_cid, cur_cf, cur_be, cur_su = nxt_cid, nxt_cf, nxt_be, nxt_su
                t_cur = t_end

            cf_rip = smooth_second_order_drift(
                rng_prim, T, tau_ou_min=95.0, tau_smooth_min=24.0, sigma=1.30 * jit_scale, bounds=(-2.5, 2.5)
            )
            beta_rip = smooth_second_order_drift(
                rng_prim, T, tau_ou_min=105.0, tau_smooth_min=26.0, sigma=0.0020 * jit_scale, bounds=(-0.004, 0.004)
            )
            csup_rip = smooth_second_order_drift(
                rng_prim, T, tau_ou_min=95.0, tau_smooth_min=24.0, sigma=0.80 * jit_scale, bounds=(-1.5, 1.5)
            )
            self._cf_traj[:] = np.clip(cf_base + cf_rip, *dc.v25_cf_bounds_gl)
            self._beta_traj[:] = np.clip(beta_base + beta_rip, *dc.v25_beta_bounds)
            self._csup_traj[:] = np.clip(csup_b + csup_rip, *dc.v25_csup_bounds_gl)
            self.latent_cluster_id_traj[:] = cid_arr

            cf_sw = list(sw_list)
            beta_sw = list(sw_list)
            csup_sw = list(sw_list)
            all_sw = sorted(set(sw_list))
            mins_since = np.full(T, 9999, dtype=np.int32)
            last_sw = -9999
            sw_ptr = 0
            for k in range(T):
                while sw_ptr < len(all_sw) and all_sw[sw_ptr] <= k:
                    last_sw = all_sw[sw_ptr]
                    sw_ptr += 1
                if last_sw >= 0:
                    mins_since[k] = k - last_sw
            self.mins_since_switch_traj[:] = mins_since

            # Secondary drifts (Csup already driven by latent clusters above)
            if dc.enable_secondary_disturbances:
                cmix_w = smooth_second_order_drift(rng_sec, T, tau_ou_min=200.0, tau_smooth_min=45.0, sigma=0.42, bounds=(-1.0, 1.0))
                self._cmix_traj[:] = np.clip(pc.cmix_nom_gl + cmix_w, *dc.v22_sec_cmix_bounds_gl)
                temp_w = smooth_second_order_drift(rng_sec, T, tau_ou_min=240.0, tau_smooth_min=50.0, sigma=1.05, bounds=(-2.5, 2.5))
                self._temp_traj[:] = np.clip(pc.temp_nom_c + temp_w, *dc.v22_sec_temp_bounds_c)
                unm_b, _ = _generate_batch_channel_with_switches(
                    rng_sec, T, dc.v22_sec_unmeas_bounds_m3h, (480, 1080), (20, 45)
                )
                self._unmeas_traj[:] = np.clip(unm_b, *dc.v22_sec_unmeas_bounds_m3h)
                th_b, _ = _generate_batch_channel_with_switches(
                    rng_sec, T, dc.v22_sec_theta_fast_bounds, (720, 1560), (25, 45)
                )
                ms_b, _ = _generate_batch_channel_with_switches(
                    rng_sec, T, dc.v22_sec_mult_slow_bounds, (720, 1560), (25, 45)
                )
                # Mild passivation coupling in boundary high-acid/low-activity C3
                c3_mask = (cid_arr == 3).astype(np.float64)
                self._theta_traj[:] = np.clip(th_b - 0.03 * jit_scale * c3_mask, 0.62, 0.78)
                self._mslow_traj[:] = np.clip(ms_b - 0.05 * jit_scale * c3_mask, 0.84, 1.12)
                self._mfast_traj.fill(1.0)
                self._fe3_traj[:] = np.clip(
                    pc.fe3_sup_gl + 0.08 * (self._csup_traj - pc.csup_nom_gl),
                    1.40,
                    3.60,
                )
            else:
                self._cmix_traj.fill(pc.cmix_nom_gl)
                self._temp_traj.fill(pc.temp_nom_c)
                self._unmeas_traj.fill(0.0)
                self._theta_traj.fill(pc.theta_fast_zno)
                self._mslow_traj.fill(1.0)
                self._mfast_traj.fill(1.0)
                self._fe3_traj.fill(pc.fe3_sup_gl)

            # Feasibility guardrail check (pull gently toward nominal ONLY if extreme load+latent hits valve bounds)
            c_res = 0.81
            csup_nom_eff = pc.csup_nom_gl + pc.csup_fe_hydrolysis_equiv_gl
            nom_net_acid = (
                pc.fa_nom_m3h * (pc.cf_nom_gl - c_res)
                + pc.fsup_nom_m3h * (csup_nom_eff - c_res)
                + pc.fmix_nom_m3h * (pc.cmix_nom_gl - c_res)
            )
            k_zn = nom_net_acid / max(1e-6, pc.m_tot_nom_th * pc.beta_sol_nom)
            mt_eff = self._m1_traj + self._m2_traj + 0.86 * self._m3_traj
            fa_lo_lim = np.maximum(pc.fa1_bounds_m3h[0] + 8.0, 1.90 * self._m1_traj + 8.0)
            fa_hi_lim = np.full(T, pc.fa_max_m3h - 15.0, dtype=np.float64)
            trig_mask = np.zeros(T, dtype=np.bool_)
            for _it in range(6):
                req_net = (
                    k_zn * self._beta_traj * mt_eff
                    - (self._csup_traj - c_res) * self._fsup_traj
                    - (self._cmix_traj - c_res) * self._fmix_traj
                    - self._unmeas_traj * (dc.cf_unmeas_gl - c_res)
                )
                fa_s = req_net / np.maximum(50.0, self._cf_traj - c_res)
                bad = (fa_s < fa_lo_lim) | (fa_s > fa_hi_lim)
                if not np.any(bad):
                    break
                trig_mask |= bad
                self._cf_traj[bad] = 0.75 * self._cf_traj[bad] + 0.25 * pc.cf_nom_gl
                self._beta_traj[bad] = 0.75 * self._beta_traj[bad] + 0.25 * pc.beta_sol_nom
                self._csup_traj[bad] = 0.75 * self._csup_traj[bad] + 0.25 * pc.csup_nom_gl
            self.guardrail_trigger_pct = float(100.0 * np.mean(trig_mask[cut_min : cut_min + horizon_min]))
        else:
            cf_base, cf_sw = _generate_batch_channel_with_switches(
                rng_prim,
                T,
                dc.v22_cf_bounds_gl,
                dc.v22_primary_batch_hold_min_range,
                dc.v22_primary_batch_ramp_min_range,
            )
            beta_base, beta_sw = _generate_batch_channel_with_switches(
                rng_prim,
                T,
                dc.v22_beta_bounds,
                dc.v22_primary_batch_hold_min_range,
                dc.v22_primary_batch_ramp_min_range,
            )
            cf_rip = smooth_second_order_drift(
                rng_prim,
                T,
                tau_ou_min=110.0,
                tau_smooth_min=32.0,
                sigma=1.35,
                bounds=(-dc.v22_cf_ripple_gl, dc.v22_cf_ripple_gl),
            )
            beta_rip = smooth_second_order_drift(
                rng_prim,
                T,
                tau_ou_min=120.0,
                tau_smooth_min=35.0,
                sigma=0.0022,
                bounds=(-dc.v22_beta_ripple, dc.v22_beta_ripple),
            )
            self._cf_traj[:] = np.clip(cf_base + cf_rip, *dc.v22_cf_bounds_gl)
            self._beta_traj[:] = np.clip(beta_base + beta_rip, *dc.v22_beta_bounds)
            self.latent_cluster_id_traj.fill(0)

            all_sw = sorted(set(cf_sw) | set(beta_sw))
            mins_since = np.full(T, 9999, dtype=np.int32)
            last_sw = -9999
            sw_ptr = 0
            for k in range(T):
                while sw_ptr < len(all_sw) and all_sw[sw_ptr] <= k:
                    last_sw = all_sw[sw_ptr]
                    sw_ptr += 1
                if last_sw >= 0:
                    mins_since[k] = k - last_sw
            self.mins_since_switch_traj[:] = mins_since

            # 3. Secondary Disturbances (Stream 4: rng_sec — controlled cleanly by enable_secondary_disturbances)
            if dc.enable_secondary_disturbances:
                csup_b, csup_sw = _generate_batch_channel_with_switches(
                    rng_sec, T, dc.v22_sec_csup_bounds_gl, (540, 1200), (20, 40)
                )
                csup_w = smooth_second_order_drift(rng_sec, T, tau_ou_min=180.0, tau_smooth_min=40.0, sigma=0.85, bounds=(-1.8, 1.8))
                self._csup_traj[:] = np.clip(csup_b + csup_w, *dc.v22_sec_csup_bounds_gl)

                cmix_w = smooth_second_order_drift(rng_sec, T, tau_ou_min=200.0, tau_smooth_min=45.0, sigma=0.42, bounds=(-1.0, 1.0))
                self._cmix_traj[:] = np.clip(pc.cmix_nom_gl + cmix_w, *dc.v22_sec_cmix_bounds_gl)

                temp_w = smooth_second_order_drift(rng_sec, T, tau_ou_min=240.0, tau_smooth_min=50.0, sigma=1.05, bounds=(-2.5, 2.5))
                self._temp_traj[:] = np.clip(pc.temp_nom_c + temp_w, *dc.v22_sec_temp_bounds_c)

                unm_b, _ = _generate_batch_channel_with_switches(
                    rng_sec, T, dc.v22_sec_unmeas_bounds_m3h, (480, 1080), (20, 45)
                )
                self._unmeas_traj[:] = np.clip(unm_b, *dc.v22_sec_unmeas_bounds_m3h)

                th_b, _ = _generate_batch_channel_with_switches(
                    rng_sec, T, dc.v22_sec_theta_fast_bounds, (720, 1560), (25, 45)
                )
                ms_b, _ = _generate_batch_channel_with_switches(
                    rng_sec, T, dc.v22_sec_mult_slow_bounds, (720, 1560), (25, 45)
                )
                self._theta_traj[:] = np.clip(th_b, *dc.v22_sec_theta_fast_bounds)
                self._mslow_traj[:] = np.clip(ms_b, *dc.v22_sec_mult_slow_bounds)
                self._mfast_traj.fill(1.0)
                self._fe3_traj[:] = np.clip(
                    pc.fe3_sup_gl + 0.10 * (self._csup_traj - pc.csup_nom_gl),
                    1.50,
                    3.40,
                )
            else:
                self._csup_traj.fill(pc.csup_nom_gl)
                self._cmix_traj.fill(pc.cmix_nom_gl)
                self._temp_traj.fill(pc.temp_nom_c)
                self._unmeas_traj.fill(0.0)
                self._theta_traj.fill(pc.theta_fast_zno)
                self._mslow_traj.fill(1.0)
                self._mfast_traj.fill(1.0)
                self._fe3_traj.fill(pc.fe3_sup_gl)

        # Compute exact continuous stoichiometric acid-demand bias `delta_fa_star_traj` (m3/h)
        c_res_d = 0.81
        csup_nom_eff_d = pc.csup_nom_gl + pc.csup_fe_hydrolysis_equiv_gl
        nom_net_d = (
            pc.fa_nom_m3h * (pc.cf_nom_gl - c_res_d)
            + pc.fsup_nom_m3h * (csup_nom_eff_d - c_res_d)
            + pc.fmix_nom_m3h * (pc.cmix_nom_gl - c_res_d)
        )
        k_zn_d = nom_net_d / max(1e-6, pc.m_tot_nom_th * pc.beta_sol_nom)
        mt_eff_d = self._m1_traj + self._m2_traj + 0.86 * self._m3_traj
        req_true_d = (
            k_zn_d * self._beta_traj * mt_eff_d
            - (self._csup_traj - c_res_d) * self._fsup_traj
            - (self._cmix_traj - c_res_d) * self._fmix_traj
            - self._unmeas_traj * (dc.cf_unmeas_gl - c_res_d)
        )
        req_nom_d = (
            k_zn_d * pc.beta_sol_nom * mt_eff_d
            - (csup_nom_eff_d - c_res_d) * self._fsup_traj
            - (pc.cmix_nom_gl - c_res_d) * self._fmix_traj
        )
        fa_star_true_d = req_true_d / np.maximum(50.0, self._cf_traj - c_res_d)
        fa_star_nom_d = req_nom_d / max(50.0, pc.cf_nom_gl - c_res_d)
        self.delta_fa_star_traj[:] = fa_star_true_d - fa_star_nom_d

        self._aacid_traj.fill(pc.alpha_acid_nom)

        # 4. 4-Bit Hydraulic Settling-Wake Bitmask (`regime_flag_traj`)
        #    bit 0 (1): high_load_level (M1_sp + M2_sp >= 50 t/h)
        #    bit 1 (2): iso_shift_and_wake ([cs, ce_phys + 105m])
        #    bit 2 (4): hidden_comp_transient (Cf +115m, beta_sol / Csup +105m)
        #    bit 3 (8): feed_step_transient (M1/M2/M3 tier step +95m, Fsup >=28 jump +95m, Fmix stop/restart +95m)
        rflags = np.zeros(T, dtype=np.int32)
        rflags[(m1_sp + m2_sp) >= float(dc.v22_m3_overflow_threshold_th)] |= 1
        rflags[self.iso_shift_mask | self.iso_wake_mask] |= 2

        w_cf = int(dc.v22_hidden_cf_wake_min)
        w_comp = int(dc.v22_hidden_comp_wake_min)
        w_feed = int(dc.v22_feed_step_wake_min)
        for sw in cf_sw:
            k0 = max(1, int(sw))
            k1 = min(T - 1, k0 + 45)
            if abs(float(cf_base[k1]) - float(cf_base[k0 - 1])) >= 6.5:
                rflags[k0 : min(T, k0 + w_cf)] |= 4
        for sw in beta_sw:
            k0 = max(1, int(sw))
            k1 = min(T - 1, k0 + 45)
            if abs(float(beta_base[k1]) - float(beta_base[k0 - 1])) >= 0.015:
                rflags[k0 : min(T, k0 + w_comp)] |= 4
        for sw in csup_sw:
            k0 = max(1, int(sw))
            k1 = min(T - 1, k0 + 42)
            if abs(float(self._csup_traj[k1]) - float(self._csup_traj[k0 - 1])) >= 2.0:
                rflags[k0 : min(T, k0 + w_comp)] |= 4

        for k_st in (*m1_steps, *m2_steps, *m3_steps, *fsup_steps):
            rflags[int(k_st) : min(T, int(k_st) + w_feed)] |= 8
        for cs, ce_phys, _ce_wake in r4b_events:
            rflags[int(cs) : min(T, int(cs) + w_feed)] |= 8
            rflags[int(ce_phys) : min(T, int(ce_phys) + w_feed)] |= 8
        for cs, ce_phys, _ce_wake, _dm3, _ac in r4a_events:
            rflags[int(cs) : min(T, int(cs) + w_feed)] |= 8
            rflags[int(ce_phys) : min(T, int(ce_phys) + w_feed)] |= 8
        self.regime_flag_traj[:] = rflags

        # Descriptive summary over kept 120h window
        reg_kept = regime_arr[cut_min : cut_min + horizon_min]
        present = sorted(int(x) for x in np.unique(reg_kept))
        r1_share_w = float(np.mean(reg_kept == 1)) if len(reg_kept) > 0 else 1.0
        if (2 not in present) and (3 not in present) and (len(present) <= 2 or r1_share_w >= 0.85):
            self.week_archetype = "calm"
        elif len(present) == 5:
            self.week_archetype = "all_regime"
        else:
            self.week_archetype = "partial"
        reg_names = "+".join(REGIME_ID_TO_NAME[r] for r in present)
        m_post = self._m_tot_traj[cut_min : cut_min + horizon_min]
        self.week_profile_desc = (
            f"周形态={self.week_archetype}({reg_names}) | 总矿均值{m_post.mean():.1f}t/h [{m_post.min():.1f}~{m_post.max():.1f}]"
        )

        # Anchor t=0 steady-state estimate for ZhuyeNeutralLeachEnv.reset
        mt0_eff = float(self._m1_traj[0] + self._m2_traj[0] + 0.86 * self._m3_traj[0])
        fa0_est = self._estimate_fa_star(
            mt0_eff,
            float(self._fsup_traj[0]),
            float(self._fmix_traj[0]),
            float(self._cf_traj[0]),
            float(self._csup_traj[0]),
            float(self._cmix_traj[0]),
            float(self._beta_traj[0]),
            float(self._unmeas_traj[0]),
        )
        self.initial_fa_est_m3h = float(np.clip(fa0_est, pc.fa_min_m3h, pc.fa_max_m3h))
        self._t_min = 0
        return self._sample_at(0)

    def _sample_at(self, idx: int) -> ExogenousSample:
        k = max(0, min(self.total_min - 1, int(idx)))
        m1 = float(self._m1_traj[k])
        m2 = float(self._m2_traj[k])
        m3 = float(self._m3_traj[k])
        mt = m1 + m2 + m3
        return ExogenousSample(
            m_tot_th=mt,
            m1_true_th=m1,
            m2_true_th=m2,
            m3_true_th=m3,
            fsup_true_m3h=float(self._fsup_traj[k]),
            fmix_true_m3h=float(self._fmix_traj[k]),
            alpha_acid_true=float(self._aacid_traj[k]),
            alpha_calc_true=m1 / max(mt, 1e-6),
            cf_true_gl=float(self._cf_traj[k]),
            csup_true_gl=float(self._csup_traj[k]),
            cmix_true_gl=float(self._cmix_traj[k]),
            beta_sol_true=float(self._beta_traj[k]),
            temp_true_c=float(self._temp_traj[k]),
            enable_belt_drift=bool(self.dcfg.enable_secondary_disturbances),
            theta_fast_true=float(self._theta_traj[k]),
            mult_fast_true=float(self._mfast_traj[k]),
            mult_slow_true=float(self._mslow_traj[k]),
            f_unmeas_true_m3h=float(self._unmeas_traj[k]),
            fe3_sup_true_gl=float(self._fe3_traj[k]),
            regime_id=int(self.regime_id_traj[k]),
            macro_regime_id=int(self.macro_id_traj[k]),
            mins_since_hidden_switch=int(self.mins_since_switch_traj[k]),
            regime_flag=int(self.regime_flag_traj[k]),
            iso_wake_active=bool(self.iso_wake_mask[k]),
            fmix_off_active=bool(self.fmix_off_mask[k]),
            fmix_wake_active=bool(self.fmix_wake_mask[k]),
            latent_cluster_id=int(self.latent_cluster_id_traj[k]),
            delta_fa_star_m3h=float(self.delta_fa_star_traj[k]),
        )

    def step(self, rng: np.random.Generator) -> ExogenousSample:
        del rng
        self._t_min = min(self.total_min - 1, self._t_min + 1)
        return self._sample_at(self._t_min)


def preview_schedule(
    seed: int,
    *,
    plant_cfg: PlantConfig | None = None,
    dist_cfg: DisturbanceConfig | None = None,
    cut_head_minutes: int = 240,
    kept_minutes: int = 7200,
) -> dict[str, object]:
    """Pure exogenous regime schedule preview (ZERO ODE / controller execution).

    Matches `ZhuyeNeutralLeachEnv.reset(seed)` RNG spawning bit-for-bit so `seed_manifest.py`
    selects stratified weeks strictly from exogenous regime dwell minutes and block counts.
    """
    pc = plant_cfg or PlantConfig(m_tot_nom_th=41.0, fa_nom_m3h=132.8, alpha_acid_nom=0.72, fsup_nom_m3h=285.0, fmix_nom_m3h=135.0)
    dc = dist_cfg or DisturbanceConfig(enable_v22_regime_week=True)
    total_minutes = int(cut_head_minutes) + int(kept_minutes) + 35

    s_exo = np.random.SeedSequence(int(seed)).spawn(4)[1]
    rng_exo = np.random.default_rng(s_exo)
    gen = RegimeWeekGenerator(pc, dc, total_minutes=total_minutes)
    rng_sched, _, _, _ = gen._spawn_streams(rng_exo)
    sched = gen._build_discrete_schedule(rng_sched)
    reg_full: np.ndarray = sched["regime_arr"]  # type: ignore[assignment]
    reg_kept = reg_full[cut_head_minutes : cut_head_minutes + kept_minutes].copy()

    # Minute counts and contiguous block counts (>= 30 min) per regime over the kept 120h window
    minutes_by_id = {rid: int(np.sum(reg_kept == rid)) for rid in (1, 2, 3, 4, 5)}
    blocks_by_id = {rid: 0 for rid in (1, 2, 3, 4, 5)}
    if len(reg_kept) > 0:
        i = 0
        n = len(reg_kept)
        while i < n:
            j = i + 1
            while j < n and reg_kept[j] == reg_kept[i]:
                j += 1
            if (j - i) >= 30:
                blocks_by_id[int(reg_kept[i])] += 1
            i = j

    present = sorted(rid for rid, cnt in minutes_by_id.items() if cnt > 0)
    r1_share_w = minutes_by_id[1] / float(max(1, kept_minutes))
    if (2 not in present) and (3 not in present) and (len(present) <= 2 or r1_share_w >= 0.85):
        archetype = "calm"
    elif len(present) == 5:
        archetype = "all_regime"
    else:
        archetype = "partial"

    return {
        "seed": int(seed),
        "kept_minutes": int(kept_minutes),
        "minutes_by_id": minutes_by_id,
        "shares_by_id": {rid: minutes_by_id[rid] / float(max(1, kept_minutes)) for rid in (1, 2, 3, 4, 5)},
        "blocks_by_id": blocks_by_id,
        "present_regimes": [REGIME_ID_TO_NAME[r] for r in present],
        "n_distinct_regimes": len(present),
        "archetype": archetype,
        "regime_id_kept": reg_kept,
    }
