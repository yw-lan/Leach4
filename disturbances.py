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

        # Orthogonal child RNG streams for paired Common Random Numbers (CRN) across M1->M6 ablations
        self._r_load = np.random.default_rng(0)
        self._r_acid = np.random.default_rng(1)
        self._r_grade = np.random.default_rng(2)
        self._r_mineral = np.random.default_rng(3)
        self._r_unmeas = np.random.default_rng(4)
        self._r_fe = np.random.default_rng(5)

    def reset(self, rng: np.random.Generator) -> ExogenousSample:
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
