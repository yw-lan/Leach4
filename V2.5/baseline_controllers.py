"""Four baseline control methods for the Zhuzhou Smelter 3-tank neutral leaching benchmark.

All controllers strictly obey the zero-leakage 7-channel 1-min DCS boundary (`obs`):
    1. ManualOperatorController   : Periodic human inspection (~18 min), coarse deadband & quantized steps.
    2. NaivePIDController         : Textbook parallel PID on pH3_meas (windup & dual-path lag oscillation).
    3. IndustrialPIDController    : Pure-feedback DCS-PID with EMA derivative filter, conditional anti-windup,
                                    patent CN110764545B asymmetric "慢加快减" slew limit, and over-acid interlock.
    4. FeedforwardPIDController   : 7-signal dual-path residence-aligned stoichiometric feedforward +
                                    Industrial DCS-PID feedback trim (supports operator style profiles).

Phase-2 Multi-Rate Extension (V3.1):
    - Decomposes continuous 1-min signal filtering (`observe_minute(obs_1min)`) from discrete-time
      supervisory setpoint calculation (`decide(obs_1min, dt_min)`).
    - Supports `bumpless_init(fa_cmd0, obs_1min, warmup_obs_1min_seq)` for seamless t = 0 handover.
    - `act(obs)` is preserved as `observe_minute(obs) + decide(obs, dt_min=1)` with 100% step-by-step
      backward compatibility with Phase-1 trajectories.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np

from config import LeachBenchmarkConfig
from disturbances import smooth_second_order_drift
from leach_plant import IDX_C_H_TOT, M_H2SO4, PlantStepInputs, ZhuyeThreeTankPlant

# V3.1 3-tuple style profiles: (style_target_ph, ff_scale, fb_gain_scale)
STYLE_PROFILES: dict[str, tuple[float, float, float]] = {
    "conservative": (3.34, 0.965, 0.78),
    "medium": (3.25, 1.000, 1.00),
    "aggressive": (3.16, 1.035, 1.28),
}


def _nominal_ff_coefficients(cfg: LeachBenchmarkConfig) -> tuple[float, float, float]:
    """Compute commissioning-time fixed stoichiometric ratios (using ONLY nominal design constants).

    Returns (gamma_m, k_sup, k_mix) such that at nominal steady state:
        Fa_nom == gamma_m * M_tot_nom - k_sup * Fsup_nom - k_mix * Fmix_nom
    """
    p = cfg.plant
    c_res_gl = 0.81  # Nominal ~0.81 g/L free H2SO4 equivalent at pH 3.25
    net_cf = max(50.0, p.cf_nom_gl - c_res_gl)
    csup_eff_gl = p.csup_nom_gl + p.csup_fe_hydrolysis_equiv_gl
    k_sup = (csup_eff_gl - c_res_gl) / net_cf
    k_mix = (p.cmix_nom_gl - c_res_gl) / net_cf
    fa_eq_nom = p.fa_nom_m3h + k_sup * p.fsup_nom_m3h + k_mix * p.fmix_nom_m3h
    gamma_m = fa_eq_nom / p.m_tot_nom_th
    return gamma_m, k_sup, k_mix


class ManualOperatorController:
    """Simulates human DCS shift operators: ~18-min trend checks, empirical ratio card, quantized trims."""

    def __init__(
        self,
        cfg: LeachBenchmarkConfig,
        *,
        target_bias_ph: float = 0.0,
        ff_scale_override: float = 1.0,
    ):
        self.cfg = cfg
        self.target_bias_ph = float(target_bias_ph)
        self.ff_scale_override = float(ff_scale_override)
        self.gamma_m, self.k_sup, self.k_mix = _nominal_ff_coefficients(cfg)
        self.rng = np.random.default_rng(0)
        self._fa_hold = cfg.plant.fa_nom_m3h
        self._fb_bias_m3h = 0.0
        self._minutes_until_check = 1
        self._elapsed_since_check = 0
        self.last_interlocked = False

    def reset(self, *, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))
        self._fa_hold = self.cfg.plant.fa_nom_m3h
        self._fb_bias_m3h = 0.0
        self._minutes_until_check = int(self.rng.integers(4, 11))
        self._elapsed_since_check = 0
        self.last_interlocked = False

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        """No internal 1-min filter state needed; CausalLeachHistorian maintains 10m/15m features."""
        del obs_1min

    def _rough_ff_offset(self, hist: np.ndarray) -> float:
        cc = self.cfg.controller
        pc = self.cfg.plant
        win = hist[-10:]
        if hist.shape[1] >= 8:
            m_avg = float(np.mean(win[:, 3] + win[:, 4] + win[:, 5]))
            fsup_avg = float(np.mean(win[:, 6]))
            fmix_avg = float(np.mean(win[:, 7]))
        else:
            m_avg = float(np.mean(win[:, 3] + win[:, 4]))
            fsup_avg = float(np.mean(win[:, 5]))
            fmix_avg = float(np.mean(win[:, 6]))
        if abs(self.ff_scale_override - 1.0) < 1e-12:
            return cc.manual_ff_attention * (
                self.gamma_m * (m_avg - pc.m_tot_nom_th)
                - self.k_sup * (fsup_avg - pc.fsup_nom_m3h)
                - self.k_mix * (fmix_avg - pc.fmix_nom_m3h)
            )
        fa_ff_card = (
            self.ff_scale_override * self.gamma_m * m_avg
            - self.k_sup * fsup_avg
            - self.k_mix * fmix_avg
        )
        return cc.manual_ff_attention * (fa_ff_card - pc.fa_nom_m3h)

    def _effective_target_ph(self) -> float:
        cc = self.cfg.controller
        op_lean = float(cc.v21_sp_lean_ph) if self.cfg.disturbance.enable_v21_wide_regimes else 0.0
        return cc.target_ph + op_lean + self.target_bias_ph

    def bumpless_init(
        self,
        fa_cmd0: float,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
        dt_min_ref: int = 5,
    ) -> None:
        del dt_min_ref
        if warmup_obs_1min_seq is not None:
            for o in warmup_obs_1min_seq:
                self.observe_minute(o)
        else:
            self.observe_minute(obs_1min)
        pc = self.cfg.plant
        cc = self.cfg.controller
        is_v21 = bool(self.cfg.disturbance.enable_v21_wide_regimes)
        bias_lim = 160.0 if is_v21 else 46.0
        rough_ff = self._rough_ff_offset(obs_1min["history"])
        self._fa_hold = float(np.clip(fa_cmd0, pc.fa_min_m3h, pc.fa_max_m3h))
        pd0 = 0.0
        if is_v21:
            ph3 = float(obs_1min["history"][-1, 0])
            dph_15m = float(obs_1min["features"][5])
            err0 = ph3 - self._effective_target_ph()
            pd0 = (cc.manual_kp * err0 + cc.manual_kd * dph_15m) if abs(err0) > cc.manual_deadband else (0.5 * cc.manual_kd * dph_15m)
        raw_bias = self._fa_hold - pc.fa_nom_m3h - rough_ff - pd0
        if is_v21:
            ph3_now = float(obs_1min["history"][-1, 0])
            # Conditional anti-windup handover: only clip extreme wrong-way windup (>58 m3/h), preserving tank Cf/grade bias
            if ph3_now > 3.48 and raw_bias < -58.0:
                raw_bias = -58.0
            elif ph3_now < 3.00 and raw_bias > 58.0:
                raw_bias = 58.0
        self._fb_bias_m3h = float(np.clip(raw_bias, -bias_lim, bias_lim))
        self._elapsed_since_check = 0
        if self._minutes_until_check < 5:
            self._minutes_until_check = 10

    def decide(self, obs_1min: dict[str, np.ndarray], dt_min: int = 1) -> float:
        cc = self.cfg.controller
        pc = self.cfg.plant
        hist = obs_1min["history"]
        ph3 = float(hist[-1, 0])
        dph_15m = float(obs_1min["features"][5])
        self.last_interlocked = False

        step_m = int(dt_min)
        self._elapsed_since_check += step_m
        self._minutes_until_check -= step_m

        is_v21 = bool(self.cfg.disturbance.enable_v21_wide_regimes)
        bias_lim = 160.0 if is_v21 else 46.0
        urg_lo = 2.84 if is_v21 else 2.92
        urgent = (
            ((ph3 < urg_lo and dph_15m < -0.0015) or (ph3 > 3.55 and dph_15m > 0.0010))
            and self._elapsed_since_check >= 8
        )
        if self._minutes_until_check > 0 and not urgent:
            return float(self._fa_hold)

        dt_elapsed = float(max(1, self._elapsed_since_check))
        self._elapsed_since_check = 0
        base_int = cc.manual_check_interval_min
        min_int = max(6, base_int - 3) if is_v21 else max(9, base_int - 3)
        self._minutes_until_check = int(self.rng.integers(min_int, base_int + 4))

        # 1) Operator reads 10-min DCS trend average of calcine, supernatant & mixed liquor
        rough_ff_offset = self._rough_ff_offset(hist)

        # 2) Trend-anticipating discrete human PI+D trim with conditional anti-windup
        err = ph3 - self._effective_target_ph()
        if abs(err) > cc.manual_deadband or urgent:
            sat_hi = self._fa_hold >= pc.fa_max_m3h - 1.0 and err > 0.0
            sat_lo = self._fa_hold <= pc.fa_min_m3h + 1.0 and err < 0.0
            if not (sat_hi or sat_lo):
                self._fb_bias_m3h = float(
                    np.clip(self._fb_bias_m3h + cc.manual_ki * err * dt_elapsed, -bias_lim, bias_lim)
                )

        pd_trim = (
            (cc.manual_kp * err + cc.manual_kd * dph_15m)
            if abs(err) > cc.manual_deadband
            else (0.5 * cc.manual_kd * dph_15m)
        )
        ilk_thr = 2.75 if is_v21 else 2.95
        ilk_cut = 3.5 if is_v21 else 6.5
        if ph3 < ilk_thr and dph_15m < 0.0:
            pd_trim -= ilk_cut
            self.last_interlocked = True

        raw_target = pc.fa_nom_m3h + rough_ff_offset + self._fb_bias_m3h + pd_trim + self.rng.normal(0.0, 0.9)
        q = cc.manual_quant_step_m3h
        quant_target = round(raw_target / q) * q
        # Asymmetric human slew per inspection ("慢加快减", Patent CN110764545B); symmetric in V2.1
        up_step = 24.0 if is_v21 else 15.0
        down_step = 24.0 if is_v21 else 26.0
        delta = float(np.clip(quant_target - self._fa_hold, -down_step, up_step))
        self._fa_hold = float(np.clip(self._fa_hold + delta, pc.fa_min_m3h, pc.fa_max_m3h))
        return self._fa_hold

    def act(self, obs: dict[str, np.ndarray]) -> float:
        self.observe_minute(obs)
        return self.decide(obs, dt_min=1)


class NaivePIDController:
    """Textbook discrete parallel PID on pH3_meas without anti-windup, asymmetric slew, or feedforward."""

    def __init__(self, cfg: LeachBenchmarkConfig):
        self.cfg = cfg
        self._integral = 0.0
        self._prev_err: float | None = None
        self.last_interlocked = False

    def reset(self, *, seed: int = 0) -> None:
        del seed
        self._integral = 0.0
        self._prev_err = None
        self.last_interlocked = False

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        del obs_1min

    def bumpless_init(
        self,
        fa_cmd0: float,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
        dt_min_ref: int = 5,
    ) -> None:
        del warmup_obs_1min_seq, dt_min_ref
        cc = self.cfg.controller
        pc = self.cfg.plant
        err = float(obs_1min["history"][-1, 0]) - cc.target_ph
        self._prev_err = err
        if abs(cc.naive_ki) > 1e-8:
            self._integral = (float(fa_cmd0) - pc.fa_nom_m3h - cc.naive_kp * err) / cc.naive_ki

    def decide(self, obs_1min: dict[str, np.ndarray], dt_min: int = 1) -> float:
        cc = self.cfg.controller
        pc = self.cfg.plant
        ph3 = float(obs_1min["history"][-1, 0])
        err = ph3 - cc.target_ph
        dt_f = float(dt_min)

        self._integral += err * dt_f
        deriv = 0.0 if self._prev_err is None else (err - self._prev_err) / dt_f
        self._prev_err = err

        u = pc.fa_nom_m3h + cc.naive_kp * err + cc.naive_ki * self._integral + cc.naive_kd * deriv
        return float(np.clip(u, pc.fa_min_m3h, pc.fa_max_m3h))

    def act(self, obs: dict[str, np.ndarray]) -> float:
        self.observe_minute(obs)
        return self.decide(obs, dt_min=int(self.cfg.sample_minutes))


class IndustrialPIDController:
    """Pure-feedback DCS-PID with EMA derivative, conditional anti-windup, CN110764545B slow-add/fast-cut, and interlock."""

    def __init__(
        self,
        cfg: LeachBenchmarkConfig,
        *,
        target_bias_ph: float = 0.0,
        exploration: bool = False,
        exp_sigma_m3h: float | None = None,
        gain_mult: float = 1.0,
        ki_mult: float = 1.0,
    ):
        self.cfg = cfg
        self.target_bias_ph = float(target_bias_ph)
        self.exploration = bool(exploration)
        self.exp_sigma_m3h = float(cfg.controller.ind_exp_sigma_m3h if exp_sigma_m3h is None else exp_sigma_m3h)
        self.gain_mult = float(gain_mult)
        self.ki_mult = float(ki_mult)
        self.rng = np.random.default_rng(0)
        self._ou_exp = 0.0
        self._integral_m3h = 0.0
        self._ph_filt: float | None = None
        self._dph_filt = 0.0
        self._prev_cmd = cfg.plant.fa_nom_m3h
        self.last_interlocked = False

    def reset(self, *, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))
        self._ou_exp = 0.0
        self._integral_m3h = 0.0
        self._ph_filt = None
        self._dph_filt = 0.0
        self._prev_cmd = self.cfg.plant.fa_nom_m3h
        self.last_interlocked = False

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        cc = self.cfg.controller
        ph3 = float(obs_1min["history"][-1, 0])
        if self._ph_filt is None:
            self._ph_filt = ph3
            self._dph_filt = 0.0
        else:
            alpha = cc.ind_deriv_ema_alpha
            new_ph_f = (1.0 - alpha) * self._ph_filt + alpha * ph3
            raw_dph = new_ph_f - self._ph_filt
            self._dph_filt = (1.0 - alpha) * self._dph_filt + alpha * raw_dph
            self._ph_filt = new_ph_f

    def _effective_target_ph(self) -> float:
        cc = self.cfg.controller
        sp_lean = float(cc.v21_sp_lean_ph) if self.cfg.disturbance.enable_v21_wide_regimes else 0.0
        return cc.target_ph + sp_lean + self.target_bias_ph

    def bumpless_init(
        self,
        fa_cmd0: float,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
        dt_min_ref: int = 5,
    ) -> None:
        if warmup_obs_1min_seq is not None:
            for o in warmup_obs_1min_seq:
                self.observe_minute(o)
        else:
            self.observe_minute(obs_1min)

        cc = self.cfg.controller
        pc = self.cfg.plant
        ph3 = float(obs_1min["history"][-1, 0])
        err = ph3 - self._effective_target_ph()
        g5 = (cc.fb_5min_gain_scale if dt_min_ref > 1 else 1.0) * cc.ind_g_fb * self.gain_mult
        p_term = g5 * cc.ind_kp * err
        d_term = g5 * cc.ind_kd * self._dph_filt
        self._prev_cmd = float(np.clip(fa_cmd0, pc.fa_min_m3h, pc.fa_max_m3h))
        self._integral_m3h = float(
            np.clip(
                self._prev_cmd - pc.fa_nom_m3h - p_term - d_term,
                -cc.ind_int_limit_m3h,
                cc.ind_int_limit_m3h,
            )
        )

    def decide(self, obs_1min: dict[str, np.ndarray], dt_min: int = 1) -> float:
        cc = self.cfg.controller
        pc = self.cfg.plant
        ph3 = float(obs_1min["history"][-1, 0])
        err = ph3 - self._effective_target_ph()

        if self._ph_filt is None:
            self.observe_minute(obs_1min)

        # Continuous soft-deadzone on integral error prevents 3.5h stick-slip limit cycles against valve stiction
        # without introducing any discontinuous jump in proportional/derivative action.
        db_i = float(cc.ind_ctrl_deadband_ph)
        err_int = (0.0 if abs(err) <= db_i else math.copysign(abs(err) - db_i, err)) if db_i > 0.0 else err

        if dt_min == 1:
            g_tot = cc.ind_g_fb * self.gain_mult
            p_term = g_tot * cc.ind_kp * err if g_tot != 1.0 else cc.ind_kp * err
            d_term = g_tot * cc.ind_kd * self._dph_filt if g_tot != 1.0 else cc.ind_kd * self._dph_filt
            up_lim = cc.slew_up_m3h_per_min
            down_lim = cc.slew_down_m3h_per_min
            ki_eff = g_tot * cc.ind_ki_scale * self.ki_mult
            ki_step = ki_eff * cc.ind_ki * err_int if ki_eff != 1.0 else cc.ind_ki * err_int
        else:
            dt_f = float(dt_min)
            g5 = cc.fb_5min_gain_scale * cc.ind_g_fb * self.gain_mult
            p_term = g5 * cc.ind_kp * err
            d_term = g5 * cc.ind_kd * self._dph_filt
            up_lim = cc.slew_up_m3h_per_min * dt_f      # +13.0 m3/h @ 5 min
            down_lim = cc.slew_down_m3h_per_min * dt_f  # -42.5 m3/h @ 5 min
            ki_step = g5 * cc.ind_ki_scale * self.ki_mult * cc.ind_ki * err_int * dt_f

        # Over-acid emergency interlock evaluated cleanly at decision instants
        self.last_interlocked = False
        interlock_cut = 0.0
        if ph3 < cc.interlock_ph_threshold and self._dph_filt < 0.002:
            interlock_cut = cc.interlock_cut_m3h * (1.0 + 4.0 * (cc.interlock_ph_threshold - ph3))
            self.last_interlocked = True

        u_prov = pc.fa_nom_m3h + p_term + self._integral_m3h + d_term - interlock_cut

        if self.exploration:
            rho = math.exp(-float(dt_min) / cc.exp_tau_min)
            self._ou_exp = rho * self._ou_exp + self.rng.normal(
                0.0, self.exp_sigma_m3h * math.sqrt(max(0.0, 1.0 - rho * rho))
            )
            u_prov += float(np.clip(self._ou_exp, -cc.exp_clip_m3h, cc.exp_clip_m3h))

        delta = u_prov - self._prev_cmd
        delta_lim = float(np.clip(delta, -down_lim, up_lim))
        u_cmd = float(np.clip(self._prev_cmd + delta_lim, pc.fa_min_m3h, pc.fa_max_m3h))

        blocked_high = (u_cmd >= pc.fa_max_m3h - 1e-6 or delta > up_lim) and err > 0.0
        blocked_low = (u_cmd <= pc.fa_min_m3h + 1e-6 or delta < -down_lim) and err < 0.0
        if not (blocked_high or blocked_low):
            self._integral_m3h = float(
                np.clip(
                    self._integral_m3h + ki_step,
                    -cc.ind_int_limit_m3h,
                    cc.ind_int_limit_m3h,
                )
            )

        self._prev_cmd = u_cmd
        return u_cmd

    def act(self, obs: dict[str, np.ndarray]) -> float:
        self.observe_minute(obs)
        return self.decide(obs, dt_min=1)


class FeedforwardPIDController:
    """7-signal dual-path dynamic stoichiometric feedforward + Industrial DCS-PID feedback controller."""

    def __init__(
        self,
        cfg: LeachBenchmarkConfig,
        *,
        style: str = "medium",
        exploration: bool = False,
        exp_sigma_m3h: float | None = None,
        target_ph_override: float | None = None,
        ff_scale_override: float | None = None,
        fb_gain_override: float | None = None,
        static_ff_tau_min: float = 10.0,
    ):
        if style not in STYLE_PROFILES:
            raise ValueError(f"Unknown style '{style}', expected one of {list(STYLE_PROFILES)}")
        self.cfg = cfg
        self.style = style
        self.exploration = bool(exploration)
        self.exp_sigma_m3h = float(cfg.controller.exp_sigma_m3h if exp_sigma_m3h is None else exp_sigma_m3h)
        self.target_ph_override = None if target_ph_override is None else float(target_ph_override)
        self.ff_scale_override = None if ff_scale_override is None else float(ff_scale_override)
        self.fb_gain_override = None if fb_gain_override is None else float(fb_gain_override)
        self.static_ff_tau_min = float(max(2.0, static_ff_tau_min))
        self.gamma_m, self.k_sup, self.k_mix = _nominal_ff_coefficients(cfg)

        self.rng = np.random.default_rng(0)
        self._integral_m3h = 0.0
        self._ph_filt: float | None = None
        self._dph_filt = 0.0
        self._prev_cmd = cfg.plant.fa_nom_m3h
        self._ou_exp = 0.0

        # Dynamic residence-alignment filters for 1# vs 2# exogenous feeds (updated at 1-min clock)
        self._m1_aligned = cfg.plant.alpha_calc_nom * cfg.plant.m_tot_nom_th
        self._m2_prev = (1.0 - cfg.plant.alpha_calc_nom) * cfg.plant.m_tot_nom_th
        self._m2_smooth = self._m2_prev
        self._m2_lead = self._m2_prev
        self._m3_smooth = 0.0
        self._fsup_aligned = cfg.plant.fsup_nom_m3h
        self._fmix_aligned = cfg.plant.fmix_nom_m3h
        self._split_ema = cfg.plant.alpha_acid_nom
        self._flows_initialized = False
        self.last_interlocked = False

    def reset(self, *, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))
        pc = self.cfg.plant
        self._integral_m3h = 0.0
        self._ph_filt = None
        self._dph_filt = 0.0
        self._prev_cmd = pc.fa_nom_m3h
        self._ou_exp = 0.0

        self._m1_aligned = pc.alpha_calc_nom * pc.m_tot_nom_th
        self._m2_prev = (1.0 - pc.alpha_calc_nom - pc.calcine_f3_frac) * pc.m_tot_nom_th
        self._m2_smooth = self._m2_prev
        self._m2_lead = self._m2_prev
        self._m3_smooth = 0.0
        self._fsup_aligned = pc.fsup_nom_m3h
        self._fmix_aligned = pc.fmix_nom_m3h
        self._split_ema = pc.alpha_acid_nom
        self._flows_initialized = False
        self.last_interlocked = False

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        cc = self.cfg.controller
        cur = obs_1min["history"][-1]
        ph3 = float(cur[0])
        if cur.shape[0] >= 8:
            fa1_m, fa2_m, m1_m, m2_m, m3_m, fsup_m, fmix_m = (float(cur[i]) for i in range(1, 8))
        else:
            fa1_m, fa2_m, m1_m, m2_m, fsup_m, fmix_m = (float(cur[i]) for i in range(1, 7))
            m3_m = 0.0

        is_v22 = bool(getattr(self.cfg.disturbance, "enable_v22_regime_week", False))
        if not self._flows_initialized and (self.cfg.disturbance.enable_v21_wide_regimes or is_v22):
            # Initialize feed filters to actual current DCS flows so wide-regime cold starts (LOW/HIGH)
            # do not suffer a huge 30-min decay transient from nominal 48 t/h / 285 m3/h!
            self._m1_aligned = m1_m
            self._m2_prev = m2_m
            self._m2_smooth = m2_m
            self._m2_lead = m2_m
            self._m3_smooth = m3_m
            self._fsup_aligned = fsup_m
            self._fmix_aligned = (
                self.cfg.plant.fmix_nom_m3h
                if (cc.v21_static_ff_mode and not is_v22)
                else fmix_m
            )
            self._flows_initialized = True
        elif cc.v21_static_ff_mode:
            # Realistic rough workshop static ratio card: simple EMA mean, no dynamic lead-lag
            a_st = 1.0 - math.exp(-1.0 / self.static_ff_tau_min)
            self._m1_aligned += a_st * (m1_m - self._m1_aligned)
            self._m2_smooth += a_st * (m2_m - self._m2_smooth)
            self._m2_lead = self._m2_smooth
            self._m3_smooth += a_st * (m3_m - self._m3_smooth)
            self._fsup_aligned += a_st * (fsup_m - self._fsup_aligned)
            if getattr(self.cfg.disturbance, "enable_v22_regime_week", False):
                self._fmix_aligned += a_st * (fmix_m - self._fmix_aligned)
            else:
                self._fmix_aligned = self.cfg.plant.fmix_nom_m3h
        else:
            # 1) Smooth flowmeter/belt-scale noise and align 1# (~99m) vs 2# (~64m) hydraulic arrival times
            a_path1 = 1.0 - math.exp(-1.0 / 9.0)
            self._m1_aligned += a_path1 * (m1_m - self._m1_aligned)
            self._fsup_aligned += a_path1 * (fsup_m - self._fsup_aligned)
            self._fmix_aligned += a_path1 * (fmix_m - self._fmix_aligned)

            if is_v22:
                # V2.2: Jointly smooth M2 & M3 so R4a iso-total cross-tank shifts (dM2 ~ -dM3) cancel cleanly
                # in total-acid feedforward instead of injecting +/-40 m3/h artificial derivative needle spikes.
                a_m23 = 1.0 - math.exp(-1.0 / 6.0)
                m2_new_s = self._m2_smooth + a_m23 * (m2_m - self._m2_smooth)
                m3_new_s = self._m3_smooth + a_m23 * (m3_m - self._m3_smooth)
                dm23_dt = (m2_new_s - self._m2_smooth) + 0.81 * (m3_new_s - self._m3_smooth)
                self._m2_smooth = m2_new_s
                self._m3_smooth = m3_new_s
                self._m2_lead = m2_new_s + float(np.clip(3.5 * dm23_dt, -1.6, 1.6))
            else:
                a_m2 = 1.0 - math.exp(-1.0 / 4.0)
                m2_new_s = self._m2_smooth + a_m2 * (m2_m - self._m2_smooth)
                dm2_dt = m2_new_s - self._m2_smooth
                self._m2_smooth = m2_new_s
                self._m2_lead = m2_new_s + 14.0 * dm2_dt
                if cur.shape[0] >= 8:
                    a_m3 = 1.0 - math.exp(-1.0 / 4.0)
                    self._m3_smooth += a_m3 * (m3_m - self._m3_smooth)

        split_now = fa1_m / max(fa1_m + fa2_m, 1.0)
        self._split_ema = 0.90 * self._split_ema + 0.10 * split_now

        # 2) 1-min EMA derivative filter on pH3_meas
        if self._ph_filt is None:
            self._ph_filt = ph3
            self._dph_filt = 0.0
        else:
            alpha = cc.ind_deriv_ema_alpha
            new_ph_f = (1.0 - alpha) * self._ph_filt + alpha * ph3
            self._dph_filt = (1.0 - alpha) * self._dph_filt + alpha * (new_ph_f - self._ph_filt)
            self._ph_filt = new_ph_f

    def _compute_fa_ff(self, ff_scale: float) -> float:
        pc = self.cfg.plant
        is_v22 = bool(getattr(self.cfg.disturbance, "enable_v22_regime_week", False))
        m3_eff = (0.81 * self._m3_smooth) if (is_v22 and not self.cfg.controller.v21_static_ff_mode) else self._m3_smooth
        m_tot_aligned = self._m1_aligned + self._m2_lead + m3_eff
        if self.style == "medium" and abs(ff_scale - 1.0) < 1e-12:
            # Preserves bit-for-bit IEEE-754 identity with Phase-1 medium trajectory
            return (
                pc.fa_nom_m3h
                + ff_scale * self.gamma_m * (m_tot_aligned - pc.m_tot_nom_th)
                - self.k_sup * (self._fsup_aligned - pc.fsup_nom_m3h)
                - self.k_mix * (self._fmix_aligned - pc.fmix_nom_m3h)
            )
        return (
            ff_scale * self.gamma_m * m_tot_aligned
            - self.k_sup * self._fsup_aligned
            - self.k_mix * self._fmix_aligned
        )

    def _style_params(self) -> tuple[float, float]:
        _, ff_s, fb_g = STYLE_PROFILES[self.style]
        if self.ff_scale_override is not None:
            ff_s = self.ff_scale_override
        if self.fb_gain_override is not None:
            fb_g = self.fb_gain_override
        return ff_s, fb_g

    def _effective_target_ph(self) -> float:
        if self.target_ph_override is not None:
            return self.target_ph_override
        cc = self.cfg.controller
        style_target_ph, _, _ = STYLE_PROFILES[self.style]
        if self.style == "medium":
            sp_lean = float(cc.v21_sp_lean_ph) if self.cfg.disturbance.enable_v21_wide_regimes else 0.0
            return cc.target_ph + sp_lean
        return style_target_ph

    def bumpless_init(
        self,
        fa_cmd0: float,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
        dt_min_ref: int = 5,
    ) -> None:
        if warmup_obs_1min_seq is not None:
            for o in warmup_obs_1min_seq:
                self.observe_minute(o)
        else:
            self.observe_minute(obs_1min)

        cc = self.cfg.controller
        pc = self.cfg.plant
        ff_scale, fb_gain_scale = self._style_params()
        target_ph = self._effective_target_ph()
        ph3 = float(obs_1min["history"][-1, 0])
        err = ph3 - target_ph

        g5 = (cc.fb_5min_gain_scale if dt_min_ref > 1 else 1.0) * cc.ff_g_fb
        g_scale = fb_gain_scale * g5
        fa_ff = self._compute_fa_ff(ff_scale)
        fb_pd = g_scale * (cc.ff_kp * err + cc.ff_kd * self._dph_filt)

        self._prev_cmd = float(np.clip(fa_cmd0, pc.fa_min_m3h, pc.fa_max_m3h))
        raw_int = self._prev_cmd - fa_ff - fb_pd
        if getattr(self.cfg.disturbance, "enable_v22_regime_week", False):
            # Prevent inheriting stale wrong-way manual lock error when taking over from poor_step_lag,
            # while preserving legitimate +/-35 m3/h Cf batch integral equilibrium from continuous FF+PI shifts
            if getattr(self, "_handover_from_poor", False):
                if ph3 > 3.30 and raw_int < -8.0:
                    raw_int = -8.0
                elif ph3 < 3.20 and raw_int > 8.0:
                    raw_int = 8.0
                raw_int = float(np.clip(raw_int, -36.0, 36.0))
            else:
                if ph3 > 3.52 and raw_int < -36.0:
                    raw_int = -36.0
                elif ph3 < 2.98 and raw_int > 36.0:
                    raw_int = 36.0
                raw_int = float(np.clip(raw_int, -48.0, 48.0))
        elif self.cfg.disturbance.enable_v21_wide_regimes:
            # Conditional anti-windup handover: only clip extreme wrong-way windup (>62 m3/h), preserving tank Cf/grade bias
            if ph3 > 3.48 and raw_int < -62.0:
                raw_int = -62.0
            elif ph3 < 3.00 and raw_int > 62.0:
                raw_int = 62.0
        self._integral_m3h = float(
            np.clip(
                raw_int,
                -cc.ind_int_limit_m3h,
                cc.ind_int_limit_m3h,
            )
        )

    def decide(self, obs_1min: dict[str, np.ndarray], dt_min: int = 1) -> float:
        cc = self.cfg.controller
        pc = self.cfg.plant
        ff_scale, fb_gain_scale = self._style_params()

        if self._ph_filt is None:
            self.observe_minute(obs_1min)

        ph3 = float(obs_1min["history"][-1, 0])
        target_ph = self._effective_target_ph()
        err = ph3 - target_ph

        fa_ff = self._compute_fa_ff(ff_scale)
        db_f = float(cc.ff_ctrl_deadband_ph)
        err_int = (0.0 if abs(err) <= db_f else math.copysign(abs(err) - db_f, err)) if db_f > 0.0 else err
        if self.cfg.disturbance.enable_v21_wide_regimes and abs(err) > 0.22:
            err_int *= 1.0 + 2.0 * min(0.35, abs(err) - 0.22)

        if dt_min == 1:
            g_scale = fb_gain_scale * cc.ff_g_fb if cc.ff_g_fb != 1.0 else fb_gain_scale
            up_lim = cc.slew_up_m3h_per_min * 1.45
            down_lim = cc.slew_down_m3h_per_min * 1.15
            ki_step = g_scale * cc.ff_ki_scale * cc.ff_ki * err_int if cc.ff_ki_scale != 1.0 else g_scale * cc.ff_ki * err_int
        else:
            dt_f = float(dt_min)
            g_scale = fb_gain_scale * cc.fb_5min_gain_scale * cc.ff_g_fb
            up_lim = cc.slew_up_m3h_per_min * 1.45 * dt_f     # +18.85 m3/h @ 5 min
            down_lim = cc.slew_down_m3h_per_min * 1.15 * dt_f  # -48.875 m3/h @ 5 min
            ki_step = g_scale * cc.ff_ki_scale * cc.ff_ki * err_int * dt_f

        # Over-acid safety interlock evaluated at supervisory decision instants
        # (Disabled in V2.2: discontinuous pH<2.97 relay step caused artificial 2.7h limit-cycle hunting on flat plateaus!)
        self.last_interlocked = False
        interlock_cut = 0.0
        is_v22 = bool(getattr(self.cfg.disturbance, "enable_v22_regime_week", False))
        if (not is_v22) and ph3 < cc.interlock_ph_threshold and self._dph_filt < 0.002:
            interlock_cut = cc.interlock_cut_m3h * (1.0 + 3.5 * (cc.interlock_ph_threshold - ph3))
            self.last_interlocked = True

        fb_pd = g_scale * (cc.ff_kp * err + cc.ff_kd * self._dph_filt)

        u_prov = fa_ff + fb_pd + self._integral_m3h - interlock_cut

        # Optional bounded zero-mean OU exploration per supervisory decision step
        if self.exploration:
            rho = math.exp(-float(dt_min) / cc.exp_tau_min)
            self._ou_exp = rho * self._ou_exp + self.rng.normal(
                0.0, self.exp_sigma_m3h * math.sqrt(max(0.0, 1.0 - rho * rho))
            )
            u_prov += float(np.clip(self._ou_exp, -cc.exp_clip_m3h, cc.exp_clip_m3h))

        delta = u_prov - self._prev_cmd
        delta_lim = float(np.clip(delta, -down_lim, up_lim))
        u_cmd = float(np.clip(self._prev_cmd + delta_lim, pc.fa_min_m3h, pc.fa_max_m3h))

        blocked_high = (u_cmd >= pc.fa_max_m3h - 1e-6 or delta > up_lim) and err > 0.0
        blocked_low = (u_cmd <= pc.fa_min_m3h + 1e-6 or delta < -down_lim) and err < 0.0
        if not (blocked_high or blocked_low):
            self._integral_m3h = float(
                np.clip(
                    self._integral_m3h + ki_step,
                    -cc.ind_int_limit_m3h,
                    cc.ind_int_limit_m3h,
                )
            )

        self._prev_cmd = u_cmd
        return u_cmd

    def act(self, obs: dict[str, np.ndarray]) -> float:
        self.observe_minute(obs)
        return self.decide(obs, dt_min=1)


class ConstantFlowController:
    """Open-loop nominal constant acid flow baseline (`Fa_cmd = fa_nom_m3h`)."""

    def __init__(self, cfg: LeachBenchmarkConfig):
        self.cfg = cfg
        self.last_interlocked = False

    def reset(self, *, seed: int = 0) -> None:
        del seed
        self.last_interlocked = False

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        del obs_1min

    def bumpless_init(
        self,
        fa_cmd0: float,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
        dt_min_ref: int = 5,
    ) -> None:
        del fa_cmd0, obs_1min, warmup_obs_1min_seq, dt_min_ref

    def decide(self, obs_1min: dict[str, np.ndarray], dt_min: int = 1) -> float:
        del obs_1min, dt_min
        return float(self.cfg.plant.fa_nom_m3h)

    def act(self, obs: dict[str, np.ndarray]) -> float:
        return self.decide(obs, dt_min=1)


class PureFeedforwardController:
    """Unbiased pure nominal stoichiometric feedforward diagnostic (`_integral_m3h = 0, fb_gain = 0`).

    Eliminates frozen post-warmup integral bias (`bumpless_init` residual) to isolate exact feedforward
    contribution vs unmeasured hidden drifts across M0-M5 (Plan r3 Section 0.3 & 6.2).
    """

    def __init__(self, cfg: LeachBenchmarkConfig):
        self._inner = FeedforwardPIDController(cfg, style="medium", exploration=False)
        self.cfg = cfg
        self.last_interlocked = False

    def reset(self, *, seed: int = 0) -> None:
        self._inner.reset(seed=seed)
        self._inner._integral_m3h = 0.0
        self.last_interlocked = False

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        self._inner.observe_minute(obs_1min)

    def bumpless_init(
        self,
        fa_cmd0: float,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
        dt_min_ref: int = 5,
    ) -> None:
        del fa_cmd0, dt_min_ref
        if warmup_obs_1min_seq is not None:
            for o in warmup_obs_1min_seq:
                self._inner.observe_minute(o)
        else:
            self._inner.observe_minute(obs_1min)
        self._inner._integral_m3h = 0.0

    def decide(self, obs_1min: dict[str, np.ndarray], dt_min: int = 1) -> float:
        del obs_1min, dt_min
        pc = self.cfg.plant
        self._inner._integral_m3h = 0.0
        fa_ff = self._inner._compute_fa_ff(1.0)
        return float(np.clip(fa_ff, pc.fa_min_m3h, pc.fa_max_m3h))

    def act(self, obs: dict[str, np.ndarray]) -> float:
        self.observe_minute(obs)
        return self.decide(obs, dt_min=1)


def apply_bidirectional_valve_overflow(
    fa1_raw: float,
    fa2_raw: float,
    fa1_bounds: tuple[float, float] = (20.0, 175.0),
    fa2_bounds: tuple[float, float] = (0.0, 105.0),
) -> tuple[float, float]:
    """Clamp (Fa1, Fa2) to physical valve ranges while transferring overflow/underflow to the partner valve."""
    lo1, hi1 = float(fa1_bounds[0]), float(fa1_bounds[1])
    lo2, hi2 = float(fa2_bounds[0]), float(fa2_bounds[1])
    f1, f2 = float(fa1_raw), float(fa2_raw)
    if f2 < lo2:
        f1 += f2 - lo2
        f2 = lo2
    elif f2 > hi2:
        f1 += f2 - hi2
        f2 = hi2
    if f1 < lo1:
        f2 = float(np.clip(f2 + (f1 - lo1), lo2, hi2))
        f1 = lo1
    elif f1 > hi1:
        f2 = float(np.clip(f2 + (f1 - hi1), lo2, hi2))
        f1 = hi1
    return float(np.clip(f1, lo1, hi1)), float(np.clip(f2, lo2, hi2))


class DualValveSplitter:
    """Workshop dual-valve allocator for historical behavior collection & conventional baselines (NOT bound to RL!).

    Implements authentic Zhuzhou Smelter operator/DCS split habits:
      1. Spatial steady bias: `B(t) = crew_bias + 1.65*(M1-23) - 1.35*(M2-17.5) + k_m3_bias*M3 + b_slow(t) + b_ext`
         with 50:50 incremental share;
      2. Fast-trim priority on Tank-2# valve: 85% of fast trims (`|dFa_tot| > 4.0 m3/h`) route immediately to `Fa2`,
         then relax smoothly back to `Fa1` with `tau_relax = 48 min`;
      3. Stateful hysteresis low-flow shutoff (`Fa2 < 13.5` closes to `0.0`, reopens `>= 17.5 m3/h`), zero-seating,
         bidirectional overflow, and observable Tank-1# minimum acid-to-ore protection (`Fa1 >= 1.48 * M1`).
    """

    def __init__(
        self,
        cfg: LeachBenchmarkConfig,
        *,
        crew_bias_m3h: float = 58.0,
        k_m3_bias: float = 0.0,
        fast_route_fa2: float = 0.85,
        tau_relax_min: float = 48.0,
        shutoff_low_m3h: float = 13.5,
        reopen_high_m3h: float = 17.5,
        slow_drift_sigma_m3h: float = 9.5,
    ):
        self.cfg = cfg
        self.crew_bias_m3h = float(crew_bias_m3h)
        self.k_m3_bias = float(k_m3_bias)
        self.fast_route_fa2 = float(fast_route_fa2)
        self.tau_relax_min = max(5.0, float(tau_relax_min))
        self.shutoff_low_m3h = (
            20.2
            if (getattr(cfg.disturbance, "enable_v22_regime_week", False) and abs(float(shutoff_low_m3h) - 13.5) < 1e-6)
            else float(shutoff_low_m3h)
        )
        self.reopen_high_m3h = (
            24.5
            if (getattr(cfg.disturbance, "enable_v22_regime_week", False) and abs(float(reopen_high_m3h) - 17.5) < 1e-6)
            else float(reopen_high_m3h)
        )
        self.slow_drift_sigma_m3h = float(slow_drift_sigma_m3h)

        self.rng = np.random.default_rng(0)
        self._m1_f = 24.0
        self._m2_f = 18.0
        self._m3_f = 0.0
        self._flows_init = False
        self._offset2_fast = 0.0
        self._b_ou = 0.0
        self._b_smooth = 0.0
        self._fa2_is_shut = False
        self._prev_fa_tot: float | None = None
        self._prev_fa1 = cfg.plant.alpha_acid_nom * cfg.plant.fa_nom_m3h
        self._prev_fa2 = (1.0 - cfg.plant.alpha_acid_nom) * cfg.plant.fa_nom_m3h
        self._f2_gate_ema = self._prev_fa2
        self._fa2_shut_dwell = 0

    def reset(self, *, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))
        self._flows_init = False
        self._offset2_fast = 0.0
        self._b_ou = 0.0
        self._b_smooth = 0.0
        self._fa2_is_shut = False
        self._prev_fa_tot = None
        self._f2_gate_ema = (1.0 - self.cfg.plant.alpha_acid_nom) * self.cfg.plant.fa_nom_m3h
        self._fa2_shut_dwell = 0

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        cur = obs_1min["history"][-1]
        m1 = float(cur[3])
        m2 = float(cur[4])
        m3 = float(cur[5]) if cur.shape[0] >= 8 else 0.0
        if not self._flows_init:
            self._m1_f, self._m2_f, self._m3_f = m1, m2, m3
            self._flows_init = True
        else:
            a = 1.0 - math.exp(-1.0 / 10.0)
            self._m1_f += a * (m1 - self._m1_f)
            self._m2_f += a * (m2 - self._m2_f)
            self._m3_f += a * (m3 - self._m3_f)

    def _steady_bias(self) -> float:
        is_v22 = bool(getattr(self.cfg.disturbance, "enable_v22_regime_week", False))
        if is_v22:
            # Keep primary Tank-1# preference strong at low load (R2) so Fa2 cleanly shuts off (<18.5 m3/h)
            return (
                self.crew_bias_m3h
                + 1.35 * (self._m1_f - 22.5)
                - 1.85 * (self._m2_f - 18.5)
                + self.k_m3_bias * self._m3_f
                + self._b_smooth
            )
        return (
            self.crew_bias_m3h
            + 1.65 * (self._m1_f - 23.0)
            - 1.35 * (self._m2_f - 17.5)
            + self.k_m3_bias * self._m3_f
            + self._b_smooth
        )

    def bumpless_init(self, fa1_0: float, fa2_0: float, obs_1min: dict[str, np.ndarray], *, b_ext0: float = 0.0) -> None:
        self.observe_minute(obs_1min)
        tot0 = float(fa1_0) + float(fa2_0)
        self._prev_fa_tot = tot0
        self._prev_fa1 = float(fa1_0)
        self._prev_fa2 = float(fa2_0)
        self._fa2_is_shut = float(fa2_0) < max(0.5, self.cfg.instrument.fa2_zero_seat_m3h)
        b_now = self._steady_bias() + float(b_ext0)
        fa2_ss = 0.5 * (tot0 - b_now)
        self._f2_gate_ema = float(fa2_ss)
        self._fa2_shut_dwell = 0
        self._offset2_fast = float(np.clip(float(fa2_0) - fa2_ss, -45.0, 45.0))

    def handover_to_crew(
        self,
        crew_bias_m3h: float,
        k_m3_bias: float,
        obs_1min: dict[str, np.ndarray],
        *,
        b_ext0: float = 0.0,
    ) -> None:
        """Bumplessly transition to a new shift crew's split preference (gliding over tau_relax = 48 min)."""
        self.crew_bias_m3h = float(crew_bias_m3h)
        self.k_m3_bias = float(k_m3_bias)
        self.bumpless_init(self._prev_fa1, self._prev_fa2, obs_1min, b_ext0=b_ext0)

    def split(self, fa_tot_cmd: float, dt_min: int = 5, *, b_ext: float = 0.0) -> tuple[float, float]:
        pc = self.cfg.plant
        lo1, hi1 = pc.fa1_bounds_m3h
        lo2, hi2 = pc.fa2_bounds_m3h
        dt_f = float(max(1, dt_min))
        tot = float(np.clip(fa_tot_cmd, lo1 + lo2, hi1 + hi2))

        # C^1-smooth slow drift in crew split preference (zero 5-min Brownian chattering)
        if self.slow_drift_sigma_m3h > 0.0:
            rho_ou = math.exp(-dt_f / 190.0)
            self._b_ou = rho_ou * self._b_ou + float(
                self.rng.normal(0.0, self.slow_drift_sigma_m3h * math.sqrt(max(0.0, 1.0 - rho_ou * rho_ou)))
            )
            self._b_ou = float(np.clip(self._b_ou, -18.0, 18.0))
            a_sm = 1.0 - math.exp(-dt_f / 40.0)
            self._b_smooth += a_sm * (self._b_ou - self._b_smooth)

        # Relax transient fast-trim offset back from 2# valve to 1# primary valve
        decay = math.exp(-dt_f / self.tau_relax_min)
        self._offset2_fast *= decay

        if self._prev_fa_tot is not None:
            dfa = tot - self._prev_fa_tot
            if abs(dfa) > 4.0:
                # 85% of fast step trim goes to Fa2 (vs 50% baseline steady share -> extra 0.35 * dfa)
                extra2 = (self.fast_route_fa2 - 0.50) * dfa
                self._offset2_fast = float(np.clip(self._offset2_fast + extra2, -36.0, 36.0))
        self._prev_fa_tot = tot

        b_t = self._steady_bias() + float(b_ext)
        f1 = 0.5 * (tot + b_t) - self._offset2_fast
        f2 = 0.5 * (tot - b_t) + self._offset2_fast

        # Observable comfort cap on secondary share (synced to cfg.multi_rate.fa2_split_comfort_max)
        base_r2_cap = float(self.cfg.multi_rate.fa2_split_comfort_max)
        is_v22 = bool(getattr(self.cfg.disturbance, "enable_v22_regime_week", False))
        if is_v22:
            max_r2 = base_r2_cap
        elif self.k_m3_bias < -0.5 and self._m3_f > 1.5:
            max_r2 = max(base_r2_cap, 0.495)
        elif abs(self._offset2_fast) > 6.0:
            max_r2 = max(base_r2_cap, 0.455)
        else:
            max_r2 = base_r2_cap
        if f2 > max_r2 * tot:
            excess = f2 - max_r2 * tot
            f2 -= excess
            f1 += excess

        # Observable Tank-1# minimum acid-to-calcine protection synced to (fa1_min_acid_ore_ratio + 0.05) * M1
        ore_guard_ratio = float(self.cfg.multi_rate.fa1_min_acid_ore_ratio) + (0.05 if is_v22 else 0.03)
        f1_min_ore = max(lo1, ore_guard_ratio * self._m1_f)
        if f1 < f1_min_ore and tot > f1_min_ore:
            need = min(f1_min_ore - f1, max(0.0, f2))
            f1 += need
            f2 -= need

        # Stateful low-flow hysteresis shutoff on 2# valve (never bypassed by external exploration!)
        if is_v22:
            # Gate shutoff/reopen on smoothed steady-state Fa2 demand (with 10-min dwell confirmation)
            # so brief transient dips do not falsely slam Fa2 to 0 while sustained R2 low-load cleanly zero-seats.
            f2_ss_now = 0.5 * (tot - self._steady_bias())
            a_gate = 1.0 - math.exp(-dt_f / 7.0)
            self._f2_gate_ema += a_gate * (f2_ss_now - self._f2_gate_ema)
            dwell_req = 2 if dt_f >= 4.0 else 10
            if self._fa2_is_shut:
                if (self._f2_gate_ema >= self.reopen_high_m3h) or (f2 >= self.reopen_high_m3h + 8.0):
                    self._fa2_shut_dwell += 1
                else:
                    self._fa2_shut_dwell = 0
                if self._fa2_shut_dwell >= dwell_req:
                    self._fa2_is_shut = False
                    self._fa2_shut_dwell = 0
                else:
                    f1 += f2
                    f2 = 0.0
                    self._offset2_fast = max(self._offset2_fast, -max(0.0, 0.5 * (tot - b_t)))
            else:
                if (self._f2_gate_ema < self.shutoff_low_m3h) or (f2 < 2.0):
                    self._fa2_shut_dwell += 1
                else:
                    self._fa2_shut_dwell = 0
                if (self._fa2_shut_dwell >= dwell_req) or (f2 < self.cfg.instrument.fa2_zero_seat_m3h):
                    self._fa2_is_shut = True
                    self._fa2_shut_dwell = 0
                    f1 += f2
                    f2 = 0.0
                    self._offset2_fast = max(self._offset2_fast, -max(0.0, 0.5 * (tot - b_t)))
        elif self._fa2_is_shut:
            if f2 >= self.reopen_high_m3h:
                self._fa2_is_shut = False
            else:
                f1 += f2
                f2 = 0.0
                self._offset2_fast = max(self._offset2_fast, -max(0.0, 0.5 * (tot - b_t)))
        else:
            if f2 < self.shutoff_low_m3h:
                self._fa2_is_shut = True
                f1 += f2
                f2 = 0.0
                self._offset2_fast = max(self._offset2_fast, -max(0.0, 0.5 * (tot - b_t)))

        f1_out, f2_out = apply_bidirectional_valve_overflow(f1, f2, (lo1, hi1), (lo2, hi2))
        if f2_out < self.cfg.instrument.fa2_zero_seat_m3h:
            f1_out = float(np.clip(f1_out + f2_out, lo1, hi1))
            f2_out = 0.0
        self._prev_fa1, self._prev_fa2 = f1_out, f2_out
        return f1_out, f2_out


class SplitBaselineController:
    """2D dual-valve wrapper pairing any 1D baseline controller with `DualValveSplitter`."""

    def __init__(
        self,
        inner_ctrl,
        cfg: LeachBenchmarkConfig,
        *,
        crew_bias_m3h: float = 56.0,
        k_m3_bias: float = 0.0,
        slow_drift_sigma_m3h: float = 6.0,
    ):
        self.inner = inner_ctrl
        self.cfg = cfg
        self.splitter = DualValveSplitter(
            cfg,
            crew_bias_m3h=crew_bias_m3h,
            k_m3_bias=k_m3_bias,
            slow_drift_sigma_m3h=slow_drift_sigma_m3h,
        )

    @property
    def last_interlocked(self) -> bool:
        return bool(getattr(self.inner, "last_interlocked", False))

    def reset(self, *, seed: int = 0) -> None:
        self.inner.reset(seed=int(seed))
        self.splitter.reset(seed=int(seed) + 7919)

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        self.inner.observe_minute(obs_1min)
        self.splitter.observe_minute(obs_1min)

    def bumpless_init(
        self,
        fa_cmd0: float | Sequence[float] | np.ndarray,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
        dt_min_ref: int = 5,
    ) -> None:
        arr = np.asarray(fa_cmd0, dtype=np.float64).reshape(-1)
        if arr.size >= 2:
            f1_0, f2_0 = float(arr[0]), float(arr[1])
            tot0 = f1_0 + f2_0
        else:
            tot0 = float(arr[0])
            f1_0 = self.cfg.plant.alpha_acid_nom * tot0
            f2_0 = tot0 - f1_0
        if warmup_obs_1min_seq is not None:
            for o in warmup_obs_1min_seq:
                self.splitter.observe_minute(o)
        self.inner.bumpless_init(tot0, obs_1min, warmup_obs_1min_seq, dt_min_ref=dt_min_ref)
        self.splitter.bumpless_init(f1_0, f2_0, obs_1min)

    def decide(self, obs_1min: dict[str, np.ndarray], dt_min: int = 5) -> np.ndarray:
        tot_cmd = float(self.inner.decide(obs_1min, dt_min=dt_min))
        f1, f2 = self.splitter.split(tot_cmd, dt_min=dt_min)
        if hasattr(self.inner, "_prev_cmd"):
            self.inner._prev_cmd = float(f1 + f2)
        return np.array([f1, f2], dtype=np.float32)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        self.observe_minute(obs)
        return self.decide(obs, dt_min=1)


# ==============================================================================
# Canonical Unified V2.1-2D Workshop Crew Behavior Pool (Shared by Cut-Head,
# Preview Campaigns, and Formal Offline Dataset Collection)
# ==============================================================================

BEHAVIOR_ROLES_2D: tuple[str, ...] = (
    "static_ff_acidic",
    "static_ff_balanced",
    "spatial_trim_ff",
    "manual_attentive",
    "manual_coarse",
    "ind_pid_fallback",
)


@dataclass
class ShiftSpec2D:
    role: str
    crew_tag: str
    keep_prev_instance: bool
    ff_scale: float
    target_ph: float
    fb_gain: float
    ff_tau_min: float
    manual_interval_min: int
    manual_attention: float
    manual_quant_m3h: float
    ind_gain_mult: float
    ind_ki_mult: float
    crew_bias_m3h: float
    k_m3_bias: float
    sp_wave_scale_ph: float
    pe_fast_sigma_m3h: float
    pe_diff_sigma_m3h: float


def sample_shift_spec_2d(role: str, crew_tag: str, rng: np.random.Generator, *, keep_prev: bool = False) -> ShiftSpec2D:
    """Sample heterogeneous workshop crew parameters (wide ff_scale [0.925, 1.075] + diverse M3 spatial habits)."""
    crew_b = float(rng.uniform(44.0, 78.0))
    if role == "static_ff_acidic":
        # Acid-leaning ratio card + over-reliance on Tank-1# primary valve (k_m3 >= 0)
        return ShiftSpec2D(
            role=role,
            crew_tag=crew_tag,
            keep_prev_instance=keep_prev,
            ff_scale=float(rng.uniform(1.018, 1.072)),
            target_ph=float(rng.uniform(3.155, 3.198)),
            fb_gain=float(rng.uniform(0.95, 1.18)),
            ff_tau_min=float(rng.uniform(8.0, 13.0)),
            manual_interval_min=14,
            manual_attention=0.78,
            manual_quant_m3h=3.0,
            ind_gain_mult=1.0,
            ind_ki_mult=1.0,
            crew_bias_m3h=crew_b + 4.0,
            k_m3_bias=float(rng.uniform(0.20, 1.35)),
            sp_wave_scale_ph=0.042,
            pe_fast_sigma_m3h=1.45,
            pe_diff_sigma_m3h=4.6,
        )
    if role == "static_ff_balanced":
        # Lean/conservative ratio card + M3-spatial-blind split (k_m3 ~ 0)
        return ShiftSpec2D(
            role=role,
            crew_tag=crew_tag,
            keep_prev_instance=keep_prev,
            ff_scale=float(rng.uniform(0.928, 0.992)),
            target_ph=float(rng.uniform(3.205, 3.255)),
            fb_gain=float(rng.uniform(0.92, 1.15)),
            ff_tau_min=float(rng.uniform(8.0, 13.0)),
            manual_interval_min=14,
            manual_attention=0.78,
            manual_quant_m3h=3.0,
            ind_gain_mult=1.0,
            ind_ki_mult=1.0,
            crew_bias_m3h=crew_b,
            k_m3_bias=float(rng.uniform(-0.25, 0.45)),
            sp_wave_scale_ph=0.040,
            pe_fast_sigma_m3h=1.40,
            pe_diff_sigma_m3h=4.5,
        )
    if role == "spatial_trim_ff":
        # Experienced spatial-trim crew (~20%): routes M3 fast demand to 2# valve (k_m3 < 0 -> in-sample RL coverage!)
        # Still subject to unmeasured Cf/beta_sol mismatch via static ff_scale != true ratio!
        return ShiftSpec2D(
            role=role,
            crew_tag=crew_tag,
            keep_prev_instance=keep_prev,
            ff_scale=float(rng.choice([rng.uniform(0.940, 0.985), rng.uniform(1.015, 1.060)])),
            target_ph=float(rng.uniform(3.185, 3.235)),
            fb_gain=float(rng.uniform(1.00, 1.22)),
            ff_tau_min=float(rng.uniform(6.5, 10.5)),
            manual_interval_min=12,
            manual_attention=0.82,
            manual_quant_m3h=2.5,
            ind_gain_mult=1.0,
            ind_ki_mult=1.0,
            crew_bias_m3h=float(rng.uniform(40.0, 66.0)),
            k_m3_bias=float(rng.uniform(-2.35, -1.25)),
            sp_wave_scale_ph=0.036,
            pe_fast_sigma_m3h=1.35,
            pe_diff_sigma_m3h=4.8,
        )
    if role == "manual_attentive":
        return ShiftSpec2D(
            role=role,
            crew_tag=crew_tag,
            keep_prev_instance=keep_prev,
            ff_scale=float(rng.uniform(0.945, 1.045)),
            target_ph=float(rng.uniform(3.175, 3.230)),
            fb_gain=1.0,
            ff_tau_min=10.0,
            manual_interval_min=int(rng.integers(8, 12)),
            manual_attention=float(rng.uniform(0.78, 0.90)),
            manual_quant_m3h=float(rng.choice([2.0, 2.5, 3.0])),
            ind_gain_mult=1.0,
            ind_ki_mult=1.0,
            crew_bias_m3h=crew_b,
            k_m3_bias=float(rng.uniform(-1.30, 0.50)),
            sp_wave_scale_ph=0.035,
            pe_fast_sigma_m3h=1.20,
            pe_diff_sigma_m3h=4.0,
        )
    if role == "manual_coarse":
        return ShiftSpec2D(
            role=role,
            crew_tag=crew_tag,
            keep_prev_instance=keep_prev,
            ff_scale=float(rng.uniform(0.925, 1.065)),
            target_ph=float(rng.uniform(3.160, 3.240)),
            fb_gain=1.0,
            ff_tau_min=10.0,
            manual_interval_min=int(rng.integers(11, 16)),
            manual_attention=float(rng.uniform(0.68, 0.80)),
            manual_quant_m3h=float(rng.choice([2.5, 3.0, 3.5])),
            ind_gain_mult=1.0,
            ind_ki_mult=1.0,
            crew_bias_m3h=crew_b + 5.0,
            k_m3_bias=float(rng.uniform(0.40, 1.55)),
            sp_wave_scale_ph=0.038,
            pe_fast_sigma_m3h=1.15,
            pe_diff_sigma_m3h=3.8,
        )
    if role == "ind_pid_fallback":
        return ShiftSpec2D(
            role=role,
            crew_tag=crew_tag,
            keep_prev_instance=keep_prev,
            ff_scale=1.0,
            target_ph=float(rng.uniform(3.185, 3.240)),
            fb_gain=1.0,
            ff_tau_min=10.0,
            manual_interval_min=11,
            manual_attention=0.80,
            manual_quant_m3h=3.0,
            ind_gain_mult=float(rng.uniform(1.05, 1.32)),
            ind_ki_mult=float(rng.uniform(0.90, 1.18)),
            crew_bias_m3h=crew_b,
            k_m3_bias=0.0,
            sp_wave_scale_ph=0.034,
            pe_fast_sigma_m3h=1.35,
            pe_diff_sigma_m3h=3.8,
        )
    raise ValueError(f"Unknown 2D shift role: {role}")


def build_workshop_2d_schedule(seed: int, *, n_kept_shifts: int = 15) -> tuple[ShiftSpec2D, list[ShiftSpec2D], str]:
    """Build Shift 0 (for 4h cut-head) + `n_kept_shifts` x 8h workshop schedule from a single deterministic seed."""
    rng = np.random.default_rng(int(seed) * 104729 + 202612)
    is_long_auto = (int(seed) % 10) in (2, 6, 9)
    total_slots = 1 + max(1, int(n_kept_shifts))

    if is_long_auto:
        specs: list[ShiftSpec2D] = []
        s = 0
        while s < total_slots:
            run_len = min(total_slots - s, int(rng.integers(3, 6)))
            auto_role = str(
                rng.choice(
                    ["static_ff_acidic", "static_ff_balanced", "spatial_trim_ff"],
                    p=[0.39, 0.36, 0.25],
                )
            )
            base_sp = sample_shift_spec_2d(auto_role, "DCS连续自动", rng, keep_prev=False)
            specs.append(base_sp)
            for k in range(1, run_len):
                cont_sp = copy.deepcopy(base_sp)
                cont_sp.keep_prev_instance = True
                if k % 2 == 0:
                    cont_sp.ff_scale = float(np.clip(cont_sp.ff_scale + rng.normal(0.0, 0.015), 0.920, 1.080))
                specs.append(cont_sp)
            s += run_len
            if s < total_slots and float(rng.random()) < 0.72:
                int_role = str(
                    rng.choice(["manual_attentive", "manual_coarse", "ind_pid_fallback"], p=[0.48, 0.30, 0.22])
                )
                specs.append(sample_shift_spec_2d(int_role, "人工/联锁接管", rng, keep_prev=False))
                s += 1
        all_s = specs[:total_slots]
        return all_s[0], all_s[1:], "跨天连续投自动周"

    crew_roles_pool = [
        ("static_ff_acidic", "static_ff_balanced", "manual_attentive"),
        ("static_ff_acidic", "spatial_trim_ff", "manual_coarse"),
        ("static_ff_balanced", "spatial_trim_ff", "manual_attentive"),
        ("static_ff_acidic", "static_ff_balanced", "spatial_trim_ff"),
        ("static_ff_acidic", "manual_attentive", "manual_coarse"),
        ("spatial_trim_ff", "static_ff_balanced", "manual_coarse"),
    ]
    c_roles = list(crew_roles_pool[int(rng.integers(0, len(crew_roles_pool)))])
    rng.shuffle(c_roles)
    crew_names = ["甲班", "乙班", "丙班"]
    crew_base = [sample_shift_spec_2d(c_roles[c], crew_names[c], rng, keep_prev=False) for c in range(3)]

    start_crew = int(rng.integers(0, 3))
    all_s = []
    for s in range(total_slots):
        c_idx = (start_crew + s) % 3
        sp = copy.deepcopy(crew_base[c_idx])
        sp.ff_scale = float(np.clip(sp.ff_scale + rng.normal(0.0, 0.012), 0.920, 1.080))
        sp.target_ph = float(np.clip(sp.target_ph + rng.normal(0.0, 0.010), 3.150, 3.275))
        sp.crew_bias_m3h = float(np.clip(sp.crew_bias_m3h + rng.normal(0.0, 4.0), 38.0, 86.0))
        all_s.append(sp)

    n_fb = int(rng.choice([0, 1], p=[0.62, 0.38]))
    if n_fb > 0 and total_slots >= 4:
        fb_slots = rng.choice(np.arange(2, total_slots), size=n_fb, replace=False)
        for sl in fb_slots:
            all_s[int(sl)] = sample_shift_spec_2d("ind_pid_fallback", "联锁退化PID", rng, keep_prev=False)

    return all_s[0], all_s[1:], "甲乙丙三班倒轮换周"


def instantiate_shift_inner_2d(sp: ShiftSpec2D, base_cfg: LeachBenchmarkConfig):
    c = copy.deepcopy(base_cfg)
    if sp.role in ("static_ff_acidic", "static_ff_balanced", "spatial_trim_ff"):
        c.controller.v21_static_ff_mode = True
        return FeedforwardPIDController(
            c,
            style="medium",
            exploration=False,
            target_ph_override=sp.target_ph,
            ff_scale_override=sp.ff_scale,
            fb_gain_override=sp.fb_gain,
            static_ff_tau_min=sp.ff_tau_min,
        )
    if sp.role in ("manual_attentive", "manual_coarse"):
        c.controller.manual_check_interval_min = sp.manual_interval_min
        c.controller.manual_ff_attention = sp.manual_attention
        c.controller.manual_quant_step_m3h = sp.manual_quant_m3h
        sp_bias = sp.target_ph - (c.controller.target_ph + c.controller.v21_sp_lean_ph)
        return ManualOperatorController(c, target_bias_ph=sp_bias, ff_scale_override=sp.ff_scale)
    if sp.role == "ind_pid_fallback":
        sp_bias = sp.target_ph - (c.controller.target_ph + c.controller.v21_sp_lean_ph)
        return IndustrialPIDController(
            c,
            target_bias_ph=sp_bias,
            exploration=False,
            gain_mult=sp.ind_gain_mult,
            ki_mult=sp.ind_ki_mult,
        )
    raise ValueError(sp.role)


class WorkshopBehaviorScheduler2D:
    """Stateful, zero-chatter 2D workshop crew behavior controller across cut-head + kept campaign.

    Guarantees:
      1. 100% shared distribution across `t in [0, 4h)` cut-head (Shift 0) and `t in [4h, 124h)` (Shifts 1..15);
      2. Bumpless splitter handover (`handover_to_crew`) at 8h boundaries — zero artificial 1-step valve slams;
      3. Setpoint-modulated + fast zero-mean PE (`_prev_cmd` synced) — never cancelled out by PI integrator;
      4. Differential split exploration routed strictly inside `DualValveSplitter.split(..., b_ext=...)` — zero hysteresis tear!
    """

    def __init__(
        self,
        cfg: LeachBenchmarkConfig,
        seed: int,
        *,
        cut_head_steps: int | None = None,
        kept_episode_steps: int | None = None,
        shift_steps: int = 96,
    ):
        self.cfg = copy.deepcopy(cfg)
        self.seed = int(seed)
        mc = self.cfg.multi_rate
        self.dt_min = int(mc.decision_minutes)
        self.cut_steps = int(mc.cut_head_steps if cut_head_steps is None else cut_head_steps)
        self.kept_steps = int(mc.episode_steps if kept_episode_steps is None else kept_episode_steps)
        self.shift_steps = max(1, int(shift_steps))
        n_kept_shifts = max(1, math.ceil(self.kept_steps / float(self.shift_steps)))

        self.cut_spec, self.shift_specs, self.week_sched_desc = build_workshop_2d_schedule(
            self.seed, n_kept_shifts=n_kept_shifts
        )
        total_sup_steps = self.cut_steps + self.kept_steps + 4
        total_mins = total_sup_steps * self.dt_min + 10

        rng_pe = np.random.default_rng(self.seed * 65537 + 99)
        sp_1m = smooth_second_order_drift(
            rng_pe, total_mins, tau_ou_min=52.0, tau_smooth_min=22.0, sigma=0.026, bounds=(-0.052, 0.052)
        )
        fast_1m = smooth_second_order_drift(
            rng_pe, total_mins, tau_ou_min=14.0, tau_smooth_min=6.0, sigma=1.65, bounds=(-2.8, 2.8)
        )
        dif_1m = smooth_second_order_drift(
            rng_pe, total_mins, tau_ou_min=38.0, tau_smooth_min=16.0, sigma=6.2, bounds=(-11.5, 11.5)
        )
        self._sp_wave = sp_1m[: total_sup_steps * self.dt_min : self.dt_min]
        self._fast_wave = fast_1m[: total_sup_steps * self.dt_min : self.dt_min]
        self._dif_wave = dif_1m[: total_sup_steps * self.dt_min : self.dt_min]

        self.active_spec: ShiftSpec2D = self.cut_spec
        self.inner_ctrl = instantiate_shift_inner_2d(self.active_spec, self.cfg)
        self.inner_ctrl.reset(seed=self.seed * 131 + 7)
        self.splitter = DualValveSplitter(
            self.cfg,
            crew_bias_m3h=self.active_spec.crew_bias_m3h,
            k_m3_bias=self.active_spec.k_m3_bias,
            slow_drift_sigma_m3h=9.5,
        )
        self.splitter.reset(seed=self.seed * 197 + 23)
        self._recent_1min: list[dict[str, np.ndarray]] = []
        self._global_step = 0
        self._prev_fa2d = np.array([96.0, 44.0], dtype=np.float64)

    def _apply_sp_modulation(self, sp: ShiftSpec2D, sp_delta_ph: float) -> None:
        eff_ph = sp.target_ph + sp_delta_ph
        if isinstance(self.inner_ctrl, FeedforwardPIDController):
            self.inner_ctrl.target_ph_override = eff_ph
        elif isinstance(self.inner_ctrl, (ManualOperatorController, IndustrialPIDController)):
            base_lean = self.cfg.controller.target_ph + self.cfg.controller.v21_sp_lean_ph
            self.inner_ctrl.target_bias_ph = eff_ph - base_lean

    def init_at_cold_start(self, fa2d_init: np.ndarray, obs_1min: dict[str, np.ndarray]) -> None:
        self._global_step = 0
        self._prev_fa2d = np.asarray(fa2d_init, dtype=np.float64).reshape(2).copy()
        self._recent_1min = [obs_1min]
        self.splitter.observe_minute(obs_1min)
        self.inner_ctrl.bumpless_init(float(self._prev_fa2d.sum()), obs_1min, [obs_1min], dt_min_ref=self.dt_min)
        self.splitter.bumpless_init(float(self._prev_fa2d[0]), float(self._prev_fa2d[1]), obs_1min, b_ext0=0.0)

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        self.inner_ctrl.observe_minute(obs_1min)
        self.splitter.observe_minute(obs_1min)
        self._recent_1min.append(obs_1min)
        if len(self._recent_1min) > 120:
            self._recent_1min = self._recent_1min[-120:]

    @property
    def active_role(self) -> str:
        return self.active_spec.role

    @property
    def active_role_id(self) -> int:
        return BEHAVIOR_ROLES_2D.index(self.active_spec.role)

    def step_supervisory(self, cur_obs_1min: dict[str, np.ndarray]) -> np.ndarray:
        """Compute next 5-min `(Fa1_cmd, Fa2_cmd)` setpoint with bumpless shift handovers."""
        g = self._global_step
        ramp_env = min(1.0, float(g) / 8.0)

        # Check shift transition at k_kept == 0 (g == cut_steps) and every `shift_steps` thereafter
        if g >= self.cut_steps and ((g - self.cut_steps) % self.shift_steps == 0):
            s_idx = min(len(self.shift_specs) - 1, (g - self.cut_steps) // self.shift_steps)
            sp_new = self.shift_specs[s_idx]
            sp_mod_now = float(self._sp_wave[g]) * (sp_new.sp_wave_scale_ph / 0.040) * ramp_env
            dif_now = float(self._dif_wave[g]) * (sp_new.pe_diff_sigma_m3h / 4.5) * ramp_env

            if sp_new.keep_prev_instance and isinstance(self.inner_ctrl, FeedforwardPIDController):
                self.inner_ctrl.ff_scale_override = sp_new.ff_scale
                self._apply_sp_modulation(sp_new, sp_mod_now)
                self.inner_ctrl.bumpless_init(
                    float(self._prev_fa2d.sum()), cur_obs_1min, None, dt_min_ref=self.dt_min
                )
            else:
                self.inner_ctrl = instantiate_shift_inner_2d(sp_new, self.cfg)
                self.inner_ctrl.reset(seed=self.seed * 131 + (s_idx + 1) * 977 + 19)
                self._apply_sp_modulation(sp_new, sp_mod_now)
                self.inner_ctrl.bumpless_init(
                    float(self._prev_fa2d.sum()), cur_obs_1min, list(self._recent_1min), dt_min_ref=self.dt_min
                )
                self.splitter.handover_to_crew(
                    sp_new.crew_bias_m3h, sp_new.k_m3_bias, cur_obs_1min, b_ext0=dif_now
                )
            self.active_spec = sp_new

        sp_mod = float(self._sp_wave[g]) * (self.active_spec.sp_wave_scale_ph / 0.040) * ramp_env
        pe_fast = float(self._fast_wave[g]) * (self.active_spec.pe_fast_sigma_m3h / 1.40) * ramp_env
        pe_dif = float(self._dif_wave[g]) * (self.active_spec.pe_diff_sigma_m3h / 4.5) * ramp_env

        self._apply_sp_modulation(self.active_spec, sp_mod)
        tot_base = float(self.inner_ctrl.decide(cur_obs_1min, dt_min=self.dt_min)) + pe_fast
        f1_cmd, f2_cmd = self.splitter.split(tot_base, dt_min=self.dt_min, b_ext=pe_dif)

        # Keep inner controller's slew-rate reference synced to actual dual-valve sum (zero windup fighting!)
        if hasattr(self.inner_ctrl, "_prev_cmd"):
            self.inner_ctrl._prev_cmd = float(f1_cmd + f2_cmd)

        self._prev_fa2d = np.array([f1_cmd, f2_cmd], dtype=np.float64)
        self._global_step += 1
        return np.array([f1_cmd, f2_cmd], dtype=np.float32)


# ==============================================================================
# V2.2-2D Causally Independent 3-Tier Behavior Pool & Calibrated Reference Roles
# ==============================================================================

BEHAVIOR_ROLES_V22: tuple[str, ...] = (
    "poor_step_lag",
    "medium_static_ff",
    "good_spatial_ff",
)
BEHAVIOR_SHARES_V22: tuple[float, float, float] = (0.35, 0.40, 0.25)


@dataclass
class ShiftSpecV22:
    role: str
    crew_bias_m3h: float
    ff_scale: float
    k_m3_bias: float
    check_interval_range_min: tuple[int, int] = (25, 35)
    deadband_low: float = 3.05
    deadband_high: float = 3.45
    quant_step_m3h: float = 4.5


class PoorStepLag2DController:
    """V2.2 Tier-0 (`poor_step_lag` / `Manual_5m`): deadzone valve-lock, 25-35m checks, ignores liquid & M3, big steps."""

    def __init__(
        self,
        cfg: LeachBenchmarkConfig,
        *,
        crew_bias_m3h: float = 58.4,
        deadband_low: float = 2.94,
        deadband_high: float = 3.56,
        check_interval_range_min: tuple[int, int] = (40, 56),
        quant_step_m3h: float = 5.0,
        step_gain_m3h_per_ph: float = 22.0,
        base_step_m3h: float = 6.8,
    ):
        self.cfg = cfg
        self.deadband_low = float(deadband_low)
        self.deadband_high = float(deadband_high)
        self.check_interval_range_min = (int(check_interval_range_min[0]), int(check_interval_range_min[1]))
        self.quant_step_m3h = float(quant_step_m3h)
        self.step_gain_m3h_per_ph = float(step_gain_m3h_per_ph)
        self.base_step_m3h = float(base_step_m3h)

        self.splitter = DualValveSplitter(
            cfg,
            crew_bias_m3h=crew_bias_m3h,
            k_m3_bias=0.0,
            fast_route_fa2=0.50,
            slow_drift_sigma_m3h=0.0,
        )
        self.rng = np.random.default_rng(0)
        self._held_fa2d = np.array(
            [
                cfg.plant.alpha_acid_nom * cfg.plant.fa_nom_m3h,
                (1.0 - cfg.plant.alpha_acid_nom) * cfg.plant.fa_nom_m3h,
            ],
            dtype=np.float32,
        )
        self._minutes_until_check = 30
        self._elapsed_since_check = 0
        self._wait_after_step_min = 0
        self._last_step_dir = 0
        self.last_locked = True
        self.last_interlocked = False

    def reset(self, *, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.splitter.reset(seed=int(seed) + 7919)
        pc = self.cfg.plant
        self._held_fa2d = np.array(
            [pc.alpha_acid_nom * pc.fa_nom_m3h, (1.0 - pc.alpha_acid_nom) * pc.fa_nom_m3h],
            dtype=np.float32,
        )
        self._minutes_until_check = int(self.rng.integers(self.check_interval_range_min[0], self.check_interval_range_min[1] + 1))
        self._elapsed_since_check = 0
        self._wait_after_step_min = 0
        self._last_step_dir = 0
        self.last_locked = True
        self.last_interlocked = False

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        self.splitter.observe_minute(obs_1min)

    def bumpless_init(
        self,
        fa_cmd0: float | Sequence[float] | np.ndarray,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
        dt_min_ref: int = 5,
    ) -> None:
        del dt_min_ref
        if warmup_obs_1min_seq is not None:
            for o in warmup_obs_1min_seq:
                self.splitter.observe_minute(o)
        else:
            self.splitter.observe_minute(obs_1min)

        arr = np.asarray(fa_cmd0, dtype=np.float64).reshape(-1)
        pc = self.cfg.plant
        if arr.size >= 2:
            f1_0, f2_0 = float(arr[0]), float(arr[1])
        else:
            tot0 = float(arr[0])
            f1_0 = pc.alpha_acid_nom * tot0
            f2_0 = tot0 - f1_0
        self._held_fa2d = np.array([f1_0, f2_0], dtype=np.float32)
        self.splitter.bumpless_init(f1_0, f2_0, obs_1min)
        self._elapsed_since_check = 0
        self._wait_after_step_min = 0
        self._last_step_dir = 0
        self._minutes_until_check = int(self.rng.integers(self.check_interval_range_min[0], self.check_interval_range_min[1] + 1))
        self.last_locked = True

    def decide(self, obs_1min: dict[str, np.ndarray], dt_min: int = 5) -> np.ndarray:
        hist = obs_1min["history"]
        ph3 = float(hist[-1, 0])
        ph_prev = float(np.mean(hist[-12:-6, 0])) if hist.shape[0] >= 12 else float(hist[0, 0])
        dph_dt = (ph3 - ph_prev) / 7.5
        step_m = int(max(1, dt_min))
        self._elapsed_since_check += step_m
        self._minutes_until_check -= step_m
        if self._wait_after_step_min > 0:
            self._wait_after_step_min = max(0, self._wait_after_step_min - step_m)
        self.last_interlocked = False

        # Pure total-flow lock inside deadzone [3.04, 3.46] (while relaxing any inherited M3/crew split smoothly)
        if self.deadband_low <= ph3 <= self.deadband_high:
            self.last_locked = True
            self._last_step_dir = 0
            if abs(self.splitter._offset2_fast) > 1.2:
                f1_r, f2_r = self.splitter.split(float(self._held_fa2d.sum()), dt_min=step_m, b_ext=0.0)
                self._held_fa2d = np.array([f1_r, f2_r], dtype=np.float32)
            return self._held_fa2d.copy()

        # Realistic human operator:
        #   1) Only checks screen every 30-42 min (unless severe runaway pH < 2.55 or > 3.95);
        #   2) After turning valve, waits 75-95 min for 3-tank cascade response instead of double-stacking steps
        #      inside the 98-min dead time (unless pH is still worsening rapidly in the same direction);
        #   3) Holds valve if pH is already clearly recovering back toward 3.25!
        need_dir = 1 if ph3 > self.deadband_high else -1
        recovering = (need_dir > 0 and dph_dt < -0.0020) or (need_dir < 0 and dph_dt > 0.0020)
        severe_worsening = (ph3 > 3.72 and dph_dt > 0.0035) or (ph3 < 2.75 and dph_dt < -0.0035)

        if recovering:
            self.last_locked = True
            return self._held_fa2d.copy()

        if self._wait_after_step_min > 0 and (need_dir == self._last_step_dir) and (not severe_worsening):
            self.last_locked = True
            return self._held_fa2d.copy()

        emergency = (ph3 < 2.55 or ph3 > 3.95) and (self._elapsed_since_check >= 25) and (not recovering)
        if self._minutes_until_check > 0 and not emergency:
            self.last_locked = True
            return self._held_fa2d.copy()

        self.last_locked = False
        self._elapsed_since_check = 0
        lo_i, hi_i = self.check_interval_range_min
        self._minutes_until_check = int(self.rng.integers(lo_i, hi_i + 1))

        # Cautious/coarse manual step adjustment (strictly ignores Fsup, Fmix, and M3; zero multi-cycle bang-bang!)
        pc = self.cfg.plant
        tot_prev = float(self._held_fa2d.sum())
        if ph3 > self.deadband_high:
            excess = ph3 - self.deadband_high
            raw_step = self.base_step_m3h + self.step_gain_m3h_per_ph * excess
        else:
            excess = self.deadband_low - ph3
            raw_step = -(self.base_step_m3h + self.step_gain_m3h_per_ph * excess)
            if ph3 < 2.68:
                raw_step -= 3.5
                self.last_interlocked = True

        q = max(1.0, self.quant_step_m3h)
        step_q = float(np.clip(round(raw_step / q) * q, -22.0, 22.0))
        if abs(step_q) < q:
            step_q = math.copysign(q, raw_step)
        new_tot = float(np.clip(tot_prev + step_q, pc.fa_min_m3h, pc.fa_max_m3h))
        f1, f2 = self.splitter.split(new_tot, dt_min=step_m, b_ext=0.0)
        self._held_fa2d = np.array([f1, f2], dtype=np.float32)
        self._wait_after_step_min = int(self.rng.integers(75, 96))
        self._last_step_dir = need_dir
        return self._held_fa2d.copy()

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        self.observe_minute(obs)
        return self.decide(obs, dt_min=1)


class SkilledManualEventFF2DController:
    """Skilled event-triggered manual operator (15-25m check, +/-0.18 deadzone, immediate |dM_tot|>=3.8 t/h FF).

    Key differences from `PoorStepLag2DController`:
      1. Tighter in-band comfort deadzone `target_ph +/- 0.18` (`[3.07, 3.43]` vs `[2.94, 3.56]`);
      2. Faster routine inspection interval `15-25 min` (vs `40-56 min`) with shorter post-step wait `45-65 min`;
      3. Event-triggered immediate feedforward: whenever smoothed total calcine shifts by `|dM_tot| >= 3.8 t/h`
         relative to the last action anchor, immediately applies accurate nominal stoichiometric feedforward
         (`ff_scale = 1.0`, `M1 + M2 + 0.81*M3`, plus partial liquid attention) WITHOUT waiting for the next check;
      4. Tighter crew split bias (`crew_bias_m3h = 54.0`, mild `k_m3_bias = -1.2`, `fast_route_fa2 = 0.60`),
         more accurate stoichiometric feedforward, and larger decisive valve step sizes (`base=9.0`, `gain=36.0`,
         feedback clip `+/-32 m3/h`, event FF clip `+/-36 m3/h`).
    """

    def __init__(
        self,
        cfg: LeachBenchmarkConfig,
        *,
        crew_bias_m3h: float = 54.0,
        k_m3_bias: float = -1.2,
        deadband_half_ph: float = 0.18,
        check_interval_range_min: tuple[int, int] = (15, 25),
        wait_after_step_range_min: tuple[int, int] = (45, 65),
        m_tot_event_thr_th: float = 3.8,
        ff_scale: float = 1.00,
        liq_ff_attention: float = 0.60,
        quant_step_m3h: float = 5.0,
        base_step_m3h: float = 9.0,
        step_gain_m3h_per_ph: float = 36.0,
        max_fb_step_m3h: float = 32.0,
        max_ff_step_m3h: float = 36.0,
    ):
        self.cfg = cfg
        tgt = float(cfg.controller.target_ph)
        self.deadband_low = tgt - float(deadband_half_ph)
        self.deadband_high = tgt + float(deadband_half_ph)
        self.check_interval_range_min = (int(check_interval_range_min[0]), int(check_interval_range_min[1]))
        self.wait_after_step_range_min = (int(wait_after_step_range_min[0]), int(wait_after_step_range_min[1]))
        self.m_tot_event_thr_th = float(m_tot_event_thr_th)
        self.ff_scale = float(ff_scale)
        self.liq_ff_attention = float(liq_ff_attention)
        self.quant_step_m3h = float(quant_step_m3h)
        self.base_step_m3h = float(base_step_m3h)
        self.step_gain_m3h_per_ph = float(step_gain_m3h_per_ph)
        self.max_fb_step_m3h = float(max_fb_step_m3h)
        self.max_ff_step_m3h = float(max_ff_step_m3h)
        self.gamma_m, self.k_sup, self.k_mix = _nominal_ff_coefficients(cfg)

        self.splitter = DualValveSplitter(
            cfg,
            crew_bias_m3h=float(crew_bias_m3h),
            k_m3_bias=float(k_m3_bias),
            fast_route_fa2=0.60,
            tau_relax_min=42.0,
            slow_drift_sigma_m3h=0.0,
        )
        self.rng = np.random.default_rng(0)
        self._held_fa2d = np.array(
            [
                cfg.plant.alpha_acid_nom * cfg.plant.fa_nom_m3h,
                (1.0 - cfg.plant.alpha_acid_nom) * cfg.plant.fa_nom_m3h,
            ],
            dtype=np.float32,
        )
        self._flows_init = False
        self._m1_f = 22.5
        self._m2_f = 18.5
        self._m3_f = 0.0
        self._fsup_f = cfg.plant.fsup_nom_m3h
        self._fmix_f = cfg.plant.fmix_nom_m3h
        self._m1_anc = self._m1_f
        self._m2_anc = self._m2_f
        self._m3_anc = self._m3_f
        self._fsup_anc = self._fsup_f
        self._fmix_anc = self._fmix_f

        self._minutes_until_check = 20
        self._elapsed_since_check = 0
        self._wait_after_step_min = 0
        self._last_step_dir = 0
        self.last_locked = True
        self.last_interlocked = False
        self.last_action_reason = "hold"
        self.event_ff_count = 0
        self.periodic_fb_count = 0

    def reset(self, *, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))
        self.splitter.reset(seed=int(seed) + 7919)
        pc = self.cfg.plant
        self._held_fa2d = np.array(
            [pc.alpha_acid_nom * pc.fa_nom_m3h, (1.0 - pc.alpha_acid_nom) * pc.fa_nom_m3h],
            dtype=np.float32,
        )
        self._flows_init = False
        lo_i, hi_i = self.check_interval_range_min
        self._minutes_until_check = int(self.rng.integers(lo_i, hi_i + 1))
        self._elapsed_since_check = 0
        self._wait_after_step_min = 0
        self._last_step_dir = 0
        self.last_locked = True
        self.last_interlocked = False
        self.last_action_reason = "hold"
        self.event_ff_count = 0
        self.periodic_fb_count = 0

    def _sync_anchors(self) -> None:
        self._m1_anc = self._m1_f
        self._m2_anc = self._m2_f
        self._m3_anc = self._m3_f
        self._fsup_anc = self._fsup_f
        self._fmix_anc = self._fmix_f

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        self.splitter.observe_minute(obs_1min)
        cur = obs_1min["history"][-1]
        if cur.shape[0] >= 8:
            m1, m2, m3, fsup, fmix = float(cur[3]), float(cur[4]), float(cur[5]), float(cur[6]), float(cur[7])
        else:
            m1, m2, m3, fsup, fmix = float(cur[3]), float(cur[4]), 0.0, float(cur[5]), float(cur[6])
        if not self._flows_init:
            self._m1_f, self._m2_f, self._m3_f = m1, m2, m3
            self._fsup_f, self._fmix_f = fsup, fmix
            self._sync_anchors()
            self._flows_init = True
        else:
            # Fast 3-min EMA rejects belt-scale white noise while detecting ore shifts within minutes
            a_f = 1.0 - math.exp(-1.0 / 3.0)
            self._m1_f += a_f * (m1 - self._m1_f)
            self._m2_f += a_f * (m2 - self._m2_f)
            self._m3_f += a_f * (m3 - self._m3_f)
            self._fsup_f += a_f * (fsup - self._fsup_f)
            self._fmix_f += a_f * (fmix - self._fmix_f)

    def bumpless_init(
        self,
        fa_cmd0: float | Sequence[float] | np.ndarray,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
        dt_min_ref: int = 5,
    ) -> None:
        del dt_min_ref
        if warmup_obs_1min_seq is not None:
            for o in warmup_obs_1min_seq:
                self.observe_minute(o)
        else:
            self.observe_minute(obs_1min)
        self._sync_anchors()

        arr = np.asarray(fa_cmd0, dtype=np.float64).reshape(-1)
        pc = self.cfg.plant
        if arr.size >= 2:
            f1_0, f2_0 = float(arr[0]), float(arr[1])
        else:
            tot0 = float(arr[0])
            f1_0 = pc.alpha_acid_nom * tot0
            f2_0 = tot0 - f1_0
        self._held_fa2d = np.array([f1_0, f2_0], dtype=np.float32)
        self.splitter.bumpless_init(f1_0, f2_0, obs_1min)
        self._elapsed_since_check = 0
        self._wait_after_step_min = 0
        self._last_step_dir = 0
        lo_i, hi_i = self.check_interval_range_min
        self._minutes_until_check = int(self.rng.integers(lo_i, hi_i + 1))
        self.last_locked = True
        self.last_interlocked = False
        self.last_action_reason = "hold"

    def decide(self, obs_1min: dict[str, np.ndarray], dt_min: int = 5) -> np.ndarray:
        if not self._flows_init:
            self.observe_minute(obs_1min)
        hist = obs_1min["history"]
        ph3 = float(hist[-1, 0])
        ph_prev = float(np.mean(hist[-12:-6, 0])) if hist.shape[0] >= 12 else float(hist[0, 0])
        dph_dt = (ph3 - ph_prev) / 7.5
        step_m = int(max(1, dt_min))
        self._elapsed_since_check += step_m
        self._minutes_until_check -= step_m
        if self._wait_after_step_min > 0:
            self._wait_after_step_min = max(0, self._wait_after_step_min - step_m)
        self.last_interlocked = False

        pc = self.cfg.plant
        tot_prev = float(self._held_fa2d.sum())
        lo_i, hi_i = self.check_interval_range_min

        # ------------------------------------------------------------------
        # 1) EVENT-TRIGGERED IMMEDIATE RESPONSE on total-ore shift |dM_tot| >= 3.8 t/h
        #    (bypasses periodic inspection timer & feedback cooldown!)
        # ------------------------------------------------------------------
        dm_tot = (self._m1_f + self._m2_f + self._m3_f) - (self._m1_anc + self._m2_anc + self._m3_anc)
        if abs(dm_tot) >= self.m_tot_event_thr_th:
            dm_eff = (
                (self._m1_f - self._m1_anc)
                + (self._m2_f - self._m2_anc)
                + 0.81 * (self._m3_f - self._m3_anc)
            )
            dfsup = self._fsup_f - self._fsup_anc
            dfmix = self._fmix_f - self._fmix_anc
            raw_ff = (
                self.ff_scale * self.gamma_m * dm_eff
                - self.liq_ff_attention * (self.k_sup * dfsup + self.k_mix * dfmix)
            )
            # Round to crisp 1.0 m3/h operator DCS entry (decisive large step up to +/-max_ff_step_m3h)
            step_ff = float(np.clip(round(raw_ff), -self.max_ff_step_m3h, self.max_ff_step_m3h))
            new_tot = float(np.clip(tot_prev + step_ff, pc.fa_min_m3h, pc.fa_max_m3h))
            f1, f2 = self.splitter.split(new_tot, dt_min=step_m, b_ext=0.0)
            self._held_fa2d = np.array([f1, f2], dtype=np.float32)
            self._sync_anchors()
            self._elapsed_since_check = 0
            self._minutes_until_check = int(self.rng.integers(lo_i, hi_i + 1))
            self.last_locked = False
            self.last_action_reason = "event_m_tot_ff"
            self.event_ff_count += 1
            return self._held_fa2d.copy()

        # ------------------------------------------------------------------
        # 2) In-band comfort deadzone [3.07, 3.43] (target_ph +/- 0.18): hold valve steady
        # ------------------------------------------------------------------
        if self.deadband_low <= ph3 <= self.deadband_high:
            self.last_locked = True
            self.last_action_reason = "hold"
            self._last_step_dir = 0
            if abs(self.splitter._offset2_fast) > 1.2:
                f1_r, f2_r = self.splitter.split(tot_prev, dt_min=step_m, b_ext=0.0)
                self._held_fa2d = np.array([f1_r, f2_r], dtype=np.float32)
            return self._held_fa2d.copy()

        # ------------------------------------------------------------------
        # 3) Periodic 15-25 min skilled operator pH feedback with larger decisive steps
        # ------------------------------------------------------------------
        need_dir = 1 if ph3 > self.deadband_high else -1
        recovering = (need_dir > 0 and dph_dt < -0.0022) or (need_dir < 0 and dph_dt > 0.0022)
        severe_worsening = (ph3 > 3.62 and dph_dt > 0.0028) or (ph3 < 2.84 and dph_dt < -0.0028)

        if recovering:
            self.last_locked = True
            self.last_action_reason = "hold"
            return self._held_fa2d.copy()

        if self._wait_after_step_min > 0 and (need_dir == self._last_step_dir) and (not severe_worsening):
            self.last_locked = True
            self.last_action_reason = "hold"
            return self._held_fa2d.copy()

        emergency = (ph3 < 2.75 or ph3 > 3.78) and (self._elapsed_since_check >= 15) and (not recovering)
        if self._minutes_until_check > 0 and not emergency:
            self.last_locked = True
            self.last_action_reason = "hold"
            return self._held_fa2d.copy()

        self.last_locked = False
        self.last_action_reason = "periodic_fb"
        self.periodic_fb_count += 1
        self._elapsed_since_check = 0
        self._minutes_until_check = int(self.rng.integers(lo_i, hi_i + 1))

        # Include subtle residual ore/liquid drift compensation + decisive larger feedback step
        if ph3 > self.deadband_high:
            excess = ph3 - self.deadband_high
            raw_step = self.base_step_m3h + self.step_gain_m3h_per_ph * excess
        else:
            excess = self.deadband_low - ph3
            raw_step = -(self.base_step_m3h + self.step_gain_m3h_per_ph * excess)
            if ph3 < 2.80:
                raw_step -= 4.0
                self.last_interlocked = True

        # Add any sub-threshold (<3.8 t/h) accumulated feed drift on the same manual intervention
        dm_eff_res = (
            (self._m1_f - self._m1_anc)
            + (self._m2_f - self._m2_anc)
            + 0.81 * (self._m3_f - self._m3_anc)
        )
        dfsup_res = self._fsup_f - self._fsup_anc
        dfmix_res = self._fmix_f - self._fmix_anc
        ff_trim = (
            self.ff_scale * self.gamma_m * dm_eff_res
            - self.liq_ff_attention * (self.k_sup * dfsup_res + self.k_mix * dfmix_res)
        )
        raw_step += float(np.clip(ff_trim, -12.0, 12.0))

        q = max(1.0, self.quant_step_m3h)
        step_q = float(np.clip(round(raw_step / q) * q, -self.max_fb_step_m3h, self.max_fb_step_m3h))
        if abs(step_q) < q:
            step_q = math.copysign(q, raw_step)

        new_tot = float(np.clip(tot_prev + step_q, pc.fa_min_m3h, pc.fa_max_m3h))
        b_ext_m = float(np.clip(-18.0 * (ph3 - self.cfg.controller.target_ph), -12.0, 12.0))
        f1, f2 = self.splitter.split(new_tot, dt_min=step_m, b_ext=b_ext_m)
        self._held_fa2d = np.array([f1, f2], dtype=np.float32)
        self._sync_anchors()
        lo_w, hi_w = self.wait_after_step_range_min
        self._wait_after_step_min = int(self.rng.integers(lo_w, hi_w + 1))
        self._last_step_dir = need_dir
        return self._held_fa2d.copy()

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        self.observe_minute(obs)
        return self.decide(obs, dt_min=1)


class MediumStaticFF2DController:
    """V2.2 Tier-1 (`medium_static_ff` / `StaticFFPID_5m`): nominal Cf=170/beta=0.91 static FF + slow Ki + fixed split."""

    def __init__(
        self,
        cfg: LeachBenchmarkConfig,
        *,
        crew_bias_m3h: float = 58.4,
        ff_scale: float = 1.0,
        kp: float = 14.2,
        ki: float = 0.092,
        kd: float = 96.0,
        int_deadband_ph: float = 0.035,
    ):
        c_loc = copy.deepcopy(cfg)
        c_loc.controller.v21_static_ff_mode = True
        c_loc.controller.v21_sp_lean_ph = 0.0
        c_loc.controller.ff_kp = float(kp)
        c_loc.controller.ff_ki = float(ki)
        c_loc.controller.ff_kd = float(kd)
        c_loc.controller.ff_g_fb = 1.0
        c_loc.controller.ff_ki_scale = 1.0
        c_loc.controller.ff_ctrl_deadband_ph = float(int_deadband_ph)
        c_loc.controller.slew_up_m3h_per_min = 4.2
        c_loc.controller.slew_down_m3h_per_min = 4.8
        self.cfg = c_loc
        self.inner = FeedforwardPIDController(
            c_loc,
            style="medium",
            exploration=False,
            ff_scale_override=float(ff_scale),
            static_ff_tau_min=12.0,
        )
        self.splitter = DualValveSplitter(
            c_loc,
            crew_bias_m3h=float(crew_bias_m3h),
            k_m3_bias=0.0,
            fast_route_fa2=0.50,
            slow_drift_sigma_m3h=0.0,
        )
        self.last_locked = False

    @property
    def last_interlocked(self) -> bool:
        return bool(self.inner.last_interlocked)

    def reset(self, *, seed: int = 0) -> None:
        self.inner.reset(seed=int(seed))
        self.splitter.reset(seed=int(seed) + 7919)

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        self.inner.observe_minute(obs_1min)
        self.splitter.observe_minute(obs_1min)

    def bumpless_init(
        self,
        fa_cmd0: float | Sequence[float] | np.ndarray,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
        dt_min_ref: int = 5,
    ) -> None:
        arr = np.asarray(fa_cmd0, dtype=np.float64).reshape(-1)
        if arr.size >= 2:
            f1_0, f2_0 = float(arr[0]), float(arr[1])
        else:
            tot0 = float(arr[0])
            f1_0 = self.cfg.plant.alpha_acid_nom * tot0
            f2_0 = tot0 - f1_0
        if warmup_obs_1min_seq is not None:
            for o in warmup_obs_1min_seq:
                self.splitter.observe_minute(o)
        self.inner.bumpless_init(f1_0 + f2_0, obs_1min, warmup_obs_1min_seq, dt_min_ref=dt_min_ref)
        self.splitter.bumpless_init(f1_0, f2_0, obs_1min)

    def decide(self, obs_1min: dict[str, np.ndarray], dt_min: int = 5) -> np.ndarray:
        tot_cmd = float(self.inner.decide(obs_1min, dt_min=dt_min))
        f1, f2 = self.splitter.split(tot_cmd, dt_min=dt_min, b_ext=0.0)
        self.inner._prev_cmd = float(f1 + f2)
        return np.array([f1, f2], dtype=np.float32)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        self.observe_minute(obs)
        return self.decide(obs, dt_min=1)


class GoodSpatialFF2DController:
    """V2.2 Tier-2 (`good_spatial_ff`): damped fast PI + liquid FF + active M3 split + Fa2 priority trim (|e|>0.10).

    Uses ZERO privileged truth (nominal Cf=170, beta_sol=0.91 only).
    """

    def __init__(
        self,
        cfg: LeachBenchmarkConfig,
        *,
        crew_bias_m3h: float = 52.0,
        k_m3_bias: float = -2.95,
        ff_scale: float = 1.0,
        kp: float = 18.5,
        ki: float = 0.135,
        kd: float = 88.0,
        fa2_err_threshold: float = 0.09,
        fa2_err_gain_m3h: float = 26.0,
    ):
        c_loc = copy.deepcopy(cfg)
        c_loc.controller.v21_static_ff_mode = False  # Enables residence-aligned M1/M2/M3/Fsup/Fmix dynamic FF
        c_loc.controller.v21_sp_lean_ph = 0.0
        c_loc.controller.ff_kp = float(kp)
        c_loc.controller.ff_ki = float(ki)
        c_loc.controller.ff_kd = float(kd)
        c_loc.controller.ff_g_fb = 1.0
        c_loc.controller.ff_ki_scale = 1.0
        c_loc.controller.ff_ctrl_deadband_ph = 0.014
        c_loc.controller.slew_up_m3h_per_min = 3.2
        c_loc.controller.slew_down_m3h_per_min = 4.2
        self.cfg = c_loc
        self.fa2_err_threshold = float(fa2_err_threshold)
        self.fa2_err_gain_m3h = float(fa2_err_gain_m3h)

        self.inner = FeedforwardPIDController(
            c_loc,
            style="medium",
            exploration=False,
            ff_scale_override=float(ff_scale),
        )
        self.splitter = DualValveSplitter(
            c_loc,
            crew_bias_m3h=float(crew_bias_m3h),
            k_m3_bias=float(k_m3_bias),
            fast_route_fa2=0.66,
            tau_relax_min=38.0,
            slow_drift_sigma_m3h=0.0,
        )
        self._b_err_smooth = 0.0
        self._prev_fa2d_out = np.array(
            [
                c_loc.plant.alpha_acid_nom * c_loc.plant.fa_nom_m3h,
                (1.0 - c_loc.plant.alpha_acid_nom) * c_loc.plant.fa_nom_m3h,
            ],
            dtype=np.float64,
        )
        self.last_locked = False

    @property
    def last_interlocked(self) -> bool:
        return bool(self.inner.last_interlocked)

    def _err_fa2_bias(self, obs_1min: dict[str, np.ndarray]) -> float:
        ph3 = float(obs_1min["history"][-1, 0])
        err = ph3 - self.cfg.controller.target_ph
        if abs(err) <= self.fa2_err_threshold:
            return 0.0
        excess = math.copysign(abs(err) - self.fa2_err_threshold, err)
        # Negative b_ext shifts flow toward Fa2 (err > +0.09 -> add Fa2 fast; err < -0.09 -> cut Fa2 fast)
        return float(np.clip(-self.fa2_err_gain_m3h * excess, -18.0, 18.0))

    def reset(self, *, seed: int = 0) -> None:
        self.inner.reset(seed=int(seed))
        self.splitter.reset(seed=int(seed) + 7919)
        self._b_err_smooth = 0.0
        pc = self.cfg.plant
        self._prev_fa2d_out = np.array(
            [pc.alpha_acid_nom * pc.fa_nom_m3h, (1.0 - pc.alpha_acid_nom) * pc.fa_nom_m3h],
            dtype=np.float64,
        )

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        self.inner.observe_minute(obs_1min)
        self.splitter.observe_minute(obs_1min)

    def bumpless_init(
        self,
        fa_cmd0: float | Sequence[float] | np.ndarray,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
        dt_min_ref: int = 5,
    ) -> None:
        arr = np.asarray(fa_cmd0, dtype=np.float64).reshape(-1)
        if arr.size >= 2:
            f1_0, f2_0 = float(arr[0]), float(arr[1])
        else:
            tot0 = float(arr[0])
            f1_0 = self.cfg.plant.alpha_acid_nom * tot0
            f2_0 = tot0 - f1_0
        if warmup_obs_1min_seq is not None:
            for o in warmup_obs_1min_seq:
                self.splitter.observe_minute(o)
        cur = obs_1min["history"][-1]
        pc = self.cfg.plant
        q_nom = pc.fa_nom_m3h + pc.fsup_nom_m3h + pc.fmix_nom_m3h
        q_meas = float(cur[1] + cur[2] + cur[6] + cur[7])
        self.inner.fb_gain_override = float(np.clip(q_meas / max(200.0, q_nom), 1.00, 1.55))
        self.inner.bumpless_init(f1_0 + f2_0, obs_1min, warmup_obs_1min_seq, dt_min_ref=dt_min_ref)
        self._b_err_smooth = self._err_fa2_bias(obs_1min)
        self.splitter.bumpless_init(f1_0, f2_0, obs_1min, b_ext0=self._b_err_smooth)
        self._prev_fa2d_out = np.array([f1_0, f2_0], dtype=np.float64)
        if self.splitter._m3_f > 1.5:
            # Do not suppress M3 -> Fa2 active spatial split for 38 min when taking over from fixed-split crews
            self.splitter._offset2_fast = max(self.splitter._offset2_fast, -2.5)

    def decide(self, obs_1min: dict[str, np.ndarray], dt_min: int = 5) -> np.ndarray:
        cur = obs_1min["history"][-1]
        pc = self.cfg.plant
        q_nom = pc.fa_nom_m3h + pc.fsup_nom_m3h + pc.fmix_nom_m3h
        q_meas = float(cur[1] + cur[2] + cur[6] + cur[7])
        # High-throughput feedback gain boost in R3/R4b (compensates 1/Q CSTR dilution without attenuating R2)
        self.inner.fb_gain_override = float(np.clip(q_meas / max(200.0, q_nom), 1.00, 1.55))
        tot_cmd = float(self.inner.decide(obs_1min, dt_min=dt_min))
        b_err_raw = self._err_fa2_bias(obs_1min)
        alpha_be = 0.55 if dt_min >= 4 else 0.18
        self._b_err_smooth += alpha_be * (b_err_raw - self._b_err_smooth)
        f1, f2 = self.splitter.split(tot_cmd, dt_min=dt_min, b_ext=self._b_err_smooth)

        # Gentle per-valve rate limiter during continuous operation (preserves clean zero-seat transitions)
        max_dv = 14.0 if dt_min >= 4 else 4.0
        p1, p2 = float(self._prev_fa2d_out[0]), float(self._prev_fa2d_out[1])
        is_zero_transition = (f2 < 0.5) != (p2 < 0.5)
        if not is_zero_transition:
            f1 = float(np.clip(f1, p1 - max_dv, p1 + max_dv))
            f2 = float(np.clip(f2, p2 - max_dv, p2 + max_dv))
            f1, f2 = apply_bidirectional_valve_overflow(f1, f2, pc.fa1_bounds_m3h, pc.fa2_bounds_m3h)
            if f2 < self.cfg.instrument.fa2_zero_seat_m3h:
                f1 = float(np.clip(f1 + f2, pc.fa1_bounds_m3h[0], pc.fa1_bounds_m3h[1]))
                f2 = 0.0
            self.splitter._prev_fa1, self.splitter._prev_fa2 = f1, f2

        self._prev_fa2d_out = np.array([f1, f2], dtype=np.float64)
        self.inner._prev_cmd = float(f1 + f2)
        return np.array([f1, f2], dtype=np.float32)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        self.observe_minute(obs)
        return self.decide(obs, dt_min=1)


def sample_shift_spec_v22(role: str, rng: np.random.Generator) -> ShiftSpecV22:
    """Sample causally independent V2.2 shift parameters (stationary per-shift crew_bias for wide 2D split coverage, zero sp_wave)."""
    if role == "poor_step_lag":
        # Upgraded skilled event-triggered manual operator (15-25m check, +/-0.18 deadzone, |dM_tot|>=3.8 immediate FF,
        # tighter crew split bias, accurate stoichiometric FF, larger decisive valve steps).
        return ShiftSpecV22(
            role=role,
            crew_bias_m3h=float(rng.uniform(46.0, 62.0)),
            ff_scale=float(rng.uniform(0.985, 1.015)),
            k_m3_bias=float(rng.uniform(-1.6, -0.8)),
            check_interval_range_min=(15, 25),
            deadband_low=3.07,
            deadband_high=3.43,
            quant_step_m3h=float(rng.choice([5.0, 5.5, 6.0])),
        )
    if role == "medium_static_ff":
        return ShiftSpecV22(
            role=role,
            crew_bias_m3h=float(rng.uniform(30.0, 74.0)),
            ff_scale=float(rng.uniform(0.975, 1.025)),
            k_m3_bias=0.0,
        )
    if role == "good_spatial_ff":
        return ShiftSpecV22(
            role=role,
            crew_bias_m3h=float(rng.uniform(34.0, 62.0)),
            ff_scale=float(rng.uniform(0.990, 1.010)),
            k_m3_bias=float(rng.uniform(-3.45, -2.45)),
        )
    raise ValueError(f"Unknown V2.2 behavior role: {role}")


def instantiate_v22_role_controller(spec: ShiftSpecV22, cfg: LeachBenchmarkConfig):
    if spec.role == "poor_step_lag":
        return SkilledManualEventFF2DController(
            cfg,
            crew_bias_m3h=spec.crew_bias_m3h,
            k_m3_bias=spec.k_m3_bias,
            deadband_half_ph=0.5 * (spec.deadband_high - spec.deadband_low),
            check_interval_range_min=spec.check_interval_range_min,
            ff_scale=spec.ff_scale,
            quant_step_m3h=spec.quant_step_m3h,
        )
    if spec.role == "medium_static_ff":
        return MediumStaticFF2DController(
            cfg,
            crew_bias_m3h=spec.crew_bias_m3h,
            ff_scale=spec.ff_scale,
        )
    if spec.role == "good_spatial_ff":
        return GoodSpatialFF2DController(
            cfg,
            crew_bias_m3h=spec.crew_bias_m3h,
            k_m3_bias=spec.k_m3_bias,
            ff_scale=spec.ff_scale,
        )
    raise ValueError(f"Unknown V2.2 behavior role: {spec.role}")


def build_workshop_v22_schedule(seed: int, *, n_kept_shifts: int = 15) -> list[ShiftSpecV22]:
    """Sample balanced 8h shift roster strictly from shift seed (exact 35/40/25 expectation, independent of regimes)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 20261206, 888]))
    n_tot = max(1, int(n_kept_shifts))
    if n_tot == 15:
        # Exact unbiased marginal expectation: poor=5.25/15 (35%), medium=6.0/15 (40%), good=3.75/15 (25%)
        n_med = 6
        n_poor = 6 if float(rng.random()) < 0.25 else 5
        n_good = 15 - n_med - n_poor
        roles = (["poor_step_lag"] * n_poor) + (["medium_static_ff"] * n_med) + (["good_spatial_ff"] * n_good)
        rng.shuffle(roles)
    else:
        roles = [str(rng.choice(BEHAVIOR_ROLES_V22, p=BEHAVIOR_SHARES_V22)) for _ in range(n_tot)]
    return [sample_shift_spec_v22(r, rng) for r in roles]


class WorkshopBehaviorSchedulerV22:
    """V2.2-2D 3-tier 8h shift behavior scheduler with low-frequency C1 persistent excitation & smooth shift handovers.

    Design invariants:
      1. 8h (96-step) shift roster depends ONLY on `seed` (causally independent of `RegimeWeekGenerator`).
      2. Smooth 20-min (4-step) convex handover blend at every 8h shift boundary (zero sudden shift cliffs).
      3. `poor_step_lag` stays 100% locked inside deadband / between operator checks (zero exploration noise).
      4. `medium_static_ff` & `good_spatial_ff` add low-frequency C1-smooth persistent excitation matched to the
         60-100 min 3-tank CSTR time constant (co-directional total drift tau=34m + ultra-slow split drift tau=72m)
         paired with a DCS anti-chatter setpoint hold deadzone, masking differential noise when `Fa2_cmd < 1.5`.
    """

    def __init__(
        self,
        cfg: LeachBenchmarkConfig,
        seed: int,
        *,
        kept_episode_steps: int | None = None,
        shift_steps: int = 96,
        exploration: bool = True,
        tau_exp_min: float = 21.0,
        tau_smooth_min: float = 3.8,
        sigma_tot_m3h: float = 5.2,
        clip_tot_m3h: float = 10.0,
        tau_diff_min: float = 27.0,
        tau_diff_smooth_min: float = 5.2,
        sigma_diff_m3h: float = 6.2,
        clip_diff_m3h: float = 12.0,
        hold_dz_good_m3h: float = 1.35,
        hold_dz_med_m3h: float = 1.48,
        handover_blend_steps: int = 4,
    ):
        self.cfg = copy.deepcopy(cfg)
        self.seed = int(seed)
        mc = self.cfg.multi_rate
        self.dt_min = int(mc.decision_minutes)
        self.kept_steps = int(mc.episode_steps if kept_episode_steps is None else kept_episode_steps)
        self.shift_steps = max(1, int(shift_steps))
        self.exploration = bool(exploration)
        self.tau_exp_min = float(max(1.0, tau_exp_min))
        self.tau_smooth_min = float(max(1.0, tau_smooth_min))
        self.sigma_tot = float(sigma_tot_m3h)
        self.clip_tot = float(clip_tot_m3h)
        self.tau_diff_min = float(max(1.0, tau_diff_min))
        self.tau_diff_smooth_min = float(max(1.0, tau_diff_smooth_min))
        self.sigma_diff = float(sigma_diff_m3h)
        self.clip_diff = float(clip_diff_m3h)
        self.hold_dz_good = float(max(0.0, hold_dz_good_m3h))
        self.hold_dz_med = float(max(0.0, hold_dz_med_m3h))
        self.handover_blend_steps = max(1, int(handover_blend_steps))

        n_shifts = max(1, math.ceil(self.kept_steps / float(self.shift_steps)))
        self.shift_specs = build_workshop_v22_schedule(self.seed, n_kept_shifts=n_shifts)
        self.active_spec: ShiftSpecV22 = self.shift_specs[0]
        self.role_ctrl = instantiate_v22_role_controller(self.active_spec, self.cfg)
        self.role_ctrl.reset(seed=self.seed * 131 + 17)

        self.rng_exp = np.random.default_rng(self.seed * 65537 + 313)
        self._e_tot_ou = 0.0
        self._e_tot = 0.0
        self._e_diff_ou = 0.0
        self._e_diff = 0.0
        self._recent_1min: list[dict[str, np.ndarray]] = []
        self._step_in_kept = 0
        self._prev_base_fa2d = np.array(
            [
                self.cfg.plant.alpha_acid_nom * self.cfg.plant.fa_nom_m3h,
                (1.0 - self.cfg.plant.alpha_acid_nom) * self.cfg.plant.fa_nom_m3h,
            ],
            dtype=np.float64,
        )
        self._prev_out_fa2d = self._prev_base_fa2d.copy()
        self._handover_from_fa2d = self._prev_out_fa2d.copy()
        self._handover_rem = 0
        self.last_interlocked = False

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
            n_shifts = max(1, math.ceil(self.kept_steps / float(self.shift_steps)))
            self.shift_specs = build_workshop_v22_schedule(self.seed, n_kept_shifts=n_shifts)
        self.active_spec = self.shift_specs[0]
        self.role_ctrl = instantiate_v22_role_controller(self.active_spec, self.cfg)
        self.role_ctrl.reset(seed=self.seed * 131 + 17)
        self.rng_exp = np.random.default_rng(self.seed * 65537 + 313)
        self._e_tot_ou = 0.0
        self._e_tot = 0.0
        self._e_diff_ou = 0.0
        self._e_diff = 0.0
        self._recent_1min = []
        self._step_in_kept = 0
        self._handover_rem = 0
        self.last_interlocked = False

    @property
    def active_role(self) -> str:
        return self.active_spec.role

    @property
    def active_role_id(self) -> int:
        return BEHAVIOR_ROLES_V22.index(self.active_spec.role)

    def init_at_cold_start(
        self,
        fa2d_init: Sequence[float] | np.ndarray,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
    ) -> None:
        self._step_in_kept = 0
        self._e_tot_ou = 0.0
        self._e_tot = 0.0
        self._e_diff_ou = 0.0
        self._e_diff = 0.0
        arr = np.asarray(fa2d_init, dtype=np.float64).reshape(-1)
        if arr.size >= 2:
            f1_0, f2_0 = float(arr[0]), float(arr[1])
        else:
            tot0 = float(arr[0])
            f1_0 = self.cfg.plant.alpha_acid_nom * tot0
            f2_0 = tot0 - f1_0
        self._prev_base_fa2d = np.array([f1_0, f2_0], dtype=np.float64)
        self._prev_out_fa2d = self._prev_base_fa2d.copy()
        self._handover_from_fa2d = self._prev_out_fa2d.copy()
        self._handover_rem = 0
        seq = list(warmup_obs_1min_seq) if warmup_obs_1min_seq is not None else [obs_1min]
        self._recent_1min = seq[-120:]
        self.active_spec = self.shift_specs[0]
        self.role_ctrl = instantiate_v22_role_controller(self.active_spec, self.cfg)
        self.role_ctrl.reset(seed=self.seed * 131 + 17)
        self.role_ctrl.bumpless_init(self._prev_base_fa2d, obs_1min, self._recent_1min, dt_min_ref=self.dt_min)

    def bumpless_init(
        self,
        fa_cmd0: float | Sequence[float] | np.ndarray,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
        dt_min_ref: int = 5,
    ) -> None:
        del dt_min_ref
        self.init_at_cold_start(np.asarray(fa_cmd0, dtype=np.float64), obs_1min, warmup_obs_1min_seq)

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        self.role_ctrl.observe_minute(obs_1min)
        self._recent_1min.append(obs_1min)
        if len(self._recent_1min) > 120:
            self._recent_1min = self._recent_1min[-120:]

    def _step_ar1_exploration(self, dt_min: int) -> tuple[float, float]:
        if not self.exploration:
            return 0.0, 0.0
        dt_f = float(max(1, dt_min))
        # C1-smooth 2nd-order OU persistent excitation (eliminates 5-min white-noise sawtooth & anti-phase chatter)
        rho_t = math.exp(-dt_f / self.tau_exp_min)
        inn_t = math.sqrt(max(0.0, 1.0 - rho_t * rho_t))
        self._e_tot_ou = float(
            np.clip(
                rho_t * self._e_tot_ou + self.rng_exp.normal(0.0, self.sigma_tot * inn_t),
                -self.clip_tot,
                self.clip_tot,
            )
        )
        a_t = 1.0 - math.exp(-dt_f / self.tau_smooth_min)
        self._e_tot = float(np.clip(self._e_tot + a_t * (self._e_tot_ou - self._e_tot), -self.clip_tot, self.clip_tot))

        rho_d = math.exp(-dt_f / self.tau_diff_min)
        inn_d = math.sqrt(max(0.0, 1.0 - rho_d * rho_d))
        self._e_diff_ou = float(
            np.clip(
                rho_d * self._e_diff_ou + self.rng_exp.normal(0.0, self.sigma_diff * inn_d),
                -self.clip_diff,
                self.clip_diff,
            )
        )
        a_d = 1.0 - math.exp(-dt_f / self.tau_diff_smooth_min)
        self._e_diff = float(np.clip(self._e_diff + a_d * (self._e_diff_ou - self._e_diff), -self.clip_diff, self.clip_diff))
        return self._e_tot, self._e_diff

    def decide(self, cur_obs_1min: dict[str, np.ndarray], dt_min: int = 5) -> np.ndarray:
        k = self._step_in_kept
        if k > 0 and (k % self.shift_steps == 0):
            s_idx = min(len(self.shift_specs) - 1, k // self.shift_steps)
            sp_new = self.shift_specs[s_idx]
            was_poor = self.active_spec.role == "poor_step_lag"
            self.role_ctrl = instantiate_v22_role_controller(sp_new, self.cfg)
            self.role_ctrl.reset(seed=self.seed * 131 + (s_idx + 1) * 977 + 19)
            if hasattr(self.role_ctrl, "inner"):
                self.role_ctrl.inner._handover_from_poor = was_poor
            self.role_ctrl.bumpless_init(self._prev_out_fa2d, cur_obs_1min, self._recent_1min, dt_min_ref=dt_min)
            if hasattr(self.role_ctrl, "inner"):
                self.role_ctrl.inner._handover_from_poor = False
            self.active_spec = sp_new
            self._handover_from_fa2d = self._prev_out_fa2d.copy()
            self._handover_rem = self.handover_blend_steps if sp_new.role != "poor_step_lag" else 0

        base_fa2d = np.asarray(self.role_ctrl.decide(cur_obs_1min, dt_min=dt_min), dtype=np.float64)
        self._prev_base_fa2d = base_fa2d.copy()
        self.last_interlocked = bool(getattr(self.role_ctrl, "last_interlocked", False))

        # Pure valve lock on `poor_step_lag` inside deadzone / between operator checks
        if self.active_spec.role == "poor_step_lag":
            self._e_tot_ou *= 0.85
            self._e_tot *= 0.85
            self._e_diff_ou *= 0.85
            self._e_diff *= 0.85
            self._prev_out_fa2d = base_fa2d.copy()
            self._step_in_kept += 1
            return base_fa2d.astype(np.float32)

        e_tot, e_diff = self._step_ar1_exploration(dt_min)
        pc = self.cfg.plant
        lo1, hi1 = pc.fa1_bounds_m3h
        lo2, hi2 = pc.fa2_bounds_m3h

        if not self.exploration:
            f1_out, f2_out = float(base_fa2d[0]), float(base_fa2d[1])
        else:
            f1_b, f2_b = float(base_fa2d[0]), float(base_fa2d[1])
            m1_now = float(cur_obs_1min["history"][-1, 3])
            f1_floor = max(lo1, (float(self.cfg.multi_rate.fa1_min_acid_ore_ratio) + 0.05) * m1_now)
            max_r2 = float(self.cfg.multi_rate.fa2_split_comfort_max)

            # Protect Fa2 zero-seating when base Fa2_cmd < 1.5 m3/h
            if f2_b < 1.5:
                f1_raw = f1_b + e_tot
                f2_raw = 0.0 if f2_b < self.cfg.instrument.fa2_zero_seat_m3h else f2_b
            else:
                f1_raw = f1_b + 0.5 * e_tot + 0.5 * e_diff
                f2_raw = f2_b + 0.5 * e_tot - 0.5 * e_diff
                tot_raw = max(1.0, f1_raw + f2_raw)
                if f2_raw > max_r2 * tot_raw:
                    sh = f2_raw - max_r2 * tot_raw
                    f2_raw -= sh
                    f1_raw += sh
                if f1_raw < f1_floor and (f1_raw + f2_raw) > f1_floor:
                    nd = min(f1_floor - f1_raw, max(0.0, f2_raw))
                    f1_raw += nd
                    f2_raw -= nd

            f1_out, f2_out = apply_bidirectional_valve_overflow(f1_raw, f2_raw, (lo1, hi1), (lo2, hi2))
            if f2_out < self.cfg.instrument.fa2_zero_seat_m3h:
                f1_out = float(np.clip(f1_out + f2_out, lo1, hi1))
                f2_out = 0.0

        # Smooth 20-min convex shift handover blend (eliminates >10 m3/h cliffs at 8h boundaries)
        if self._handover_rem > 0:
            step_idx = self.handover_blend_steps - self._handover_rem + 1
            w_new = float(step_idx) / float(self.handover_blend_steps)
            h1, h2 = float(self._handover_from_fa2d[0]), float(self._handover_from_fa2d[1])
            f1_out = (1.0 - w_new) * h1 + w_new * f1_out
            if not (f2_out < 0.5 and h2 < 0.5):
                f2_out = (1.0 - w_new) * h2 + w_new * f2_out
                if f2_out < self.cfg.instrument.fa2_zero_seat_m3h:
                    f1_out = float(np.clip(f1_out + f2_out, lo1, hi1))
                    f2_out = 0.0
            self._handover_rem -= 1

        # Realistic DCS anti-chatter setpoint hold deadzone (staircase release without 5-min sawtooth!)
        if self.exploration:
            hold_dz = self.hold_dz_good if self.active_spec.role == "good_spatial_ff" else self.hold_dz_med
            if abs(f1_out - float(self._prev_out_fa2d[0])) < hold_dz:
                f1_out = float(self._prev_out_fa2d[0])
            if f2_out > 0.0 and float(self._prev_out_fa2d[1]) > 0.0 and abs(f2_out - float(self._prev_out_fa2d[1])) < hold_dz:
                f2_out = float(self._prev_out_fa2d[1])

        self._prev_out_fa2d = np.array([f1_out, f2_out], dtype=np.float64)
        self._step_in_kept += 1
        return np.array([f1_out, f2_out], dtype=np.float32)

    def step_supervisory(self, cur_obs_1min: dict[str, np.ndarray]) -> np.ndarray:
        return self.decide(cur_obs_1min, dt_min=self.dt_min)


# ===========================================================================
# V2.5 Homologous Single-Knob Confounded Behavior & Industrial Off-Log U_t
# ===========================================================================

V25_UT_DIM: int = 8
V25_UT_NAMES: tuple[str, ...] = (
    "c_h1_tit_gl",
    "c_h1_err_gl",
    "ph2_tit",
    "ph2_err",
    "tit_age_hr",
    "delta_fa_lab_hat",
    "lab_age_2hr",
    "u_offlog_smooth",
)


def _project_v25_safe_dual_split(
    fa1: float,
    fa2: float,
    m1_th: float,
    cfg: LeachBenchmarkConfig,
) -> tuple[float, float]:
    """Project (Fa1, Fa2) onto physical valve bounds, Tank-1# anti-sludge guard & Tank-2# comfort cap."""
    pc = cfg.plant
    mc = cfg.multi_rate
    lo1, hi1 = pc.fa1_bounds_m3h
    lo2, hi2 = pc.fa2_bounds_m3h
    tot = float(np.clip(fa1 + fa2, lo1 + lo2, hi1 + hi2))

    f1_min = max(lo1, (float(mc.fa1_min_acid_ore_ratio) + 0.04) * max(10.0, float(m1_th)))
    f2_max = min(hi2, float(mc.fa2_split_comfort_max - 0.01) * tot)

    f1_c = float(np.clip(fa1, f1_min, hi1))
    f2_c = float(np.clip(tot - f1_c, lo2, f2_max))
    if (f1_c + f2_c) < tot - 1e-6:
        f1_c = float(np.clip(tot - f2_c, f1_min, hi1))
    if f2_c < float(cfg.instrument.fa2_zero_seat_m3h):
        f1_c = float(np.clip(f1_c + f2_c, f1_min, hi1))
        f2_c = 0.0
    return f1_c, f2_c


class OffLogLimsSimulatorV25:
    """Industrial off-log workshop assay & pre-tank sampling simulator (`U_t`, 8D causal vector).

    Combines two realistic smelter off-log information sources unavailable in the online 160D DCS table:
      1. Periodic pre-tank 1#/2# manual sampling (`T_tit=30m`, turnaround `tau_tit=5m`) compared
         against an internal zero-leakage nominal-chemistry reference plant (`ref_plant`);
      2. Lagged feed lab assay (`T_lab=60m`, turnaround `tau_lab=20m`) on `(Cf, beta_sol, Csup)`.
    Applies a causal 1st-order low-pass filter (`tau_smooth=12m`) so 5-min incremental RL actions
    carry smooth, continuous confounding rather than ZOH-sparse 1-step spikes.
    """

    def __init__(
        self,
        cfg: LeachBenchmarkConfig,
        seed: int,
        *,
        w_pre: float = 0.78,
        w_lab: float = 0.22,
        comp_gain: float = 0.68,
        k_t1_buf: float = 1.55,
        k_t2_ph: float = 22.0,
    ):
        self.cfg = copy.deepcopy(cfg)
        dc = self.cfg.disturbance
        self.seed = int(seed)
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, 20261211, 251]))
        self.t_tit_min = max(5, int(getattr(dc, "v25_tit_interval_min", 30)))
        self.tau_tit_min = max(1, int(getattr(dc, "v25_tit_delay_min", 5)))
        self.t_lab_min = max(10, int(getattr(dc, "v25_lab_interval_min", 60)))
        self.tau_lab_min = max(1, int(getattr(dc, "v25_lab_delay_min", 20)))
        self.tau_smooth_min = max(1.0, float(getattr(dc, "v25_offlog_smooth_tau_min", 12.0)))

        self.w_pre = float(w_pre)
        self.w_lab = float(w_lab)
        self.comp_gain = float(comp_gain)
        self.k_t1_buf = float(k_t1_buf)
        self.k_t2_ph = float(k_t2_ph)

        self.ref_plant = ZhuyeThreeTankPlant(self.cfg.plant)
        self._buf_len = max(self.tau_tit_min, self.tau_lab_min) + 10
        self._hist_true: list[tuple[float, float, float, float, float]] = []
        self._hist_ref: list[tuple[float, float]] = []
        self._min_idx = 0

        # Filtered observable feed trackers (strictly causal)
        self._m1_f = 22.5
        self._m2_f = 18.5
        self._m3_f = 0.0
        self._fsup_f = 285.0
        self._fmix_f = 135.0
        self._fa1_f = 95.6

        # Latched off-log assay states
        self._next_tit_min = 0
        self._last_tit_min = 0
        self._c_h1_tit = 13.6
        self._c_h1_err = 0.0
        self._ph2_tit = 2.58
        self._ph2_err = 0.0
        self._u_pre_raw = 0.0

        self._next_lab_min = 0
        self._last_lab_min = 0
        self._cf_lab = float(self.cfg.plant.cf_nom_gl)
        self._beta_lab = float(self.cfg.plant.beta_sol_nom)
        self._csup_lab = float(self.cfg.plant.csup_nom_gl)
        self._dfa_lab_hat = 0.0

        self._u_offlog_raw = 0.0
        self._u_offlog_smooth = 0.0

    def _nom_inputs_from_obs1m(self, obs_1min: dict[str, np.ndarray]) -> PlantStepInputs:
        pc = self.cfg.plant
        row = np.asarray(obs_1min["history"][-1], dtype=np.float64)
        return PlantStepInputs(
            fa1_m3h=float(row[1]),
            fa2_m3h=float(row[2]),
            fsup_m3h=float(row[6]),
            fmix_m3h=float(row[7]),
            m1_th=float(row[3]),
            m2_th=float(row[4]),
            m3_th=float(row[5]),
            cf_gl=pc.cf_nom_gl,
            csup_gl=pc.csup_nom_gl,
            cmix_gl=pc.cmix_nom_gl,
            beta_sol=pc.beta_sol_nom,
            temp_c=pc.temp_nom_c,
        )

    def _stoich_dfa_from_assays(self, cf_gl: float, beta_sol: float, csup_gl: float) -> float:
        pc = self.cfg.plant
        c_res = 0.81
        csup_nom_eff = pc.csup_nom_gl + pc.csup_fe_hydrolysis_equiv_gl
        nom_net = (
            pc.fa_nom_m3h * (pc.cf_nom_gl - c_res)
            + pc.fsup_nom_m3h * (csup_nom_eff - c_res)
            + pc.fmix_nom_m3h * (pc.cmix_nom_gl - c_res)
        )
        k_zn = nom_net / max(1e-6, pc.m_tot_nom_th * pc.beta_sol_nom)
        mt_eff = self._m1_f + self._m2_f + 0.86 * self._m3_f
        req_lab = (
            k_zn * float(beta_sol) * mt_eff
            - (float(csup_gl) - c_res) * self._fsup_f
            - (pc.cmix_nom_gl - c_res) * self._fmix_f
        )
        req_nom = (
            k_zn * pc.beta_sol_nom * mt_eff
            - (csup_nom_eff - c_res) * self._fsup_f
            - (pc.cmix_nom_gl - c_res) * self._fmix_f
        )
        fa_lab = req_lab / max(50.0, float(cf_gl) - c_res)
        fa_nom = req_nom / max(50.0, pc.cf_nom_gl - c_res)
        return float(np.clip(fa_lab - fa_nom, -55.0, 55.0))

    def _read_true_tuple(self, base_env) -> tuple[float, float, float, float, float]:
        ex = base_env._cur_exo
        snap = base_env.plant.inspect_state(ex.temp_true_c)
        c_h1_gl = float(base_env.plant.state[0, IDX_C_H_TOT]) * (M_H2SO4 / 2.0)
        ph2_t = float(snap["pH2_true"])
        return c_h1_gl, ph2_t, float(ex.cf_true_gl), float(ex.beta_sol_true), float(ex.csup_true_gl)

    def reset_from_env(
        self,
        base_env,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
    ) -> np.ndarray:
        seq = list(warmup_obs_1min_seq) if warmup_obs_1min_seq else [obs_1min]
        row0 = np.asarray(seq[0]["history"][-1], dtype=np.float64)
        self._fa1_f = float(row0[1])
        self._m1_f, self._m2_f, self._m3_f = float(row0[3]), float(row0[4]), float(row0[5])
        self._fsup_f, self._fmix_f = float(row0[6]), float(row0[7])

        rng0 = np.random.default_rng(0)
        snap0 = self.ref_plant.reset_to_inputs(self._nom_inputs_from_obs1m(seq[0]), rng0, jitter_std=0.0, cache_key=None)
        c_h1_r = float(self.ref_plant.state[0, IDX_C_H_TOT]) * (M_H2SO4 / 2.0)
        ph2_r = float(snap0["pH2_true"])
        for o in seq[1:]:
            row = np.asarray(o["history"][-1], dtype=np.float64)
            snap_r = self.ref_plant.step_one_minute(self._nom_inputs_from_obs1m(o))
            c_h1_r = float(self.ref_plant.state[0, IDX_C_H_TOT]) * (M_H2SO4 / 2.0)
            ph2_r = float(snap_r["pH2_true"])
            a = 0.20
            self._fa1_f += a * (float(row[1]) - self._fa1_f)
            self._m1_f += a * (float(row[3]) - self._m1_f)
            self._m2_f += a * (float(row[4]) - self._m2_f)
            self._m3_f += a * (float(row[5]) - self._m3_f)
            self._fsup_f += a * (float(row[6]) - self._fsup_f)
            self._fmix_f += a * (float(row[7]) - self._fmix_f)

        t_now = self._read_true_tuple(base_env)
        self._hist_true = [t_now] * self._buf_len
        self._hist_ref = [(c_h1_r, ph2_r)] * self._buf_len
        self._min_idx = 0
        self._last_tit_min = 0
        self._last_lab_min = 0
        self._next_tit_min = int(self.rng.integers(5, self.t_tit_min + 1))
        self._next_lab_min = int(self.rng.integers(10, self.t_lab_min + 1))

        # Initial measurement snapshot at t=0
        self._update_titration_at_lag()
        self._update_lab_at_lag()
        self._u_offlog_raw = self.comp_gain * (self.w_pre * self._u_pre_raw + self.w_lab * self._dfa_lab_hat)
        self._u_offlog_smooth = self._u_offlog_raw
        return self.get_ut_vector()

    def _update_titration_at_lag(self) -> None:
        idx = max(0, len(self._hist_true) - 1 - self.tau_tit_min)
        ch1_t, ph2_t, _, _, _ = self._hist_true[idx]
        ch1_r, ph2_r = self._hist_ref[idx]

        self._c_h1_tit = float(max(0.0, ch1_t + self.rng.normal(0.0, 0.35)))
        self._ph2_tit = float(np.clip(ph2_t + self.rng.normal(0.0, 0.025), 1.0, 4.5))
        self._c_h1_err = float(ch1_r - self._c_h1_tit)
        self._ph2_err = float(np.clip(self._ph2_tit - ph2_r, -0.80, 0.80))

        q1_m3h = max(150.0, self._fa1_f + self._fsup_f + self._fmix_f)
        u_t1 = float(np.clip(self._c_h1_err * (q1_m3h / max(50.0, self.cfg.plant.cf_nom_gl)) * self.k_t1_buf, -38.0, 38.0))
        u_t2 = float(np.clip(self._ph2_err * self.k_t2_ph, -38.0, 38.0))
        self._u_pre_raw = 0.70 * u_t1 + 0.30 * u_t2
        self._last_tit_min = self._min_idx

    def _update_lab_at_lag(self) -> None:
        idx = max(0, len(self._hist_true) - 1 - self.tau_lab_min)
        _, _, cf_t, be_t, cs_t = self._hist_true[idx]
        self._cf_lab = float(np.clip(cf_t + self.rng.normal(0.0, 1.8), 110.0, 230.0))
        self._beta_lab = float(np.clip(be_t + self.rng.normal(0.0, 0.0035), 0.78, 0.99))
        self._csup_lab = float(np.clip(cs_t + self.rng.normal(0.0, 1.0), 5.0, 55.0))
        self._dfa_lab_hat = self._stoich_dfa_from_assays(self._cf_lab, self._beta_lab, self._csup_lab)
        self._last_lab_min = self._min_idx

    def observe_minute(self, obs_1min: dict[str, np.ndarray], base_env) -> None:
        self._min_idx += 1
        row = np.asarray(obs_1min["history"][-1], dtype=np.float64)
        a = 0.20
        self._fa1_f += a * (float(row[1]) - self._fa1_f)
        self._m1_f += a * (float(row[3]) - self._m1_f)
        self._m2_f += a * (float(row[4]) - self._m2_f)
        self._m3_f += a * (float(row[5]) - self._m3_f)
        self._fsup_f += a * (float(row[6]) - self._fsup_f)
        self._fmix_f += a * (float(row[7]) - self._fmix_f)

        snap_r = self.ref_plant.step_one_minute(self._nom_inputs_from_obs1m(obs_1min))
        ch1_r = float(self.ref_plant.state[0, IDX_C_H_TOT]) * (M_H2SO4 / 2.0)
        ph2_r = float(snap_r["pH2_true"])
        self._hist_ref.append((ch1_r, ph2_r))
        if len(self._hist_ref) > self._buf_len:
            self._hist_ref.pop(0)

        self._hist_true.append(self._read_true_tuple(base_env))
        if len(self._hist_true) > self._buf_len:
            self._hist_true.pop(0)

        if self._min_idx >= self._next_tit_min:
            self._update_titration_at_lag()
            jitter = int(self.rng.integers(-3, 4))
            self._next_tit_min = self._min_idx + max(10, self.t_tit_min + jitter)

        if self._min_idx >= self._next_lab_min:
            self._update_lab_at_lag()
            jitter_l = int(self.rng.integers(-5, 6))
            self._next_lab_min = self._min_idx + max(20, self.t_lab_min + jitter_l)

        # Keep lab stoichiometric estimate aligned to current observable feeds (Fsup/M changes!)
        self._dfa_lab_hat = self._stoich_dfa_from_assays(self._cf_lab, self._beta_lab, self._csup_lab)
        self._u_offlog_raw = self.comp_gain * (self.w_pre * self._u_pre_raw + self.w_lab * self._dfa_lab_hat)

    def step_supervisory_smooth(self, dt_min: int = 5) -> tuple[float, np.ndarray]:
        alpha = 1.0 - math.exp(-float(max(1, dt_min)) / self.tau_smooth_min)
        self._u_offlog_smooth += alpha * (self._u_offlog_raw - self._u_offlog_smooth)
        return float(self._u_offlog_smooth), self.get_ut_vector()

    def get_ut_vector(self) -> np.ndarray:
        tit_age_hr = float(self._min_idx - self._last_tit_min) / 60.0
        lab_age_2hr = float(self._min_idx - self._last_lab_min) / 120.0
        return np.array(
            [
                self._c_h1_tit,
                self._c_h1_err,
                self._ph2_tit,
                self._ph2_err,
                tit_age_hr,
                self._dfa_lab_hat,
                lab_age_2hr,
                self._u_offlog_smooth,
            ],
            dtype=np.float32,
        )


@dataclass
class ShiftSpecV25:
    crew_id: int
    crew_name: str
    kp_online: float
    ki_online: float
    kd_online: float
    deadband_ph: float
    hold_dz_m3h: float
    target_ph: float
    ff_gain: float
    ff_scale: float
    crew_bias_m3h: float
    split_bias_65_m3h: float


class HomologousCascadeBehaviorV25:
    """Single homologous multi-crew industrial behavior controller with scalar confounding knob `rho in [0, 1]`.

    Design guarantees (fixing all V2.4 & V2.5-v1 failure modes):
      1. `rho=0.0` (unconfounded) and `rho=1.0` (confounded) execute the EXACT same code, 3-tier industrial
         shift roster (4/15 Skilled full-FF online PI+D + 5/15 Sluggish partial-FF + 6/15 Coarse weak-FF),
         shift RNG, move-only micro-scatter, and proportional dual-valve splitter.
      2. ZERO unconfounded `Fa2` fast-trim escape hatch (`b_err2` removed): `rho * u_offlog_smooth`
         splits proportionally across BOTH `Fa1` (65%) and `Fa2` (35%) simultaneously.
      3. ZERO artificial continuous PE excitation (Problem #4a background); realistic multi-crew skill
         heterogeneity provides clean stitchable trajectories on `D_rho00` while preventing a trivial
         BC/IQL free ride on `D_rho10`.
    """

    def __init__(
        self,
        cfg: LeachBenchmarkConfig,
        seed: int,
        *,
        rho: float = 0.0,
        kept_episode_steps: int | None = None,
        shift_steps: int = 96,
        micro_sigma_tot: float = 0.60,
        micro_sigma_diff: float = 0.45,
        handover_blend_steps: int = 3,
    ):
        self.cfg = copy.deepcopy(cfg)
        self.seed = int(seed)
        self.rho = float(rho)
        self.dt_min = int(self.cfg.multi_rate.decision_minutes)
        self.kept_steps = int(self.cfg.multi_rate.episode_steps if kept_episode_steps is None else kept_episode_steps)
        self.shift_steps = max(1, int(shift_steps))
        self.micro_sigma_tot = float(micro_sigma_tot)
        self.micro_sigma_diff = float(micro_sigma_diff)
        self.handover_blend_steps = max(1, int(handover_blend_steps))

        self.gamma_m, self.k_sup, self.k_mix = _nominal_ff_coefficients(self.cfg)
        tgt0 = float(self.cfg.controller.target_ph)

        # Deterministic 2-tier industrial shift roster strictly independent of `rho`
        rng_sh = np.random.default_rng(np.random.SeedSequence([self.seed, 20261211, 252]))
        n_shifts = max(1, math.ceil(self.kept_steps / float(self.shift_steps)))
        # Stratified 1/3 Skilled Senior (0) + 2/3 Sluggish Veteran (1) per episode (ZERO fake target/FF bias!)
        tier_pool = [0 if (i % 3 == 0) else 1 for i in range(n_shifts)]
        rng_sh.shuffle(tier_pool)

        self.shift_specs: list[ShiftSpecV25] = []
        for tier in tier_pool:
            if tier == 0:
                # Skilled Senior Crew: full observable FF + crisp online PI+D (~14-16% standalone OOB)
                spec = ShiftSpecV25(
                    crew_id=0,
                    crew_name="skilled",
                    kp_online=float(rng_sh.uniform(27.0, 32.0)),
                    ki_online=float(rng_sh.uniform(0.52, 0.64)),
                    kd_online=float(rng_sh.uniform(160.0, 200.0)),
                    deadband_ph=float(rng_sh.uniform(0.015, 0.022)),
                    hold_dz_m3h=float(rng_sh.uniform(0.45, 0.60)),
                    target_ph=tgt0 + float(rng_sh.uniform(-0.01, 0.01)),
                    ff_gain=1.0,
                    ff_scale=float(rng_sh.uniform(0.994, 1.006)),
                    crew_bias_m3h=float(rng_sh.uniform(-1.5, 1.5)),
                    split_bias_65_m3h=float(rng_sh.uniform(5.0, 12.0)),
                )
            else:
                # Sluggish Veteran Crew: clean observable FF + slow wide-deadband online integral
                spec = ShiftSpecV25(
                    crew_id=1,
                    crew_name="sluggish",
                    kp_online=float(rng_sh.uniform(10.0, 14.0)),
                    ki_online=float(rng_sh.uniform(0.09, 0.14)),
                    kd_online=float(rng_sh.uniform(30.0, 50.0)),
                    deadband_ph=float(rng_sh.uniform(0.07, 0.10)),
                    hold_dz_m3h=float(rng_sh.uniform(0.70, 0.90)),
                    target_ph=tgt0 + float(rng_sh.uniform(-0.02, 0.02)),
                    ff_gain=1.0,
                    ff_scale=float(rng_sh.uniform(0.985, 1.015)),
                    crew_bias_m3h=float(rng_sh.uniform(-4.5, 4.5)),
                    split_bias_65_m3h=float(rng_sh.uniform(4.0, 15.0)),
                )
            self.shift_specs.append(spec)
        self.active_spec = self.shift_specs[0]
        self.rng_micro = np.random.default_rng(np.random.SeedSequence([self.seed, 20261211, 253]))

        self._m1_f = 22.5
        self._m2_f = 18.5
        self._m3_f = 0.0
        self._fsup_f = 285.0
        self._fmix_f = 135.0
        self._ph3_ema = 3.25
        self._prev_ph3 = 3.25
        self._dph_ema = 0.0
        self._i3_m3h = 0.0
        self._step_in_kept = 0
        self._prev_out_fa2d = np.array(
            [
                self.cfg.plant.alpha_acid_nom * self.cfg.plant.fa_nom_m3h,
                (1.0 - self.cfg.plant.alpha_acid_nom) * self.cfg.plant.fa_nom_m3h,
            ],
            dtype=np.float64,
        )
        self._handover_from_fa2d = self._prev_out_fa2d.copy()
        self._handover_rem = 0

    def _update_filters(self, obs_1min: dict[str, np.ndarray]) -> None:
        row = np.asarray(obs_1min["history"][-1], dtype=np.float64)
        a_f = 0.22
        self._ph3_ema += 0.35 * (float(row[0]) - self._ph3_ema)
        self._m1_f += a_f * (float(row[3]) - self._m1_f)
        self._m2_f += a_f * (float(row[4]) - self._m2_f)
        self._m3_f += a_f * (float(row[5]) - self._m3_f)
        self._fsup_f += a_f * (float(row[6]) - self._fsup_f)
        self._fmix_f += a_f * (float(row[7]) - self._fmix_f)

    def _nominal_ff_total(self, ff_scale: float, ff_gain: float = 1.0) -> float:
        mt_eff = self._m1_f + self._m2_f + 0.86 * self._m3_f
        fa_full = self.gamma_m * mt_eff - self.k_sup * self._fsup_f - self.k_mix * self._fmix_f
        fa_nom = float(self.cfg.plant.fa_nom_m3h)
        fa_att = fa_nom + float(ff_gain) * (fa_full - fa_nom)
        return float(ff_scale) * fa_att

    def bumpless_init(
        self,
        fa2d_init: Sequence[float] | np.ndarray,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: Sequence[dict[str, np.ndarray]] | None = None,
        u_offlog_0: float = 0.0,
    ) -> None:
        seq = list(warmup_obs_1min_seq) if warmup_obs_1min_seq else [obs_1min]
        row0 = np.asarray(seq[0]["history"][-1], dtype=np.float64)
        self._ph3_ema = float(row0[0])
        self._m1_f, self._m2_f, self._m3_f = float(row0[3]), float(row0[4]), float(row0[5])
        self._fsup_f, self._fmix_f = float(row0[6]), float(row0[7])
        for o in seq[1:]:
            self._update_filters(o)

        arr = np.asarray(fa2d_init, dtype=np.float64).reshape(-1)
        self._prev_out_fa2d = np.array([float(arr[0]), float(arr[1])], dtype=np.float64)
        self._handover_from_fa2d = self._prev_out_fa2d.copy()
        self._handover_rem = 0
        self._step_in_kept = 0
        self.active_spec = self.shift_specs[0]
        self._prev_ph3 = self._ph3_ema
        self._dph_ema = 0.0

        fa_ff0 = self._nominal_ff_total(self.active_spec.ff_scale, self.active_spec.ff_gain)
        tot0 = float(self._prev_out_fa2d[0] + self._prev_out_fa2d[1])
        err0 = self._ph3_ema - self.active_spec.target_ph
        self._i3_m3h = float(
            np.clip(
                tot0
                - fa_ff0
                - self.active_spec.kp_online * err0
                - self.active_spec.crew_bias_m3h
                - self.rho * float(u_offlog_0),
                -42.0,
                42.0,
            )
        )

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        self._update_filters(obs_1min)

    def decide(self, cur_obs_1min: dict[str, np.ndarray], u_offlog_smooth: float, dt_min: int = 5) -> np.ndarray:
        k = self._step_in_kept
        dt_f = float(max(1, dt_min))
        pc = self.cfg.plant
        lo1, hi1 = pc.fa1_bounds_m3h
        lo2, hi2 = pc.fa2_bounds_m3h

        if k > 0 and (k % self.shift_steps == 0):
            s_idx = min(len(self.shift_specs) - 1, k // self.shift_steps)
            self.active_spec = self.shift_specs[s_idx]
            # Re-anchor integrator to nominal FF without canceling the new crew's steady bias habit
            fa_ff_nom = self._nominal_ff_total(1.0)
            prev_tot_h = float(self._prev_out_fa2d[0] + self._prev_out_fa2d[1])
            err_new = self._ph3_ema - self.active_spec.target_ph
            self._i3_m3h = float(
                np.clip(
                    prev_tot_h
                    - fa_ff_nom
                    - self.active_spec.kp_online * err_new
                    - self.rho * float(u_offlog_smooth),
                    -42.0,
                    42.0,
                )
            )
            self._handover_from_fa2d = self._prev_out_fa2d.copy()
            self._handover_rem = self.handover_blend_steps

        sp = self.active_spec
        err3 = self._ph3_ema - sp.target_ph
        dph = (self._ph3_ema - self._prev_ph3) / dt_f
        self._prev_ph3 = self._ph3_ema
        self._dph_ema += 0.35 * (dph - self._dph_ema)

        # Online deadband-PI (strictly identical across all rho!)
        prev_tot = float(self._prev_out_fa2d[0] + self._prev_out_fa2d[1])
        at_hi = (prev_tot >= (hi1 + hi2 - 2.0)) and (err3 > 0.0)
        at_lo = (prev_tot <= (lo1 + 2.0)) and (err3 < 0.0)
        if abs(err3) > sp.deadband_ph:
            if not (at_hi or at_lo):
                exc = math.copysign(abs(err3) - sp.deadband_ph, err3)
                self._i3_m3h = float(np.clip(self._i3_m3h + sp.ki_online * exc * dt_f, -42.0, 42.0))
        else:
            self._i3_m3h *= math.exp(-dt_f / 480.0)

        fa_ff = self._nominal_ff_total(sp.ff_scale, sp.ff_gain)
        u_pi = sp.kp_online * err3 + sp.kd_online * self._dph_ema + self._i3_m3h
        fa_tot_raw = float(
            np.clip(
                fa_ff + u_pi + sp.crew_bias_m3h + self.rho * float(u_offlog_smooth),
                pc.fa_min_m3h,
                pc.fa_max_m3h,
            )
        )

        # Pure proportional spatial dual-valve split (65% Fa1 / 35% Fa2; ZERO unconfounded Fa2 b_err2 shortcut!)
        b_spatial = (
            sp.split_bias_65_m3h
            + 1.05 * (self._m1_f - 22.5)
            - 1.25 * (self._m2_f - 18.5)
            - 1.80 * self._m3_f
        )
        f1_cand = 0.65 * fa_tot_raw + b_spatial
        f2_cand = 0.35 * fa_tot_raw - b_spatial
        m1_now = float(cur_obs_1min["history"][-1, 3])
        f1_cand, f2_cand = _project_v25_safe_dual_split(f1_cand, f2_cand, m1_now, self.cfg)

        # Smooth 15-min shift handover blend
        if self._handover_rem > 0:
            step_i = self.handover_blend_steps - self._handover_rem + 1
            w_n = float(step_i) / float(self.handover_blend_steps)
            h1, h2 = float(self._handover_from_fa2d[0]), float(self._handover_from_fa2d[1])
            f1_b = (1.0 - w_n) * h1 + w_n * f1_cand
            f2_b = 0.0 if (f2_cand < 0.5 and h2 < 0.5) else ((1.0 - w_n) * h2 + w_n * f2_cand)
            f1_cand, f2_cand = _project_v25_safe_dual_split(f1_b, f2_b, m1_now, self.cfg)
            self._handover_rem -= 1

        # DCS hold deadzone + move-only human execution micro-scatter (identical across rho!)
        p1, p2 = float(self._prev_out_fa2d[0]), float(self._prev_out_fa2d[1])
        zero_flip2 = (f2_cand > 0.0) != (p2 > 0.0)
        l1_des = abs(f1_cand - p1) + abs(f2_cand - p2)
        if not (zero_flip2 or l1_des >= sp.hold_dz_m3h):
            f1_out, f2_out = p1, p2
        else:
            # Draw scatter every active step (fixed RNG consumption per active step)
            j_tot = float(np.clip(self.rng_micro.normal(0.0, self.micro_sigma_tot), -3.2, 3.2))
            j_diff = float(np.clip(self.rng_micro.normal(0.0, self.micro_sigma_diff), -2.2, 2.2))
            if f2_cand >= 1.5:
                f1_cand += 0.65 * j_tot + 0.5 * j_diff
                f2_cand += 0.35 * j_tot - 0.5 * j_diff
            else:
                f1_cand += j_tot
            # Respect per-step physical move rate
            if not zero_flip2:
                f1_cand = float(np.clip(f1_cand, p1 - 14.0, p1 + 14.0))
                f2_cand = float(np.clip(f2_cand, p2 - 14.0, p2 + 14.0))
            f1_out, f2_out = _project_v25_safe_dual_split(f1_cand, f2_cand, m1_now, self.cfg)

        self._prev_out_fa2d = np.array([f1_out, f2_out], dtype=np.float64)
        self._step_in_kept += 1
        return np.array([f1_out, f2_out], dtype=np.float32)
