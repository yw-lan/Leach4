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

import math
from typing import Sequence
import numpy as np

from config import LeachBenchmarkConfig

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

    def __init__(self, cfg: LeachBenchmarkConfig, *, target_bias_ph: float = 0.0):
        self.cfg = cfg
        self.target_bias_ph = float(target_bias_ph)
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
        m_avg = float(np.mean(win[:, 3] + win[:, 4]))
        fsup_avg = float(np.mean(win[:, 5]))
        fmix_avg = float(np.mean(win[:, 6]))
        return cc.manual_ff_attention * (
            self.gamma_m * (m_avg - pc.m_tot_nom_th)
            - self.k_sup * (fsup_avg - pc.fsup_nom_m3h)
            - self.k_mix * (fmix_avg - pc.fmix_nom_m3h)
        )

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
        rough_ff = self._rough_ff_offset(obs_1min["history"])
        self._fa_hold = float(np.clip(fa_cmd0, pc.fa_min_m3h, pc.fa_max_m3h))
        self._fb_bias_m3h = float(np.clip(self._fa_hold - pc.fa_nom_m3h - rough_ff, -46.0, 46.0))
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

        # High-priority alarm only if operator hasn't already intervened in the last 8 minutes
        urgent = (
            ((ph3 < 2.92 and dph_15m < -0.0015) or (ph3 > 3.53 and dph_15m > 0.0010))
            and self._elapsed_since_check >= 8
        )
        if self._minutes_until_check > 0 and not urgent:
            return float(self._fa_hold)

        dt_elapsed = float(max(1, self._elapsed_since_check))
        self._elapsed_since_check = 0
        base_int = cc.manual_check_interval_min
        self._minutes_until_check = int(self.rng.integers(max(9, base_int - 3), base_int + 4))

        # 1) Operator reads 10-min DCS trend average of calcine, supernatant & mixed liquor
        rough_ff_offset = self._rough_ff_offset(hist)

        # 2) Trend-anticipating discrete human PI+D trim with conditional anti-windup
        err = ph3 - (cc.target_ph + self.target_bias_ph)
        if abs(err) > cc.manual_deadband or urgent:
            sat_hi = self._fa_hold >= pc.fa_max_m3h - 1.0 and err > 0.0
            sat_lo = self._fa_hold <= pc.fa_min_m3h + 1.0 and err < 0.0
            if not (sat_hi or sat_lo):
                self._fb_bias_m3h = float(
                    np.clip(self._fb_bias_m3h + cc.manual_ki * err * dt_elapsed, -46.0, 46.0)
                )

        pd_trim = (
            (cc.manual_kp * err + cc.manual_kd * dph_15m)
            if abs(err) > cc.manual_deadband
            else (0.5 * cc.manual_kd * dph_15m)
        )
        if ph3 < 2.95 and dph_15m < 0.0:
            pd_trim -= 6.5
            self.last_interlocked = True

        raw_target = pc.fa_nom_m3h + rough_ff_offset + self._fb_bias_m3h + pd_trim + self.rng.normal(0.0, 0.9)
        q = cc.manual_quant_step_m3h
        quant_target = round(raw_target / q) * q
        # Asymmetric human slew per inspection ("慢加快减", Patent CN110764545B)
        delta = float(np.clip(quant_target - self._fa_hold, -26.0, 15.0))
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
    ):
        self.cfg = cfg
        self.target_bias_ph = float(target_bias_ph)
        self.exploration = bool(exploration)
        self.exp_sigma_m3h = float(cfg.controller.ind_exp_sigma_m3h if exp_sigma_m3h is None else exp_sigma_m3h)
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
        err = ph3 - (cc.target_ph + self.target_bias_ph)
        g5 = (cc.fb_5min_gain_scale if dt_min_ref > 1 else 1.0) * cc.ind_g_fb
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
        err = ph3 - (cc.target_ph + self.target_bias_ph)

        if self._ph_filt is None:
            self.observe_minute(obs_1min)

        if dt_min == 1:
            g_tot = cc.ind_g_fb
            p_term = g_tot * cc.ind_kp * err if g_tot != 1.0 else cc.ind_kp * err
            d_term = g_tot * cc.ind_kd * self._dph_filt if g_tot != 1.0 else cc.ind_kd * self._dph_filt
            up_lim = cc.slew_up_m3h_per_min
            down_lim = cc.slew_down_m3h_per_min
            ki_step = (g_tot * cc.ind_ki_scale) * cc.ind_ki * err if (g_tot != 1.0 or cc.ind_ki_scale != 1.0) else cc.ind_ki * err
        else:
            dt_f = float(dt_min)
            g5 = cc.fb_5min_gain_scale * cc.ind_g_fb
            p_term = g5 * cc.ind_kp * err
            d_term = g5 * cc.ind_kd * self._dph_filt
            up_lim = cc.slew_up_m3h_per_min * dt_f      # +13.0 m3/h @ 5 min
            down_lim = cc.slew_down_m3h_per_min * dt_f  # -42.5 m3/h @ 5 min
            ki_step = g5 * cc.ind_ki_scale * cc.ind_ki * err * dt_f

        # Over-acid emergency interlock evaluated cleanly at decision instants
        self.last_interlocked = False
        interlock_cut = 0.0
        if ph3 < cc.interlock_ph_threshold and self._dph_filt < 0.002:
            interlock_cut = cc.interlock_cut_m3h * (1.0 + 4.0 * (cc.interlock_ph_threshold - ph3))
            self.last_interlocked = True

        if cc.ind_ctrl_deadband_ph > 0.0 and abs(err) < cc.ind_ctrl_deadband_ph and not self.last_interlocked:
            p_term = 0.0
            ki_step = 0.0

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
    ):
        if style not in STYLE_PROFILES:
            raise ValueError(f"Unknown style '{style}', expected one of {list(STYLE_PROFILES)}")
        self.cfg = cfg
        self.style = style
        self.exploration = bool(exploration)
        self.exp_sigma_m3h = float(cfg.controller.exp_sigma_m3h if exp_sigma_m3h is None else exp_sigma_m3h)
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
        self._fsup_aligned = cfg.plant.fsup_nom_m3h
        self._fmix_aligned = cfg.plant.fmix_nom_m3h
        self._split_ema = cfg.plant.alpha_acid_nom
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
        self._fsup_aligned = pc.fsup_nom_m3h
        self._fmix_aligned = pc.fmix_nom_m3h
        self._split_ema = pc.alpha_acid_nom
        self.last_interlocked = False

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        cc = self.cfg.controller
        cur = obs_1min["history"][-1]
        ph3 = float(cur[0])
        fa1_m, fa2_m, m1_m, m2_m, fsup_m, fmix_m = (float(cur[i]) for i in range(1, 7))

        # 1) Smooth flowmeter/belt-scale noise and align 1# (~99m) vs 2# (~64m) hydraulic arrival times
        a_path1 = 1.0 - math.exp(-1.0 / 9.0)
        self._m1_aligned += a_path1 * (m1_m - self._m1_aligned)
        self._fsup_aligned += a_path1 * (fsup_m - self._fsup_aligned)
        self._fmix_aligned += a_path1 * (fmix_m - self._fmix_aligned)

        a_m2 = 1.0 - math.exp(-1.0 / 4.0)
        m2_new_s = self._m2_smooth + a_m2 * (m2_m - self._m2_smooth)
        dm2_dt = m2_new_s - self._m2_smooth
        self._m2_smooth = m2_new_s
        self._m2_lead = m2_new_s + 14.0 * dm2_dt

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
        m_tot_aligned = self._m1_aligned + self._m2_lead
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
        style_target_ph, ff_scale, fb_gain_scale = STYLE_PROFILES[self.style]
        target_ph = cc.target_ph if self.style == "medium" else style_target_ph
        ph3 = float(obs_1min["history"][-1, 0])
        err = ph3 - target_ph

        g5 = (cc.fb_5min_gain_scale if dt_min_ref > 1 else 1.0) * cc.ff_g_fb
        g_scale = fb_gain_scale * g5
        fa_ff = self._compute_fa_ff(ff_scale)
        fb_pd = g_scale * (cc.ff_kp * err + cc.ff_kd * self._dph_filt)

        self._prev_cmd = float(np.clip(fa_cmd0, pc.fa_min_m3h, pc.fa_max_m3h))
        self._integral_m3h = float(
            np.clip(
                self._prev_cmd - fa_ff - fb_pd,
                -cc.ind_int_limit_m3h,
                cc.ind_int_limit_m3h,
            )
        )

    def decide(self, obs_1min: dict[str, np.ndarray], dt_min: int = 1) -> float:
        cc = self.cfg.controller
        pc = self.cfg.plant
        style_target_ph, ff_scale, fb_gain_scale = STYLE_PROFILES[self.style]

        if self._ph_filt is None:
            self.observe_minute(obs_1min)

        ph3 = float(obs_1min["history"][-1, 0])
        target_ph = cc.target_ph if self.style == "medium" else style_target_ph
        err = ph3 - target_ph

        fa_ff = self._compute_fa_ff(ff_scale)

        if dt_min == 1:
            g_scale = fb_gain_scale * cc.ff_g_fb if cc.ff_g_fb != 1.0 else fb_gain_scale
            up_lim = cc.slew_up_m3h_per_min * 1.45
            down_lim = cc.slew_down_m3h_per_min * 1.15
            ki_step = g_scale * cc.ff_ki_scale * cc.ff_ki * err if cc.ff_ki_scale != 1.0 else g_scale * cc.ff_ki * err
        else:
            dt_f = float(dt_min)
            g_scale = fb_gain_scale * cc.fb_5min_gain_scale * cc.ff_g_fb
            up_lim = cc.slew_up_m3h_per_min * 1.45 * dt_f     # +18.85 m3/h @ 5 min
            down_lim = cc.slew_down_m3h_per_min * 1.15 * dt_f  # -48.875 m3/h @ 5 min
            ki_step = g_scale * cc.ff_ki_scale * cc.ff_ki * err * dt_f

        # Over-acid safety interlock evaluated at supervisory decision instants
        self.last_interlocked = False
        interlock_cut = 0.0
        if ph3 < cc.interlock_ph_threshold and self._dph_filt < 0.002:
            interlock_cut = cc.interlock_cut_m3h * (1.0 + 3.5 * (cc.interlock_ph_threshold - ph3))
            self.last_interlocked = True

        if cc.ff_ctrl_deadband_ph > 0.0 and abs(err) < cc.ff_ctrl_deadband_ph and not self.last_interlocked:
            fb_pd = g_scale * (cc.ff_kd * self._dph_filt)
            ki_step = 0.0
        else:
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
