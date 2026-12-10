"""Industrial pneumatic spent-acid actuator, header flow splitter, and 7-channel DCS sensors."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import numpy as np

from config import InstrumentConfig, PlantConfig
from disturbances import BoundedOUProcess, ExogenousSample


@dataclass
class DCSMeasurement:
    """7-channel (or 8-channel when expose_m3=True) 1-minute DCS observable tag snapshot."""

    ph3_meas: float
    fa1_meas_m3h: float
    fa2_meas_m3h: float
    m1_meas_th: float
    m2_meas_th: float
    fsup_meas_m3h: float
    fmix_meas_m3h: float
    m3_meas_th: float = 0.0
    expose_m3: bool = False

    def as_vector(self) -> np.ndarray:
        if self.expose_m3:
            return np.array(
                [
                    self.ph3_meas,
                    self.fa1_meas_m3h,
                    self.fa2_meas_m3h,
                    self.m1_meas_th,
                    self.m2_meas_th,
                    self.m3_meas_th,
                    self.fsup_meas_m3h,
                    self.fmix_meas_m3h,
                ],
                dtype=np.float32,
            )
        return np.array(
            [
                self.ph3_meas,
                self.fa1_meas_m3h,
                self.fa2_meas_m3h,
                self.m1_meas_th,
                self.m2_meas_th,
                self.fsup_meas_m3h,
                self.fmix_meas_m3h,
            ],
            dtype=np.float32,
        )


class SpentAcidActuator:
    """Total spent-acid control valve (rate limit + 1st-order lag) + fluctuating 7.5:2.5 header split."""

    def __init__(self, plant_cfg: PlantConfig, inst_cfg: InstrumentConfig):
        self.pcfg = plant_cfg
        self.icfg = inst_cfg
        self.fa_actual_m3h = plant_cfg.fa_nom_m3h
        self._fa_locked_sp = plant_cfg.fa_nom_m3h

    def reset(self, initial_fa_m3h: float | None = None) -> float:
        val = self.pcfg.fa_nom_m3h if initial_fa_m3h is None else float(initial_fa_m3h)
        self.fa_actual_m3h = float(np.clip(val, self.pcfg.fa_min_m3h, self.pcfg.fa_max_m3h))
        self._fa_locked_sp = self.fa_actual_m3h
        return self.fa_actual_m3h

    def step(self, fa_cmd_m3h: float, alpha_acid_true: float) -> tuple[float, float, float]:
        """Execute 1-min valve movement (with optional inner-loop stiction S) and return flows."""
        raw_target = float(np.clip(fa_cmd_m3h, self.pcfg.fa_min_m3h, self.pcfg.fa_max_m3h))
        stiction_s = float(self.icfg.valve_stiction_m3h)
        if stiction_s > 0.0:
            if abs(raw_target - self._fa_locked_sp) >= stiction_s:
                self._fa_locked_sp = raw_target
            target = self._fa_locked_sp
        else:
            self._fa_locked_sp = raw_target
            target = raw_target
        delta = np.clip(
            target - self.fa_actual_m3h,
            -self.icfg.valve_max_slew_m3h_per_min,
            self.icfg.valve_max_slew_m3h_per_min,
        )
        slew_target = self.fa_actual_m3h + float(delta)
        alpha_v = 1.0 - math.exp(-1.0 / max(0.05, self.icfg.valve_tau_min))
        self.fa_actual_m3h = float(
            np.clip(
                self.fa_actual_m3h + alpha_v * (slew_target - self.fa_actual_m3h),
                self.pcfg.fa_min_m3h,
                self.pcfg.fa_max_m3h,
            )
        )
        fa1 = alpha_acid_true * self.fa_actual_m3h
        fa2 = (1.0 - alpha_acid_true) * self.fa_actual_m3h
        return self.fa_actual_m3h, fa1, fa2


class DualSpentAcidActuator:
    """Independent 2-valve pneumatic/VFD spent-acid actuators for Tank 1# (Fa1) and Tank 2# (Fa2).

    Pure mechanical layer (ZERO pH interlock logic):
      - Independent range limits: `fa1_bounds_m3h = [20, 175]`, `fa2_bounds_m3h = [0, 105]`
      - Independent deadband stiction (`S1`, `S2`) with dedicated zero-seating on `Fa2 < fa2_zero_seat_m3h`
      - Independent rate limit (`dual_valve_max_slew_m3h_per_min`) and 1st-order pneumatic lag (`valve_tau_min`)
      - Optional upstream acid-header pressure & per-branch pump-efficacy multiplicative slow drift (`enable_valve_gain_drift`).
    """

    def __init__(self, plant_cfg: PlantConfig, inst_cfg: InstrumentConfig):
        self.pcfg = plant_cfg
        self.icfg = inst_cfg
        self.fa1_actual_m3h = plant_cfg.alpha_acid_nom * plant_cfg.fa_nom_m3h
        self.fa2_actual_m3h = (1.0 - plant_cfg.alpha_acid_nom) * plant_cfg.fa_nom_m3h
        self._fa1_mech = self.fa1_actual_m3h
        self._fa2_mech = self.fa2_actual_m3h
        self._fa1_locked = self.fa1_actual_m3h
        self._fa2_locked = self.fa2_actual_m3h
        b_lo, b_hi = inst_cfg.valve_gain_drift_bounds
        tau_g = float(max(10.0, inst_cfg.valve_gain_drift_tau_min))
        sig_g = float(max(0.0, inst_cfg.valve_gain_drift_sigma))
        self._header_gain_ou = BoundedOUProcess(0.0, (0.75 * b_lo, 0.75 * b_hi), tau_g, 0.75 * sig_g)
        self._branch1_gain_ou = BoundedOUProcess(0.0, (0.45 * b_lo, 0.45 * b_hi), 1.2 * tau_g, 0.45 * sig_g)
        self._branch2_gain_ou = BoundedOUProcess(0.0, (0.45 * b_lo, 0.45 * b_hi), 1.2 * tau_g, 0.45 * sig_g)
        self.gain1_mult: float = 1.0
        self.gain2_mult: float = 1.0

    def reset(
        self,
        init_fa1_m3h: float | None = None,
        init_fa2_m3h: float | None = None,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, float]:
        lo1, hi1 = self.pcfg.fa1_bounds_m3h
        lo2, hi2 = self.pcfg.fa2_bounds_m3h
        v1 = self.pcfg.alpha_acid_nom * self.pcfg.fa_nom_m3h if init_fa1_m3h is None else float(init_fa1_m3h)
        v2 = (1.0 - self.pcfg.alpha_acid_nom) * self.pcfg.fa_nom_m3h if init_fa2_m3h is None else float(init_fa2_m3h)
        self._fa1_mech = float(np.clip(v1, lo1, hi1))
        self._fa2_mech = 0.0 if v2 < self.icfg.fa2_zero_seat_m3h else float(np.clip(v2, lo2, hi2))
        self.fa1_actual_m3h = self._fa1_mech
        self.fa2_actual_m3h = self._fa2_mech
        self._fa1_locked = self._fa1_mech
        self._fa2_locked = self._fa2_mech
        if rng is not None:
            self._header_gain_ou.reset(rng, start_at_mean=True)
            self._branch1_gain_ou.reset(rng, start_at_mean=True)
            self._branch2_gain_ou.reset(rng, start_at_mean=True)
        self.gain1_mult = 1.0
        self.gain2_mult = 1.0
        return self.fa1_actual_m3h, self.fa2_actual_m3h

    def step(
        self,
        fa1_cmd_m3h: float,
        fa2_cmd_m3h: float,
        *,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, float, float]:
        lo1, hi1 = self.pcfg.fa1_bounds_m3h
        lo2, hi2 = self.pcfg.fa2_bounds_m3h
        slew = float(self.icfg.dual_valve_max_slew_m3h_per_min)
        alpha_v = 1.0 - math.exp(-1.0 / max(0.05, self.icfg.valve_tau_min))

        # 1# Primary Valve mechanical position (stiction + slew + 1st-order pneumatic/VFD lag)
        raw1 = float(np.clip(fa1_cmd_m3h, lo1, hi1))
        s1 = float(self.icfg.stiction_fa1_m3h)
        if s1 > 0.0:
            if abs(raw1 - self._fa1_locked) >= s1:
                self._fa1_locked = raw1
            tgt1 = self._fa1_locked
        else:
            self._fa1_locked = raw1
            tgt1 = raw1
        d1 = float(np.clip(tgt1 - self._fa1_mech, -slew, slew))
        self._fa1_mech = float(np.clip(self._fa1_mech + alpha_v * d1, lo1, hi1))

        # 2# Trim Valve mechanical position (with tight zero-seating when commanded < fa2_zero_seat_m3h)
        raw2 = float(np.clip(fa2_cmd_m3h, lo2, hi2))
        s2 = float(self.icfg.stiction_fa2_m3h)
        if raw2 < self.icfg.fa2_zero_seat_m3h:
            self._fa2_locked = 0.0
            tgt2 = 0.0
        elif s2 > 0.0:
            if abs(raw2 - self._fa2_locked) >= s2:
                self._fa2_locked = raw2
            tgt2 = self._fa2_locked
        else:
            self._fa2_locked = raw2
            tgt2 = raw2
        d2 = float(np.clip(tgt2 - self._fa2_mech, -slew, slew))
        nxt2 = float(np.clip(self._fa2_mech + alpha_v * d2, lo2, hi2))
        self._fa2_mech = 0.0 if (tgt2 == 0.0 and nxt2 < 0.15) else nxt2

        # Upstream header-pressure / pump-efficacy multiplicative drift (cmd != actual, measured by flowmeter)
        if self.icfg.enable_valve_gain_drift and rng is not None:
            gh = self._header_gain_ou.step(rng)
            gb1 = self._branch1_gain_ou.step(rng)
            gb2 = self._branch2_gain_ou.step(rng)
            b_lo, b_hi = self.icfg.valve_gain_drift_bounds
            self.gain1_mult = 1.0 + float(np.clip(gh + gb1, b_lo, b_hi))
            self.gain2_mult = 1.0 + float(np.clip(gh + gb2, b_lo, b_hi))
        else:
            self.gain1_mult = 1.0
            self.gain2_mult = 1.0

        self.fa1_actual_m3h = float(np.clip(self._fa1_mech * self.gain1_mult, lo1, hi1))
        self.fa2_actual_m3h = 0.0 if self._fa2_mech == 0.0 else float(np.clip(self._fa2_mech * self.gain2_mult, lo2, hi2))
        return self.fa1_actual_m3h + self.fa2_actual_m3h, self.fa1_actual_m3h, self.fa2_actual_m3h


class BypassPHSensor:
    """3# tank outlet bypass circulation pH probe (transport delay + cell lag + scaling drift + AR(1) noise)."""

    def __init__(self, inst_cfg: InstrumentConfig):
        self.icfg = inst_cfg
        self.delay_buf: deque[float] = deque(maxlen=max(1, inst_cfg.ph_delay_min + 1))
        self.cell_ph = 3.25
        self.ar1_noise = 0.0
        self.drift_ou = BoundedOUProcess(
            0.0, inst_cfg.ph_drift_bounds, inst_cfg.ph_drift_tau_min, inst_cfg.ph_drift_sigma
        )
        self._s5_fixed_tau: float | None = None
        self._mins_since_flush: int = 0
        self._next_flush_interval: int = 840
        self._flush_hold_remaining: int = 0
        self._hold_reading: float = 3.25
        self.is_holding: bool = False

    def reset(
        self,
        rng: np.random.Generator,
        true_ph3: float,
        *,
        enable_drift: bool = True,
        is_s5_ood: bool = False,
    ) -> float:
        self.is_holding = False
        self._flush_hold_remaining = 0
        if self.icfg.enable_v2_ph_probe or is_s5_ood:
            if is_s5_ood:
                eff_delay = 12
                self._s5_fixed_tau = 8.0
            else:
                lo_d, hi_d = self.icfg.ph_v2_delay_range_min
                eff_delay = int(rng.integers(lo_d, hi_d + 1))
                self._s5_fixed_tau = None
            self.delay_buf = deque([float(true_ph3)] * (eff_delay + 1), maxlen=eff_delay + 1)
            self._mins_since_flush = int(rng.integers(0, 240))
            lo_f, hi_f = self.icfg.ph_v2_flush_interval_range_min
            self._next_flush_interval = int(rng.integers(lo_f, hi_f + 1))
        else:
            self._s5_fixed_tau = None
            self.delay_buf = deque(maxlen=max(1, self.icfg.ph_delay_min + 1))
            for _ in range(self.delay_buf.maxlen):
                self.delay_buf.append(float(true_ph3))

        self.cell_ph = float(true_ph3)
        self.ar1_noise = 0.0
        self.drift_ou.reset(rng, start_at_mean=not enable_drift)
        val0 = self.measure(rng, true_ph3, enable_drift=enable_drift, advance=False)
        self._hold_reading = val0
        return val0

    def measure(
        self,
        rng: np.random.Generator,
        true_ph3: float,
        *,
        enable_drift: bool = True,
        advance: bool = True,
    ) -> float:
        if not (self.icfg.enable_v2_ph_probe or self._s5_fixed_tau is not None):
            if advance:
                self.delay_buf.append(float(true_ph3))
                delayed_ph = self.delay_buf[0]
                alpha_c = 1.0 - math.exp(-1.0 / max(0.1, self.icfg.ph_cell_tau_min))
                self.cell_ph += alpha_c * (delayed_ph - self.cell_ph)

                rho = self.icfg.ph_ar1_rho
                innov_std = self.icfg.ph_noise_sigma * math.sqrt(max(0.0, 1.0 - rho * rho))
                self.ar1_noise = rho * self.ar1_noise + rng.normal(0.0, innov_std)
                if enable_drift:
                    self.drift_ou.step(rng)

            drift = self.drift_ou.value if enable_drift else 0.0
            ph_meas = float(np.clip(self.cell_ph + drift + self.ar1_noise, 0.5, 6.5))
            self._hold_reading = ph_meas
            return ph_meas

        # V2 bypass pH probe with gypsum/colloid fouling & periodic auto-flush HOLD protection
        if advance:
            self.delay_buf.append(float(true_ph3))
            delayed_ph = self.delay_buf[0]

            if self._flush_hold_remaining > 0:
                self._flush_hold_remaining -= 1
                if self._flush_hold_remaining > 0:
                    self.is_holding = True
                    return self._hold_reading
                # Flush completed: reset fouling & slow drift, smoothly transition from held reading via clean cell lag
                self.is_holding = False
                self._mins_since_flush = 0
                lo_f, hi_f = self.icfg.ph_v2_flush_interval_range_min
                self._next_flush_interval = int(rng.integers(lo_f, hi_f + 1))
                self.drift_ou.value = float(rng.normal(0.0, 0.008)) if enable_drift else 0.0
                self.ar1_noise = 0.0
                self.cell_ph = self._hold_reading - (self.drift_ou.value if enable_drift else 0.0)
                alpha_clean = 1.0 - math.exp(-1.0 / max(0.2, self.icfg.ph_v2_tau_clean_min))
                self.cell_ph += alpha_clean * (delayed_ph - self.cell_ph)
                drift_now = self.drift_ou.value if enable_drift else 0.0
                self._hold_reading = float(np.clip(self.cell_ph + drift_now, 0.5, 6.5))
                return self._hold_reading

            self._mins_since_flush += 1
            if self._mins_since_flush >= self._next_flush_interval:
                self._flush_hold_remaining = int(self.icfg.ph_v2_flush_hold_min)
                self.is_holding = True
                return self._hold_reading

            if self._s5_fixed_tau is not None:
                tau_now = self._s5_fixed_tau
            else:
                frac = min(1.0, float(self._mins_since_flush) / max(1.0, self.icfg.ph_v2_fouling_span_min))
                tau_now = self.icfg.ph_v2_tau_clean_min + frac * (
                    self.icfg.ph_v2_tau_fouled_min - self.icfg.ph_v2_tau_clean_min
                )
            alpha_c = 1.0 - math.exp(-1.0 / max(0.1, tau_now))
            self.cell_ph += alpha_c * (delayed_ph - self.cell_ph)

            rho = self.icfg.ph_ar1_rho
            innov_std = self.icfg.ph_noise_sigma * math.sqrt(max(0.0, 1.0 - rho * rho))
            self.ar1_noise = rho * self.ar1_noise + rng.normal(0.0, innov_std)
            if enable_drift:
                self.drift_ou.step(rng)

        self.is_holding = False
        drift = self.drift_ou.value if enable_drift else 0.0
        ph_meas = float(np.clip(self.cell_ph + drift + self.ar1_noise, 0.5, 6.5))
        self._hold_reading = ph_meas
        return ph_meas


class DCSFlowSensorBank:
    """Electromagnetic flowmeters (Fa1, Fa2, Fsup, Fmix) and disc-feeder belt scales (M1, M2, M3)."""

    def __init__(self, inst_cfg: InstrumentConfig):
        self.icfg = inst_cfg
        self.bias_m1 = BoundedOUProcess(
            0.0, inst_cfg.belt_bias_bounds, inst_cfg.belt_bias_tau_min, inst_cfg.belt_bias_sigma
        )
        self.bias_m2 = BoundedOUProcess(
            0.0, inst_cfg.belt_bias_bounds, inst_cfg.belt_bias_tau_min, inst_cfg.belt_bias_sigma
        )
        self.bias_m3 = BoundedOUProcess(
            0.0, inst_cfg.belt_bias_bounds, inst_cfg.belt_bias_tau_min, inst_cfg.belt_bias_sigma
        )

    def reset(self, rng: np.random.Generator, *, enable_drift: bool = True) -> None:
        self.bias_m1.reset(rng, start_at_mean=not enable_drift)
        self.bias_m2.reset(rng, start_at_mean=not enable_drift)
        if self.icfg.expose_m3_meas:
            self.bias_m3.reset(rng, start_at_mean=not enable_drift)
        else:
            self.bias_m3.value = 0.0

    def measure_flows(
        self,
        rng: np.random.Generator,
        *,
        fa1_true: float,
        fa2_true: float,
        exo: ExogenousSample,
        advance_drift: bool = True,
    ) -> dict[str, float]:
        if advance_drift and exo.enable_belt_drift:
            b1 = self.bias_m1.step(rng)
            b2 = self.bias_m2.step(rng)
            b3 = self.bias_m3.step(rng) if self.icfg.expose_m3_meas else 0.0
        else:
            b1 = self.bias_m1.value if exo.enable_belt_drift else 0.0
            b2 = self.bias_m2.value if exo.enable_belt_drift else 0.0
            b3 = self.bias_m3.value if (exo.enable_belt_drift and self.icfg.expose_m3_meas) else 0.0

        fa1_m = 0.0 if fa1_true < 0.2 else max(0.0, fa1_true + rng.normal(0.0, self.icfg.sigma_fa1_m3h))
        fa2_m = 0.0 if fa2_true < 0.15 else max(0.0, fa2_true + rng.normal(0.0, self.icfg.sigma_fa2_m3h))
        m1_m = 0.0 if exo.m1_true_th < 0.2 else max(0.0, exo.m1_true_th * (1.0 + b1) + rng.normal(0.0, self.icfg.sigma_m1_th))
        m2_m = 0.0 if exo.m2_true_th < 0.2 else max(0.0, exo.m2_true_th * (1.0 + b2) + rng.normal(0.0, self.icfg.sigma_m2_th))
        fsup_m = max(0.0, exo.fsup_true_m3h + rng.normal(0.0, self.icfg.sigma_fsup_m3h))
        fmix_m = 0.0 if exo.fmix_true_m3h < 0.5 else max(0.0, exo.fmix_true_m3h + rng.normal(0.0, self.icfg.sigma_fmix_m3h))
        if self.icfg.expose_m3_meas:
            m3_m = 0.0 if exo.m3_true_th < 0.2 else max(0.0, exo.m3_true_th * (1.0 + b3) + rng.normal(0.0, self.icfg.sigma_m3_th))
        else:
            m3_m = 0.0

        return {
            "fa1_meas": float(fa1_m),
            "fa2_meas": float(fa2_m),
            "m1_meas": float(m1_m),
            "m2_meas": float(m2_m),
            "m3_meas": float(m3_m),
            "fsup_meas": float(fsup_m),
            "fmix_meas": float(fmix_m),
            "belt_bias_m1": float(b1),
            "belt_bias_m2": float(b2),
            "belt_bias_m3": float(b3),
        }
