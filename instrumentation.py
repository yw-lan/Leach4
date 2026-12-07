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
    """7-channel 1-minute DCS observable tag snapshot."""

    ph3_meas: float
    fa1_meas_m3h: float
    fa2_meas_m3h: float
    m1_meas_th: float
    m2_meas_th: float
    fsup_meas_m3h: float
    fmix_meas_m3h: float

    def as_vector(self) -> np.ndarray:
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
    """Electromagnetic flowmeters (Fa1, Fa2, Fsup, Fmix) and disc-feeder belt scales (M1, M2)."""

    def __init__(self, inst_cfg: InstrumentConfig):
        self.icfg = inst_cfg
        self.bias_m1 = BoundedOUProcess(
            0.0, inst_cfg.belt_bias_bounds, inst_cfg.belt_bias_tau_min, inst_cfg.belt_bias_sigma
        )
        self.bias_m2 = BoundedOUProcess(
            0.0, inst_cfg.belt_bias_bounds, inst_cfg.belt_bias_tau_min, inst_cfg.belt_bias_sigma
        )

    def reset(self, rng: np.random.Generator, *, enable_drift: bool = True) -> None:
        self.bias_m1.reset(rng, start_at_mean=not enable_drift)
        self.bias_m2.reset(rng, start_at_mean=not enable_drift)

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
        else:
            b1 = self.bias_m1.value if exo.enable_belt_drift else 0.0
            b2 = self.bias_m2.value if exo.enable_belt_drift else 0.0

        fa1_m = max(5.0, fa1_true + rng.normal(0.0, self.icfg.sigma_fa1_m3h))
        fa2_m = max(2.0, fa2_true + rng.normal(0.0, self.icfg.sigma_fa2_m3h))
        m1_m = max(2.0, exo.m1_true_th * (1.0 + b1) + rng.normal(0.0, self.icfg.sigma_m1_th))
        m2_m = max(1.0, exo.m2_true_th * (1.0 + b2) + rng.normal(0.0, self.icfg.sigma_m2_th))
        fsup_m = max(50.0, exo.fsup_true_m3h + rng.normal(0.0, self.icfg.sigma_fsup_m3h))
        fmix_m = max(20.0, exo.fmix_true_m3h + rng.normal(0.0, self.icfg.sigma_fmix_m3h))

        return {
            "fa1_meas": float(fa1_m),
            "fa2_meas": float(fa2_m),
            "m1_meas": float(m1_m),
            "m2_meas": float(m2_m),
            "fsup_meas": float(fsup_m),
            "fmix_meas": float(fmix_m),
            "belt_bias_m1": float(b1),
            "belt_bias_m2": float(b2),
        }
