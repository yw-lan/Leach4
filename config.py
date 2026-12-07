"""Unified configuration dataclasses for the Zhuzhou Smelter 3-tank neutral leaching benchmark.

Models only the first three cascaded overflow CSTRs (1# -> 2# -> 3#) under continuous
non-shutdown operation with dt = 1.0 min DCS sampling and 7 observable plant tags:
    [pH3_meas, Fa1_meas, Fa2_meas, M1_meas, M2_meas, Fsup_meas, Fmix_meas]
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

ScenarioName = Literal[
    "S1_stationary_grade",
    "S2_acid_tank_switch",
    "S3_multi_ou_drift",
    "S4_compound_stress",
    "S5_ood_combined",
]

AblationStage = Literal["M0", "M1", "M2", "M3", "M4", "M5", "M6"]

# Global orthogonal seed blocks (Plan r3 Section 7.2, single mixed dataset)
PID_TUNE_SEEDS: tuple[int, ...] = tuple(range(3000, 3020))
COLLECT_MIXED_SEEDS: tuple[int, ...] = tuple(range(1000, 1200))
CURVE_VAL_SEEDS: tuple[int, ...] = (2001, 2002, 2003)
FINAL_ID_TEST_SEEDS: tuple[int, ...] = (2004, 2005, 2006, 2007, 2008, 2009, 2010)
FINAL_OOD_TEST_SEEDS: tuple[int, ...] = tuple(range(5001, 5011))

# 16 dense-early / sparse-late evaluation checkpoints over 80,000 steps (~178 epochs)
V2_EVAL_CHECKPOINTS: tuple[int, ...] = (
    0, 250, 500, 1000, 2000, 3500, 5000, 7500,
    10000, 15000, 20000, 30000, 40000, 50000, 65000, 80000,
)


@dataclass
class PlantConfig:
    """First-principles white-box parameters for Tanks 1# -> 2# -> 3#."""

    tank_volumes_m3: tuple[float, float, float] = (300.0, 300.0, 300.0)
    launder_delay_min: float = 2.0
    ode_substeps: int = 6  # dt_sub = 1/6 min = 10 s RK4 integration

    # Nominal continuous feed rates (non-shutdown normal operation)
    fa_nom_m3h: float = 160.0
    fa_min_m3h: float = 60.0
    fa_max_m3h: float = 230.0
    fsup_nom_m3h: float = 280.0
    fmix_nom_m3h: float = 140.0
    m_tot_nom_th: float = 46.62

    # Nominal branch splits (1# : 2# : 3#)
    alpha_acid_nom: float = 0.75   # Spent acid 1# : 2# = 7.5 : 2.5 (3# receives 0)
    alpha_calc_nom: float = 0.65   # Calcine 1# : 2# = 65% : 35% when calcine_f3_frac = 0
    calcine_f3_frac: float = 0.0   # Default M3# = 0.0 (configurable 0.0 ~ 0.03)

    # Nominal hidden liquid compositions
    cf_nom_gl: float = 170.0       # Spent electrolyte free H2SO4 (g/L)
    csup_nom_gl: float = 25.0      # Acid-leach supernatant free H2SO4 (g/L)
    cmix_nom_gl: float = 2.5       # Mixed liquor / wash filtrate free H2SO4 (g/L)

    zn_fa_gl: float = 52.0         # Background Zn2+ in spent electrolyte (g/L)
    zn_sup_gl: float = 145.0       # Background Zn2+ in acid supernatant (g/L)
    zn_mix_gl: float = 115.0       # Background Zn2+ in mixed liquor (g/L)

    fe3_fa_gl: float = 0.05        # Trace Fe3+ in spent electrolyte (g/L)
    fe3_sup_gl: float = 2.45       # Dissolved Fe3+ carried by hot/high-acid supernatant (g/L)
    fe3_mix_gl: float = 0.12       # Residual Fe3+ in mixed liquor (g/L)

    # Zinc calcine mineralogy (Zhuzhou Smelter / CSU Table 2-1)
    w_zn_tot: float = 0.5483       # Total Zn mass fraction in calcine (54.83%)
    beta_sol_nom: float = 0.91     # Acid+water soluble Zn fraction (nominal 91.0%)
    w_zn_sulf: float = 0.0090      # Water-soluble ZnSO4-Zn mass fraction (dissolves instantly, 0 H+)
    theta_fast_zno: float = 0.78   # Fast surface ZnO share of active oxide ZnO
    w_fe2o3_react: float = 0.030   # Acid-soluble reactive iron oxide mass fraction (as Fe2O3)

    # Shrinking-core, Fe3+ hydrolysis & Fe(OH)3 colloid passivation kinetics at 70 C (unit: min)
    k_zno_fast: float = 1.35       # Fast surface ZnO rate constant
    k_zno_slow: float = 2.80       # Slow occluded ZnO rate constant
    k_feox_diss: float = 0.26      # Reactive Fe2O3 over-acid dissolution rate constant (surges Fe3+ < pH 3.0)
    k_fe_hyd: float = 1.65         # Fast Fe3+ -> Fe(OH)3 + 3H+ hydrolysis wall onset above pH ~ 3.48
    k_fe_rediss: float = 1.55      # Fe(OH)3 + 3H+ -> Fe3+ re-dissolution rate constant
    ksp_fe_ref: float = 1.8e9      # [Fe3+]_eq = Ksp * 10^(-3*pH): soluble < pH 3.54, hard wall at 3.58-3.76
    enable_graded_fe_hydrolysis: bool = False
    fe_hyd_exponent: float = 3.0   # Effective proton order (2.42 in M6 basic ferric sulfate / goethite regime)
    fe_hyd_softplus_mol: float = 0.0015
    csup_fe_hydrolysis_equiv_gl: float = 0.0  # Nominal H2SO4 equiv (g/L) released by Fsup Fe3+ hydrolysis at pH*

    # Fe(OH)3 colloid coating passivation of unreacted ZnO above pH ~ 3.62 (CSU theses mechanism)
    ph_passiv_onset: float = 3.63
    passiv_exponent: float = 4.2
    passiv_feoh3_gain: float = 1.20

    # Activation energies (J/mol) and reference temperature
    temp_nom_c: float = 70.0
    ea_zno_fast: float = 26000.0
    ea_zno_slow: float = 38000.0
    ea_feox: float = 45000.0

    # Concentrated ZnSO4 (~2.3 mol/L) thermodynamic titration constants at 70 C
    f_free_so4: float = 0.15       # Uncomplexed SO4^2- buffer fraction after ZnSO4^0 ion pairing
    ka2_ref: float = 0.015         # Effective HSO4- dissociation constant at 70 C (mol/L)
    kw_ref: float = 1.58e-13       # Water autoprotolysis at 70 C
    kh_zn_ref: float = 1.2e-8      # 70 C Zn2+ hydrolysis onset constant (sets ceiling pH ~ 5.35)
    gamma_h: float = 0.80          # Proton activity coefficient in high-ionic-strength slurry


@dataclass
class DisturbanceConfig:
    """Continuous 48h shift-level load schedules & hidden drift configurations."""

    scenario: ScenarioName = "S3_multi_ou_drift"

    # Measurable exogenous load ranges (strictly positive continuous operation, no shutdowns)
    m_tot_bounds_th: tuple[float, float] = (38.5, 53.5)
    fsup_bounds_m3h: tuple[float, float] = (225.0, 345.0)
    fmix_bounds_m3h: tuple[float, float] = (98.0, 190.0)

    # Shift-level plateau switching intervals (minutes) and ramp duration
    shift_hold_min_range: tuple[int, int] = (250, 420)  # ~4.2 to 7.0 hours per load regime
    shift_ramp_min: float = 11.0

    # Branch split bounded OU fluctuations
    alpha_acid_bounds: tuple[float, float] = (0.69, 0.81)
    alpha_acid_tau_min: float = 45.0
    alpha_acid_sigma: float = 0.030

    alpha_calc_bounds: tuple[float, float] = (0.56, 0.74)
    alpha_calc_tau_min: float = 55.0
    alpha_calc_sigma: float = 0.038

    # Hidden composition / thermal drift bounds
    cf_bounds_gl: tuple[float, float] = (150.0, 190.0)
    cf_ou_tau_min: float = 185.0
    cf_ou_sigma_gl: float = 11.2
    cf_switch_hold_min_range: tuple[int, int] = (340, 480)  # ~5.7 to 8.0 h per spent-acid storage tank
    cf_switch_ramp_min: float = 16.0

    csup_bounds_gl: tuple[float, float] = (19.0, 31.0)
    csup_ou_tau_min: float = 175.0
    csup_ou_sigma_gl: float = 3.2

    cmix_bounds_gl: tuple[float, float] = (1.0, 5.0)
    cmix_ou_tau_min: float = 175.0
    cmix_ou_sigma_gl: float = 0.85

    beta_sol_bounds: tuple[float, float] = (0.870, 0.950)
    beta_sol_ou_tau_min: float = 230.0
    beta_sol_ou_sigma: float = 0.022

    temp_bounds_c: tuple[float, float] = (65.0, 75.0)
    temp_ou_tau_min: float = 145.0
    temp_ou_sigma_c: float = 2.0

    # V2 Stage 2.1-2.3 process realism switches (all False in M0/M1 for 100% V1 compatibility)
    enable_v2_calcine_batches: bool = False
    enable_v2_mineralogy_jumps: bool = False
    calcine_batch_hold_min_range: tuple[int, int] = (300, 540)  # 5 to 9 h per calcine silo batch
    calcine_batch_ramp_min: float = 10.0
    theta_fast_batch_bounds: tuple[float, float] = (0.58, 0.80)
    mult_slow_batch_bounds: tuple[float, float] = (0.72, 1.28)
    mult_fast_batch_bounds: tuple[float, float] = (0.85, 1.18)

    enable_v2_acid_jumps: bool = False
    csup_switch_hold_min_range: tuple[int, int] = (240, 420)
    csup_switch_ramp_min: float = 12.0

    enable_v2_vessel_mismatch: bool = False
    vessel_vol_mult_bounds: tuple[float, float] = (0.90, 1.08)
    kinetic_prefactor_mult_bounds: tuple[float, float] = (0.92, 1.08)

    enable_v2_unmeasured_water: bool = False
    f_unmeas_bounds_m3h: tuple[float, float] = (0.0, 12.0)
    cf_unmeas_gl: float = 0.5
    zn_unmeas_gl: float = 80.0

    # Module 1 (M6): Acid-supernatant Fe3+ dynamic variation coupled with downstream hot-acid leach Csup
    enable_v2_fe_sup_coupling: bool = False
    fe3_sup_bounds_gl: tuple[float, float] = (1.30, 3.70)
    fe3_sup_csup_slope: float = 0.14
    fe3_sup_ou_tau_min: float = 140.0
    fe3_sup_ou_sigma_gl: float = 0.48


@dataclass
class InstrumentConfig:
    """Actuator dynamics, flowmeter noise, belt-scale drift, and 3# bypass pH electrode."""

    valve_tau_min: float = 0.5
    valve_max_slew_m3h_per_min: float = 18.0

    # Electromagnetic flowmeter white-noise std (m3/h)
    sigma_fa1_m3h: float = 0.60
    sigma_fa2_m3h: float = 0.35
    sigma_fsup_m3h: float = 1.80
    sigma_fmix_m3h: float = 1.20

    # Disc-feeder belt-scale noise (t/h) and moisture/zero slow multiplicative bias
    sigma_m1_th: float = 0.35
    sigma_m2_th: float = 0.25
    belt_bias_bounds: tuple[float, float] = (-0.035, 0.035)
    belt_bias_tau_min: float = 210.0
    belt_bias_sigma: float = 0.018
    expose_m3_meas: bool = False  # Keep 7-channel DCS interface when M3# = 0

    # 3# tank outlet bypass circulation pH probe (sampling pipe dead-time + circulation cell lag)
    ph_delay_min: int = 3
    ph_cell_tau_min: float = 2.0
    ph_ar1_rho: float = 0.68
    ph_noise_sigma: float = 0.024
    ph_drift_bounds: tuple[float, float] = (-0.050, 0.050)
    ph_drift_tau_min: float = 340.0
    ph_drift_sigma: float = 0.022

    # V2 Stage 2.4-2.5 bypass pH probe fouling/flush HOLD & inner-loop valve stiction
    enable_v2_ph_probe: bool = False
    ph_v2_delay_range_min: tuple[int, int] = (6, 9)
    ph_v2_tau_clean_min: float = 2.5
    ph_v2_tau_fouled_min: float = 5.5
    ph_v2_fouling_span_min: float = 840.0
    ph_v2_flush_interval_range_min: tuple[int, int] = (720, 960)  # 12 to 16 h
    ph_v2_flush_hold_min: int = 4
    valve_stiction_m3h: float = 0.0  # S = 2.0 m3/h (1.2% of 170 m3/h span) in M4/M5


@dataclass
class ControllerConfig:
    """Parameters for Manual, Naive PID, Industrial DCS-PID, and 7-signal Feedforward+PID."""

    target_ph: float = 3.25
    band_low: float = 3.00
    band_high: float = 3.50

    # 1. Manual operator periodic heuristic baseline (calibrated to ~38%-42% non-stationary OOB)
    manual_check_interval_min: int = 18
    manual_cooldown_min: int = 24          # Deprecated in V3.1 (retained for Phase-1 config dict compatibility)
    manual_deadband: float = 0.08          # Comfort band [3.17, 3.33] before operator trims bias
    manual_quant_step_m3h: float = 4.0     # Coarse 4 m3/h DCS manual increments
    manual_ff_attention: float = 0.55      # Partial operator feed-ratio card attention
    manual_kp: float = 19.0
    manual_ki: float = 0.25
    manual_kd: float = 115.0

    # 2. Naive textbook parallel PID (demonstrates windup & dual-path lag oscillation)
    naive_kp: float = 76.0
    naive_ki: float = 2.62
    naive_kd: float = 25.0

    # 3. Pure-feedback Industrial DCS-PID (anti-windup + CN110764545B slow-add/fast-cut + interlock)
    ind_kp: float = 30.0
    ind_ki: float = 0.42
    ind_kd: float = 160.0
    ind_deriv_ema_alpha: float = 0.21
    ind_int_limit_m3h: float = 55.0
    slew_up_m3h_per_min: float = 2.6       # "慢加" (slow acid increase to prevent AoB stacking)
    slew_down_m3h_per_min: float = 8.5     # "快减" (fast acid cutback against over-acidification)
    interlock_ph_threshold: float = 2.97   # Over-acid safety interlock threshold
    interlock_cut_m3h: float = 10.0

    # 4. 7-signal dual-path dynamic Feedforward + Industrial PID
    ff_kp: float = 31.0
    ff_ki: float = 0.50
    ff_kd: float = 165.0
    ff_lead_tau1_min: float = 32.0         # Lead-lag alignment between 1# feeds and 2# acid trim

    # 5. Supervisory 5-min calibration & bounded OU exploration parameters (Phase-2 V3.1)
    fb_5min_gain_scale: float = 1.00       # Unified 5-min feedback gain calibration factor ({1.0, 0.85, 0.7, 0.55})
    exp_sigma_m3h: float = 5.5             # Stationary OU exploration std for behavior FF+PID (m3/h)
    exp_clip_m3h: float = 12.0             # Exploration clip (+/-12 m3/h)
    exp_tau_min: float = 20.0              # OU correlation time constant (rho = exp(-5/20) = 0.779 at dt=5m)

    # 6. V2 3-DOF PID feedback retuning & anti-stiction deadband parameters (Stage 3)
    ind_g_fb: float = 1.00
    ind_ki_scale: float = 1.00
    ind_ctrl_deadband_ph: float = 0.00
    ind_exp_sigma_m3h: float = 4.5
    ff_g_fb: float = 1.00
    ff_ki_scale: float = 1.00
    ff_ctrl_deadband_ph: float = 0.00


@dataclass
class MultiRateConfig:
    """Supervisory 5-minute decision wrapper, 100-min warm-up protocol, and observable RL reward."""

    decision_minutes: int = 5
    window_len: int = 20                   # 20 x 5 min = 100 min causal sliding window (140-dim flat)
    warmup_steps: int = 20                 # 20 x 5 min = 100 min silent standard FF+PID warm-up
    episode_steps: int = 576               # 48 h * 60 / 5 = 576 supervisory steps (2880 physical min)
    gamma: float = 0.97                    # Effective horizon ~ 167 min; Q in [-100.0, +33.3]

    # C^0-continuous closed-form observable reward (uses ONLY pH3_meas & Fa_cmd)
    target_ph: float = 3.25
    band_low: float = 3.00
    band_high: float = 3.50
    in_band_quad_weight: float = 0.65      # r_track = +0.35 everywhere outside [3.0, 3.5]
    over_acid_lin_weight: float = 3.2
    over_acid_quad_coef: float = 2.0
    under_acid_lin_weight: float = 2.4
    under_acid_quad_coef: float = 2.5
    cmd_slew_weight: float = 0.12
    cmd_slew_norm_m3h: float = 25.0
    reward_clip_min: float = -3.0
    reward_clip_max: float = 1.0

    # V2 Stage 2.6 diverse shift-handover warmup (zero FF traces in obs[0], pH3(0) in [2.88, 3.62])
    enable_v2_diverse_warmup: bool = False
    warmup_sp_bias_bounds: tuple[float, float] = (-0.20, 0.28)


@dataclass
class RewardConfig:
    """Asymmetric interval reward penalizing pH < 3.0 (Fe dissolution) twice as heavily as pH > 3.5."""

    target_ph: float = 3.25
    band_low: float = 3.00
    band_high: float = 3.50
    in_band_quad_weight: float = 0.80
    over_acid_weight: float = 12.0         # Heavy penalty for pH < 3.0 (iron impurity surge)
    under_acid_weight: float = 6.0         # Moderate penalty for pH > 3.5 (incomplete ZnO leaching)
    slew_penalty_weight: float = 0.08
    slew_norm_m3h: float = 20.0


@dataclass
class LeachBenchmarkConfig:
    """Top-level configuration for 48h continuous 1-min neutral leaching simulation."""

    duration_hours: float = 48.0
    sample_minutes: int = 1
    history_len: int = 120                 # 120 min causal window (> 99 min 3-tank residence time)
    warm_jitter_std: float = 0.025         # Small warm-start perturbation around steady state
    version: Literal["v1", "v2"] = "v1"
    ablation_stage: AblationStage = "M0"

    plant: PlantConfig = field(default_factory=PlantConfig)
    disturbance: DisturbanceConfig = field(default_factory=DisturbanceConfig)
    instrument: InstrumentConfig = field(default_factory=InstrumentConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    multi_rate: MultiRateConfig = field(default_factory=MultiRateConfig)

    @property
    def max_steps(self) -> int:
        return int(round(self.duration_hours * 60.0 / self.sample_minutes))

    def validate(self) -> None:
        if self.sample_minutes != 1:
            raise ValueError("DCS sampling interval sample_minutes must be fixed at 1 min.")
        if self.duration_hours <= 0:
            raise ValueError("duration_hours must be positive.")
        if not (0.0 <= self.plant.calcine_f3_frac <= 0.05):
            raise ValueError("calcine_f3_frac must be in [0.0, 0.05].")
        if self.history_len < 100:
            raise ValueError("history_len should be >= 100 min to cover 3-tank residence time.")

    def to_dict(self) -> dict:
        return asdict(self)


def make_v2_config(
    stage: AblationStage = "M5",
    *,
    a1_grade_only: bool = False,
    a2_stiction_m3h: float | None = None,
) -> LeachBenchmarkConfig:
    """Build modular V2 configuration from M0 (exact V1) through M5 (full V2)."""
    cfg = LeachBenchmarkConfig()
    cfg.ablation_stage = stage
    if stage == "M0":
        return cfg

    # M1: Stage 1 self-consistent ZnO fast/slow kinetics + re-anchored nominal Fa* = 156.66 m3/h
    cfg.version = "v2"
    cfg.plant.theta_fast_zno = 0.72
    cfg.plant.k_zno_fast = 2.80
    cfg.plant.k_zno_slow = 1.20
    cfg.plant.fa_nom_m3h = 156.66
    if stage == "M1":
        return cfg

    # M2: Source batch jumps (calcine grade + mineralogy activity, Cf/Csup tank jumps, belt drift +-4.2%)
    cfg.disturbance.enable_v2_calcine_batches = True
    cfg.disturbance.enable_v2_mineralogy_jumps = not bool(a1_grade_only)
    cfg.disturbance.beta_sol_bounds = (0.850, 0.950)
    cfg.disturbance.enable_v2_acid_jumps = True
    cfg.disturbance.cf_bounds_gl = (144.0, 190.0)
    cfg.disturbance.cf_switch_hold_min_range = (300, 480)
    cfg.disturbance.cf_switch_ramp_min = 15.0
    cfg.disturbance.csup_bounds_gl = (18.5, 31.5)
    cfg.disturbance.csup_ou_tau_min = 75.0
    cfg.disturbance.csup_ou_sigma_gl = 3.4
    cfg.instrument.belt_bias_bounds = (-0.042, 0.042)
    cfg.instrument.belt_bias_sigma = 0.021
    if stage == "M2":
        return cfg

    # M3: Episode-level vessel volume / kinetic prefactor mismatch + unmeasured return water into 1#
    cfg.disturbance.enable_v2_vessel_mismatch = True
    cfg.disturbance.enable_v2_unmeasured_water = True
    if stage == "M3":
        return cfg

    # M4: Bypass pH probe 6-9m lag / fouling / periodic flush HOLD + inner-loop valve stiction (1.2% = 2.0 m3/h)
    cfg.instrument.enable_v2_ph_probe = True
    cfg.instrument.ph_drift_bounds = (-0.062, 0.062)
    cfg.instrument.ph_drift_sigma = 0.027
    cfg.instrument.valve_stiction_m3h = 2.0 if a2_stiction_m3h is None else float(a2_stiction_m3h)
    if stage == "M4":
        return cfg

    # M5 (Full V2): Diverse non-stationary shift-handover initial state + Stage-3 3-DOF retuned PID defaults
    cfg.multi_rate.enable_v2_diverse_warmup = True
    cfg.warm_jitter_std = 0.045
    cfg.controller.ind_g_fb = 1.10
    cfg.controller.ind_ki_scale = 1.15
    cfg.controller.ind_ctrl_deadband_ph = 0.00
    cfg.controller.ff_g_fb = 1.10
    cfg.controller.ff_ki_scale = 0.90
    cfg.controller.ff_ctrl_deadband_ph = 0.00
    if stage == "M5":
        return cfg

    # M6 (Module 1 + A2): Graded in-band Fe3+ hydrolysis (pH 3.0-3.45) + Csup-Fe3+ coupling + re-anchored FF/Fa*
    cfg.plant.enable_graded_fe_hydrolysis = True
    cfg.plant.ksp_fe_ref = 1.5e6
    cfg.plant.fe_hyd_exponent = 2.42
    cfg.plant.k_fe_hyd = 1.10
    cfg.plant.fe_hyd_softplus_mol = 0.0015
    cfg.plant.fa_nom_m3h = 149.18
    cfg.plant.csup_fe_hydrolysis_equiv_gl = 3.79
    cfg.disturbance.enable_v2_fe_sup_coupling = True
    cfg.disturbance.m_tot_bounds_th = (40.5, 51.5)
    cfg.disturbance.fsup_bounds_m3h = (235.0, 335.0)
    cfg.disturbance.fmix_bounds_m3h = (100.0, 185.0)
    cfg.disturbance.cf_bounds_gl = (150.0, 188.0)
    cfg.disturbance.beta_sol_bounds = (0.855, 0.945)
    cfg.controller.ind_g_fb = 2.70
    cfg.controller.ind_ki_scale = 1.20
    cfg.controller.ff_g_fb = 2.70
    cfg.controller.ff_ki_scale = 1.20
    return cfg
