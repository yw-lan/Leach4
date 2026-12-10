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

AblationStage = Literal["M0", "M1", "M2", "M3", "M4", "M5", "M6", "V2_1", "V2_1_2D", "V2_2_2D"]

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
    fa1_bounds_m3h: tuple[float, float] = (20.0, 175.0)
    fa2_bounds_m3h: tuple[float, float] = (0.0, 105.0)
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

    # V2.1 Stage-A Industrial Realism switches (all False in M0-M6 for 100% backward compatibility)
    enable_v21_wide_regimes: bool = False
    enable_v21_nonstationary_drift: bool = False
    enable_v21_discrete_shocks: bool = False
    v21_regime_hold_min_range: tuple[int, int] = (480, 960)       # 8 to 16 h per macro load regime
    v21_regime_ramp_min: float = 10.0                             # 10-min macro shift ramp (discrete shocks stay 2-3 min)
    v21_fmix_off_interval_range_min: tuple[int, int] = (540, 960)
    v21_fmix_off_dur_range_min: tuple[int, int] = (55, 130)       # ~11-15% OFF duration
    v21_fsup_surge_interval_range_min: tuple[int, int] = (480, 1020)
    v21_fsup_surge_dur_range_min: tuple[int, int] = (90, 220)
    v21_fsup_surge_mag_range_m3h: tuple[float, float] = (80.0, 130.0)
    v21_calc_drop_interval_range_min: tuple[int, int] = (1080, 1980)
    v21_calc_drop_dur_range_min: tuple[int, int] = (90, 180)
    v21_calc_drop_frac_range: tuple[float, float] = (0.32, 0.44)
    v21_episode_cf_base_bounds: tuple[float, float] = (141.0, 197.0)
    v21_episode_beta_base_bounds: tuple[float, float] = (0.855, 0.952)
    v21_episode_csup_base_bounds: tuple[float, float] = (17.5, 33.0)
    v21_fa_feasible_bounds_m3h: tuple[float, float] = (26.0, 242.0)

    # V2.1-2D Dual-Valve + 3# Calcine (M3) asynchronous 124h->120h spatial coupling switches
    enable_v21_dual_valve_and_m3: bool = False
    v21_cut_head_minutes: int = 0
    m1_bounds_th: tuple[float, float] = (13.0, 32.5)
    m2_bounds_th: tuple[float, float] = (9.0, 27.0)
    m12_copula_rho: float = 0.68
    m12_hold_min_range: tuple[int, int] = (150, 510)          # 2.5h to 8.5h active calcine holds
    m3_on_bounds_th: tuple[float, float] = (4.5, 12.0)
    m3_high_load_thr_th: float = 46.0
    m3_high_load_on_prob: float = 0.62
    m3_iso_shift_count_range: tuple[int, int] = (2, 4)        # 2 to 4 iso-total cross-tank shifts per 120h
    m3_iso_shift_dur_range_min: tuple[int, int] = (75, 150)
    m3_iso_shift_mag_bounds_th: tuple[float, float] = (5.0, 8.0)

    # V2.2-2D / V2.3 Step-2 Independent Semi-Markov Multi-Regime Week & Controllable Secondary Disturbance Switches
    enable_v22_regime_week: bool = False
    enable_secondary_disturbances: bool = True
    v22_target_regime_shares: tuple[float, float, float, float, float] = (0.38, 0.18, 0.16, 0.15, 0.13)
    # R1: Nominal Dual-Tank (38%, 12-22h; M1+M2 in (36.5, 50.0) t/h across empirical plant tiers)
    v22_r1_m1_bounds_th: tuple[float, float] = (20.0, 26.0)
    v22_r1_m2_bounds_th: tuple[float, float] = (15.0, 24.0)
    v22_r1_fsup_bounds_m3h: tuple[float, float] = (185.0, 455.0)
    v22_r1_fmix_bounds_m3h: tuple[float, float] = (85.0, 190.0)
    v22_r1_hold_min_range: tuple[int, int] = (760, 1380)
    # R2: Low-Load Long-Delay (18%, 13-24h; M1+M2 <= 36.5 t/h, covers 28-36 t/h including 20+15=35 t/h)
    v22_r2_m1_bounds_th: tuple[float, float] = (16.0, 20.0)
    v22_r2_m2_bounds_th: tuple[float, float] = (12.0, 16.0)
    v22_r2_fsup_bounds_m3h: tuple[float, float] = (185.0, 420.0)
    v22_r2_fmix_bounds_m3h: tuple[float, float] = (76.0, 165.0)
    v22_r2_hold_min_range: tuple[int, int] = (780, 1440)
    # R3: High-Load 3-Tank Overflow (16%, 12.7-23h; M1+M2 >= 50.0 t/h causally opens M3 in {5, 7, 10, 12} t/h)
    v22_r3_m1_bounds_th: tuple[float, float] = (25.0, 30.0)
    v22_r3_m2_bounds_th: tuple[float, float] = (25.0, 26.0)
    v22_r3_m3_bounds_th: tuple[float, float] = (5.0, 12.0)
    v22_r3_fsup_bounds_m3h: tuple[float, float] = (230.0, 455.0)
    v22_r3_fmix_bounds_m3h: tuple[float, float] = (95.0, 198.0)
    v22_r3_hold_min_range: tuple[int, int] = (760, 1380)
    # R4a: Iso-Total Cross-Tank Shift + Hydraulic Settling Wake (15% total: 2.75-5.25h shift + 105m post-return wake)
    v22_r4a_m3_bounds_th: tuple[float, float] = (5.0, 10.0)
    v22_r4a_tiers_th: tuple[float, ...] = (5.0, 7.0, 8.0, 10.0)
    v22_r4a_phys_hold_min_range: tuple[int, int] = (165, 315)
    v22_r4a_wake_min: int = 105
    v22_r4a_hold_min_range: tuple[int, int] = (270, 420)
    v22_r4a_ramp_min_range: tuple[int, int] = (8, 12)
    # R4b: Mixed-Liquor Pump-Off + Post-Restart Wake (13% total: 50-115m Fmix=0 + 95m post-restart wake)
    v22_r4b_fsup_bounds_m3h: tuple[float, float] = (300.0, 455.0)
    v22_r4b_phys_hold_min_range: tuple[int, int] = (50, 115)
    v22_r4b_wake_min: int = 95
    v22_r4b_hold_min_range: tuple[int, int] = (145, 210)
    v22_r4b_ramp_min_range: tuple[int, int] = (3, 6)
    # Multi-axis asynchronous stepping & hydraulic settling wake durations (calibrated to Zhuzhou DCS & V3 clocks)
    v22_calcine_tier_hold_min_range: tuple[int, int] = (185, 460)
    v22_calcine_step_ramp_min_range: tuple[int, int] = (8, 14)
    v22_feeder_stagger_min_range: tuple[int, int] = (45, 105)
    v22_m3_overflow_threshold_th: float = 50.0
    v22_m3_overflow_hold_min_range: tuple[int, int] = (115, 300)
    v22_m3_shoulder_prob: float = 0.065
    v22_fsup_async_hold_min_range: tuple[int, int] = (150, 370)
    v22_fsup_async_bounds_m3h: tuple[float, float] = (185.0, 455.0)
    v22_fsup_load_coupling: float = 3.6
    # V2.3 Step-2 C^1 smooth Fsup surges & R4b lagged Fsup compensation shock (strictly OFAT; rng_prim/rng_sec untouched)
    v23_fsup_async_std_m3h: float = 28.0
    v23_fsup_clip_bounds_m3h: tuple[float, float] = (180.0, 462.0)
    v23_fsup_surge_interval_min_range: tuple[int, int] = (660, 1080)
    v23_fsup_surge_hold_min_range: tuple[int, int] = (75, 180)
    v23_fsup_surge_mag_m3h_range: tuple[float, float] = (65.0, 100.0)
    v23_fsup_surge_ramp_min_range: tuple[int, int] = (8, 12)
    v23_r4b_fsup_comp_headroom_thr_m3h: float = 385.0
    v23_r4b_fsup_comp_mag_m3h_range: tuple[float, float] = (65.0, 105.0)
    v23_r4b_fsup_comp_ramp_min_range: tuple[int, int] = (8, 12)
    v23_fa_feas_bounds_m3h: tuple[float, float] = (32.0, 255.0)
    v22_fmix_async_hold_min_range: tuple[int, int] = (145, 360)
    v22_fmix_async_bounds_m3h: tuple[float, float] = (76.0, 198.0)
    v22_hidden_cf_wake_min: int = 115
    v22_hidden_comp_wake_min: int = 105
    v22_feed_step_wake_min: int = 95
    # Legacy transition ranges kept for config snapshot compatibility
    v22_macro_ramp_min_range: tuple[int, int] = (10, 18)
    v22_m12_async_offset_min_range: tuple[int, int] = (45, 105)
    v22_liq_substep_hold_min_range: tuple[int, int] = (180, 440)
    v22_liq_substep_delta_m3h_range: tuple[float, float] = (18.0, 36.0)
    # Primary unmeasured batch shifts (always ON, 12-26h, 25-45m cosine transition)
    v22_primary_batch_hold_min_range: tuple[int, int] = (720, 1560)
    v22_primary_batch_ramp_min_range: tuple[int, int] = (25, 45)
    v22_cf_bounds_gl: tuple[float, float] = (145.0, 195.0)
    v22_cf_ripple_gl: float = 2.5
    v22_beta_bounds: tuple[float, float] = (0.865, 0.945)
    v22_beta_ripple: float = 0.004
    # Secondary disturbance bounds (active when enable_secondary_disturbances=True)
    v22_sec_csup_bounds_gl: tuple[float, float] = (20.0, 30.0)
    v23_csup_hold_min_range: tuple[int, int] = (300, 600)
    v23_csup_ramp_min_range: tuple[int, int] = (15, 30)
    v22_sec_cmix_bounds_gl: tuple[float, float] = (1.8, 3.2)
    v22_sec_temp_bounds_c: tuple[float, float] = (68.0, 72.0)
    v22_sec_unmeas_bounds_m3h: tuple[float, float] = (0.0, 3.2)
    v22_sec_theta_fast_bounds: tuple[float, float] = (0.58, 0.78)
    v22_sec_mult_slow_bounds: tuple[float, float] = (0.80, 1.12)
    v23_min_hold_min_range: tuple[int, int] = (360, 720)
    v23_min_ramp_min_range: tuple[int, int] = (15, 30)
    v23_ood_mode: bool = False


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
    sigma_m3_th: float = 0.06
    belt_bias_bounds: tuple[float, float] = (-0.035, 0.035)
    belt_bias_tau_min: float = 210.0
    belt_bias_sigma: float = 0.018
    expose_m3_meas: bool = False  # Keep 7-channel DCS interface when M3# = 0

    # V2.1-2D / V2.3 independent dual-valve mechanical stiction, zero-seating, slew & header-pressure drift
    stiction_fa1_m3h: float = 1.2
    stiction_fa2_m3h: float = 0.8
    fa2_zero_seat_m3h: float = 0.5
    dual_valve_max_slew_m3h_per_min: float = 12.0
    enable_valve_gain_drift: bool = False
    valve_gain_drift_bounds: tuple[float, float] = (-0.06, 0.06)
    valve_gain_drift_tau_min: float = 180.0
    valve_gain_drift_sigma: float = 0.032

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

    # 7. V2.1 Stage-A realistic workshop controller flags (all False/nominal in M0-M6)
    v21_static_ff_mode: bool = False
    v21_sp_lean_ph: float = 0.0
    v21_exp_sigma_m3h: float = 2.0
    v21_exp_clip_m3h: float = 5.0


@dataclass
class MultiRateConfig:
    """Supervisory 5-minute decision wrapper, 100-min warm-up protocol, and observable RL reward."""

    decision_minutes: int = 5
    window_len: int = 20                   # 20 x 5 min = 100 min causal sliding window (140-dim or 160-dim flat)
    obs_channels: int = 7                  # 7 in 1D (M0-V2_1), 8 in V2_1_2D (adds M3_meas)
    act_dim: int = 1                       # 1 in 1D (Fa_cmd), 2 in V2_1_2D ([Fa1_cmd, Fa2_cmd])
    warmup_steps: int = 20                 # 20 x 5 min = 100 min silent standard FF+PID warm-up (0 in V2_1_2D)
    cut_head_steps: int = 0                # 48 x 5 min = 240 min (4h) continuous non-oracle cut-head in V2_1_2D
    episode_steps: int = 576               # 48 h * 60 / 5 = 576 supervisory steps (1440 for 120h in V2_1_2D)
    gamma: float = 0.97                    # Effective horizon ~ 167 min; Q in [-100.0, +33.3]

    # Zero-oracle-leakage 2D dual-valve observable reward envelope parameters
    dual_slew_norm_m3h: float = 20.0
    fa1_min_acid_ore_ratio: float = 1.45   # Observable Tank-1# min acid-to-calcine ratio (m3/t) against sludging
    fa1_sludge_weight: float = 0.35
    fa2_split_comfort_max: float = 0.42    # Zero penalty anywhere in Fa2/(Fa1+Fa2) <= 0.42
    fa2_split_weight: float = 1.80

    @property
    def obs_dim(self) -> int:
        return int(self.window_len * self.obs_channels)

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

    # V2.2-2D zero-crossing bounded [-1, +1] observable reward & fixed noise-free cut-head flags
    use_v22_zero_crossing_reward: bool = False
    use_v22_fixed_cut_head: bool = False
    v22_over_tanh_scale: float = 0.18
    v22_under_tanh_scale: float = 0.24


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
    if stage == "M6":
        return cfg

    if stage == "V2_1_2D":
        return make_v21_2d_config(a1_grade_only=a1_grade_only, a2_stiction_m3h=a2_stiction_m3h)
    if stage == "V2_2_2D":
        return make_v22_2d_config(enable_secondary_disturbances=not bool(a1_grade_only), a2_stiction_m3h=a2_stiction_m3h)

    # V2_1 (Stage-A): Re-anchor on clean M5 physics (no M6 Fe-wall shortcut) + wide regimes + nonstationary drift + discrete shocks
    return make_v21_config(a1_grade_only=a1_grade_only, a2_stiction_m3h=a2_stiction_m3h)


def make_v21_config(
    *,
    a1_grade_only: bool = False,
    a2_stiction_m3h: float | None = None,
) -> LeachBenchmarkConfig:
    """Build V2.1 Stage-A industrial realism benchmark config (1D Fa_cmd, 7-channel DCS obs).

    Preserves the 24-state M5 mechanistic ODE & 140-dim/1D RL contract while introducing:
      1. 3-tier macro load regime switching (~3x liquid flow Q & residence time tau span)
      2. Non-stationary dual-timescale hidden composition drift (no 6h ping-pong)
      3. Discrete switch shocks (Fmix ON/OFF stops, Fsup fast surges, controllable calcine drops)
      4. Realistic over-acid dominance & actuator boundary approach (Fa in [15, 260] m3/h)
      5. Moderately idealized complementary-weakness behavior pool (low-amplitude exploration)
    """
    cfg = make_v2_config("M5", a1_grade_only=a1_grade_only, a2_stiction_m3h=a2_stiction_m3h)
    cfg.ablation_stage = "V2_1"
    cfg.version = "v2"

    # Widen actuator span so LOW/MID/HIGH macro regimes are all physically controllable
    cfg.plant.fa_min_m3h = 15.0
    cfg.plant.fa_max_m3h = 260.0

    # Wide physical bounds & V2.1 disturbance engines
    d = cfg.disturbance
    d.m_tot_bounds_th = (18.0, 66.0)
    d.fsup_bounds_m3h = (180.0, 465.0)
    d.fmix_bounds_m3h = (0.0, 230.0)
    d.cf_bounds_gl = (135.0, 202.0)
    d.csup_bounds_gl = (15.0, 36.0)
    d.beta_sol_bounds = (0.835, 0.960)
    d.theta_fast_batch_bounds = (0.50, 0.82)
    d.mult_slow_batch_bounds = (0.60, 1.35)
    d.enable_v21_wide_regimes = True
    d.enable_v21_nonstationary_drift = True
    d.enable_v21_discrete_shocks = True

    # Realistic workshop baseline controller tuning: symmetric slew, severe-only interlock,
    # slight acid-rich operating lean, and anti-stiction integral deadzone + damped Ki (eliminates 3.5h stick-slip limit cycle)
    c = cfg.controller
    c.interlock_ph_threshold = 2.70
    c.interlock_cut_m3h = 5.0
    c.slew_up_m3h_per_min = 6.5
    c.slew_down_m3h_per_min = 6.5
    c.ind_int_limit_m3h = 165.0
    c.ind_g_fb = 1.00
    c.ind_ki_scale = 0.75
    c.ind_ctrl_deadband_ph = 0.052
    c.ff_g_fb = 0.82
    c.ff_ki_scale = 0.50
    c.ff_ctrl_deadband_ph = 0.052
    c.v21_sp_lean_ph = -0.06
    c.manual_check_interval_min = 10
    c.manual_deadband = 0.07
    c.manual_quant_step_m3h = 3.5
    c.manual_ff_attention = 0.75
    c.exp_sigma_m3h = 2.0
    c.exp_clip_m3h = 5.0
    c.ind_exp_sigma_m3h = 2.0
    c.v21_exp_sigma_m3h = 2.0
    c.v21_exp_clip_m3h = 5.0
    c.v21_static_ff_mode = True
    return cfg


def make_v21_2d_config(
    *,
    a1_grade_only: bool = False,
    a2_stiction_m3h: float | None = None,
) -> LeachBenchmarkConfig:
    """Build V2.1-2D spatial benchmark config: 2D Dual-Valve [Fa1, Fa2] + 3# Calcine (M3) + 120h (cut 4h).

    Upgrades V2.1 from 1D total-acid / 2-tank calcine to:
      1. 2D independent spent-acid valves: Fa1 in [20, 175] m3/h (Tank 1# slow primary) & Fa2 in [0, 105] m3/h (Tank 2# fast trim + zero-seating)
      2. 3-tank calcine spatial coupling (M1, M2, M3): Copula M1/M2 plateaus + M3 Mode-A high-load overflow & Mode-B Iso-Total cross-tank shift
      3. 8-channel zero-leakage DCS historian -> 20 x 8 = 160D causal RL state, 2D [-1, 1]^2 absolute flow action
      4. 124h continuous non-oracle simulation chopping off first 4h (48 steps) -> 120h (1440 steps) per campaign.
    """
    cfg = make_v21_config(a1_grade_only=a1_grade_only, a2_stiction_m3h=a2_stiction_m3h)
    cfg.ablation_stage = "V2_1_2D"
    cfg.duration_hours = 120.0

    # Dual-valve physical bounds
    cfg.plant.fa1_bounds_m3h = (20.0, 175.0)
    cfg.plant.fa2_bounds_m3h = (0.0, 105.0)
    cfg.plant.fa_min_m3h = 20.0
    cfg.plant.fa_max_m3h = 280.0

    # 124h -> 120h asynchronous 3-tank calcine & C^1-smooth disturbance generator
    d = cfg.disturbance
    d.enable_v21_dual_valve_and_m3 = True
    d.v21_cut_head_minutes = 240
    d.v21_fa_feasible_bounds_m3h = (26.0, 252.0)

    # 8-channel DCS instrumentation with realistic smelter transmitter damping & belt calibration drift
    inst = cfg.instrument
    inst.expose_m3_meas = True
    inst.sigma_fa1_m3h = 0.22
    inst.sigma_fa2_m3h = 0.18
    inst.sigma_m1_th = 0.08
    inst.sigma_m2_th = 0.06
    inst.sigma_m3_th = 0.06
    inst.sigma_fsup_m3h = 0.35
    inst.sigma_fmix_m3h = 0.25
    inst.ph_noise_sigma = 0.010
    inst.ph_ar1_rho = 0.85
    inst.belt_bias_bounds = (-0.065, 0.065)
    inst.belt_bias_sigma = 0.026
    inst.stiction_fa1_m3h = 1.2 if a2_stiction_m3h is None else float(a2_stiction_m3h)
    inst.stiction_fa2_m3h = 0.8 if a2_stiction_m3h is None else float(0.67 * a2_stiction_m3h)
    inst.fa2_zero_seat_m3h = 0.5
    inst.dual_valve_max_slew_m3h_per_min = 12.0

    # 160D / 2D supervisory wrapper with native 4h (48-step) continuous cut-head
    mr = cfg.multi_rate
    mr.obs_channels = 8
    mr.act_dim = 2
    mr.warmup_steps = 0
    mr.cut_head_steps = 48
    mr.episode_steps = 1440
    return cfg


def make_v22_2d_config(
    *,
    enable_secondary_disturbances: bool = True,
    a2_stiction_m3h: float | None = None,
    ood_mode: bool = False,
) -> LeachBenchmarkConfig:
    """Build V2.3-final 2D industrial benchmark configuration (Val-ID when ood_mode=False, Test-OOD when True).

    Key design features (V2.3 final):
      1. Nominal working point anchored cleanly to R1 (M1=22.5, M2=18.5 -> M_tot=41.0 t/h,
         Fsup=285, Fmix=135 m3/h, Cf=170 g/L, beta_sol=0.910, Fa_nom=132.8 m3/h, alpha_acid=0.72).
      2. Realistic unmeasured chemical & mineralogy switches:
         - ID (`ood_mode=False`): Cf in [142, 198] g/L (6-12h), beta in [0.85, 0.95], Csup in [20, 30] g/L (5-10h),
           theta_fast in [0.58, 0.78], mult_slow in [0.80, 1.12] (6-12h).
         - OOD (`ood_mode=True`): Cf in [132, 208] g/L (4-7h), beta in [0.83, 0.955], Csup in [17, 33] g/L (4-8h),
           coarse slow-leaching calcine theta_fast in [0.45, 0.62], mult_slow in [0.60, 0.85], stronger Fsup surges.
      3. Realistic bypass pH probe (`enable_v2_ph_probe=True`, 6-9m delay + fouling + flush HOLD; 10-12m in OOD)
         and non-ideal dual spent-acid valves (`valve_tau=2.2m`, slew `3.2 m3/h/min`, stiction `2.5/2.0 m3/h`,
         plus `±6%` header-pressure/pump-efficacy slow drift; `±8%` in OOD).
      4. C^0-continuous zero-crossing bounded [-1, +1] observable reward (unchanged) + independent safety cost.
    """
    cfg = make_v21_2d_config(a1_grade_only=not enable_secondary_disturbances, a2_stiction_m3h=a2_stiction_m3h)
    cfg.ablation_stage = "V2_3_OOD" if ood_mode else "V2_2_2D"
    cfg.duration_hours = 120.0
    cfg.warm_jitter_std = 0.020

    # 1. Re-anchor PlantConfig to R1 nominal steady state (Fa1=95.6, Fa2=37.2 -> pH3_true=3.248)
    p = cfg.plant
    p.m_tot_nom_th = 41.0
    p.alpha_calc_nom = 22.5 / 41.0
    p.calcine_f3_frac = 0.0
    p.fsup_nom_m3h = 285.0
    p.fmix_nom_m3h = 135.0
    p.cf_nom_gl = 170.0
    p.csup_nom_gl = 25.0
    p.cmix_nom_gl = 2.5
    p.beta_sol_nom = 0.910
    p.fa_nom_m3h = 132.8
    p.alpha_acid_nom = 0.72
    p.fa1_bounds_m3h = (20.0, 175.0)
    p.fa2_bounds_m3h = (0.0, 105.0)
    p.fa_min_m3h = 20.0
    p.fa_max_m3h = 280.0

    # 2. Configure V2.3 disturbance engine (ID vs OOD chemical/mineralogy stress)
    d = cfg.disturbance
    d.enable_v22_regime_week = True
    d.enable_secondary_disturbances = bool(enable_secondary_disturbances)
    d.v23_ood_mode = bool(ood_mode)

    if ood_mode:
        d.v22_cf_bounds_gl = (132.0, 208.0)
        d.cf_bounds_gl = (132.0, 208.0)
        d.v22_beta_bounds = (0.830, 0.955)
        d.beta_sol_bounds = (0.830, 0.955)
        d.v22_primary_batch_hold_min_range = (240, 420)
        d.v22_primary_batch_ramp_min_range = (10, 15)
        d.v22_cf_ripple_gl = 4.0
        d.v22_beta_ripple = 0.006
        d.v23_fsup_surge_interval_min_range = (420, 720)
        d.v23_fsup_surge_mag_m3h_range = (80.0, 120.0)
    else:
        d.v22_cf_bounds_gl = (146.0, 194.0)
        d.cf_bounds_gl = (146.0, 194.0)
        d.v22_beta_bounds = (0.860, 0.950)
        d.beta_sol_bounds = (0.860, 0.950)
        d.v22_primary_batch_hold_min_range = (480, 840)
        d.v22_primary_batch_ramp_min_range = (15, 25)
        d.v22_cf_ripple_gl = 3.0
        d.v22_beta_ripple = 0.0045

    if enable_secondary_disturbances:
        d.enable_v2_vessel_mismatch = True
        d.vessel_vol_mult_bounds = (0.92, 1.06) if ood_mode else (0.97, 1.03)
        d.kinetic_prefactor_mult_bounds = (0.92, 1.06) if ood_mode else (0.97, 1.03)
        d.enable_v2_unmeasured_water = True
        d.f_unmeas_bounds_m3h = (0.0, 4.5) if ood_mode else (0.0, 3.2)
        if ood_mode:
            d.v22_sec_csup_bounds_gl = (17.0, 33.0)
            d.csup_bounds_gl = (17.0, 33.0)
            d.v23_csup_hold_min_range = (240, 480)
            d.v23_csup_ramp_min_range = (12, 22)
            d.v22_sec_theta_fast_bounds = (0.45, 0.62)
            d.theta_fast_batch_bounds = (0.45, 0.62)
            d.v22_sec_mult_slow_bounds = (0.60, 0.85)
            d.mult_slow_batch_bounds = (0.60, 0.85)
            d.v23_min_hold_min_range = (240, 480)
            d.v23_min_ramp_min_range = (12, 22)
        else:
            d.v22_sec_csup_bounds_gl = (21.0, 29.0)
            d.csup_bounds_gl = (21.0, 29.0)
            d.v23_csup_hold_min_range = (420, 720)
            d.v23_csup_ramp_min_range = (15, 30)
            d.v22_sec_theta_fast_bounds = (0.62, 0.78)
            d.theta_fast_batch_bounds = (0.62, 0.78)
            d.v22_sec_mult_slow_bounds = (0.85, 1.12)
            d.mult_slow_batch_bounds = (0.85, 1.12)
            d.v23_min_hold_min_range = (480, 840)
            d.v23_min_ramp_min_range = (15, 30)
        d.cmix_bounds_gl = (1.8, 3.2)
        d.temp_bounds_c = (68.0, 72.0)
    else:
        d.enable_v2_vessel_mismatch = False
        d.vessel_vol_mult_bounds = (1.0, 1.0)
        d.kinetic_prefactor_mult_bounds = (1.0, 1.0)
        d.enable_v2_unmeasured_water = False
        d.f_unmeas_bounds_m3h = (0.0, 0.0)
        d.v22_sec_csup_bounds_gl = (25.0, 25.0)
        d.csup_bounds_gl = (25.0, 25.0)
        d.cmix_bounds_gl = (2.5, 2.5)
        d.temp_bounds_c = (70.0, 70.0)
        d.v22_sec_theta_fast_bounds = (0.72, 0.72)
        d.theta_fast_batch_bounds = (0.72, 0.72)
        d.v22_sec_mult_slow_bounds = (1.0, 1.0)
        d.mult_slow_batch_bounds = (1.0, 1.0)

    # 3. Realistic industrial instrumentation: fouled bypass pH probe + non-ideal pneumatic/VFD valves
    inst = cfg.instrument
    inst.expose_m3_meas = True
    inst.enable_v2_ph_probe = True
    if ood_mode:
        inst.ph_v2_delay_range_min = (10, 12)
        inst.ph_v2_tau_clean_min = 4.5
        inst.ph_v2_tau_fouled_min = 7.5
    else:
        inst.ph_v2_delay_range_min = (5, 8)
        inst.ph_v2_tau_clean_min = 2.2
        inst.ph_v2_tau_fouled_min = 4.5
    inst.ph_v2_fouling_span_min = 840.0
    inst.ph_v2_flush_interval_range_min = (720, 960)
    inst.ph_v2_flush_hold_min = 4
    inst.ph_delay_min = 3
    inst.ph_cell_tau_min = 2.0

    inst.valve_tau_min = 2.2 if ood_mode else 2.0
    inst.dual_valve_max_slew_m3h_per_min = 3.2 if ood_mode else 3.5
    default_st1 = 2.5 if ood_mode else 2.2
    default_st2 = 2.0 if ood_mode else 1.8
    inst.stiction_fa1_m3h = default_st1 if a2_stiction_m3h is None else float(a2_stiction_m3h)
    inst.stiction_fa2_m3h = default_st2 if a2_stiction_m3h is None else float(0.80 * a2_stiction_m3h)
    inst.fa2_zero_seat_m3h = 0.5
    inst.enable_valve_gain_drift = bool(enable_secondary_disturbances)
    inst.valve_gain_drift_bounds = (-0.08, 0.08) if ood_mode else (-0.045, 0.045)
    inst.valve_gain_drift_tau_min = 180.0
    inst.valve_gain_drift_sigma = 0.042 if ood_mode else 0.024

    if enable_secondary_disturbances:
        inst.belt_bias_bounds = (-0.025, 0.025) if ood_mode else (-0.018, 0.018)
        inst.belt_bias_sigma = 0.011 if ood_mode else 0.008
        inst.ph_drift_bounds = (-0.028, 0.028) if ood_mode else (-0.018, 0.018)
        inst.ph_drift_sigma = 0.012 if ood_mode else 0.008
    else:
        inst.belt_bias_bounds = (0.0, 0.0)
        inst.belt_bias_sigma = 0.0
        inst.ph_drift_bounds = (0.0, 0.0)
        inst.ph_drift_sigma = 0.0

    # 4. Controller defaults: remove artificial lean; lag-safe pure-feedback PID tuning for 99-129m 3-tank delay
    c = cfg.controller
    c.v21_sp_lean_ph = 0.0
    c.v21_static_ff_mode = True
    c.target_ph = 3.25
    c.band_low = 3.00
    c.band_high = 3.50
    c.ind_kp = 12.0
    c.ind_ki = 0.042
    c.ind_kd = 42.0
    c.ind_int_limit_m3h = 75.0
    c.ind_g_fb = 1.0
    c.ind_ki_scale = 1.0
    c.ind_ctrl_deadband_ph = 0.075

    # 5. Zero-crossing [-1, +1] observable reward & unified 4h cut-head
    mr = cfg.multi_rate
    mr.obs_channels = 8
    mr.act_dim = 2
    mr.warmup_steps = 0
    mr.cut_head_steps = 48
    mr.episode_steps = 1440
    mr.gamma = 0.97
    mr.use_v22_zero_crossing_reward = True
    mr.use_v22_fixed_cut_head = True
    mr.v22_over_tanh_scale = 0.18
    mr.v22_under_tanh_scale = 0.24
    mr.cmd_slew_weight = 0.06
    mr.dual_slew_norm_m3h = 20.0
    mr.fa1_min_acid_ore_ratio = 1.90
    mr.fa1_sludge_weight = 0.25
    mr.fa2_split_comfort_max = 0.46
    mr.fa2_split_weight = 0.35
    mr.reward_clip_min = -1.0
    mr.reward_clip_max = 1.0
    return cfg


def make_v23_ood_config(*, a2_stiction_m3h: float | None = None) -> LeachBenchmarkConfig:
    """Build V2.3 Test-OOD stress configuration (sharp ±22% Cf, ±32% Csup, slow-leaching calcine, heavy fouling)."""
    return make_v22_2d_config(enable_secondary_disturbances=True, a2_stiction_m3h=a2_stiction_m3h, ood_mode=True)
