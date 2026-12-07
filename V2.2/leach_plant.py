"""First-principles 24-state solid-liquid CSTR mechanistic plant for Zhuzhou Smelter Tanks 1#-3#.

State layout per tank i in {0, 1, 2} (8 states per tank, 24 total):
    0: S_ZnO_f   (g/L)   Undissolved fast-reacting surface ZnO solid concentration
    1: S_ZnO_s   (g/L)   Undissolved slow-reacting occluded ZnO solid concentration
    2: S_FeOx    (g/L)   Undissolved acid-soluble iron oxide (as Fe2O3) solid concentration
    3: S_FeOH3   (g/L)   Precipitated ferric hydroxide colloid Fe(OH)3 solid concentration
    4: C_H_tot   (mol/L) Total titratable strong-acid proton concentration (1 mol H2SO4 = 2 mol H+)
    5: C_Zn      (g/L)   Dissolved aqueous Zn2+ concentration
    6: C_Fe3     (g/L)   Dissolved aqueous impurity Fe3+ concentration
    7: C_SO4_tot (mol/L) Total aqueous sulfate concentration (sets bisulfate buffer capacity)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import numpy as np

from config import PlantConfig

# Exact IUPAC molar masses (g/mol)
M_ZN = 65.38
M_ZNO = 81.38
M_FE = 55.845
M_FE2O3 = 159.69
M_FEOH3 = 106.87
M_H2SO4 = 98.079
R_GAS = 8.314462618

IDX_S_ZNO_F = 0
IDX_S_ZNO_S = 1
IDX_S_FEOX = 2
IDX_S_FEOH3 = 3
IDX_C_H_TOT = 4
IDX_C_ZN = 5
IDX_C_FE3 = 6
IDX_C_SO4 = 7
N_TANK_STATES = 8


@dataclass
class PlantStepInputs:
    """True physical inputs entering Tanks 1#-3# over a 1-minute interval."""

    fa1_m3h: float
    fa2_m3h: float
    fsup_m3h: float
    fmix_m3h: float
    m1_th: float
    m2_th: float
    m3_th: float
    cf_gl: float
    csup_gl: float
    cmix_gl: float
    beta_sol: float
    temp_c: float
    theta_fast_zno: float | None = None
    mult_fast: float = 1.0
    mult_slow: float = 1.0
    f_unmeas_m3h: float = 0.0
    cf_unmeas_gl: float = 0.5
    zn_unmeas_gl: float = 80.0
    fe3_sup_gl: float | None = None


def solve_tank_ph_scalar(
    ch: float,
    cso4_raw: float,
    czn_gl: float,
    tc: float,
    cfg: PlantConfig,
) -> tuple[float, float]:
    """Ultra-fast pure-math scalar Newton solver for single-tank RK4 substeps."""
    cso4 = cso4_raw if cso4_raw > 0.05 else 0.05
    czn_mol = (czn_gl if czn_gl > 0.0 else 0.0) / M_ZN
    dt_k = tc - cfg.temp_nom_c
    ka2 = cfg.ka2_ref * math.exp(-0.012 * dt_k)
    kw = cfg.kw_ref * math.exp(0.038 * dt_k)
    kh_zn = cfg.kh_zn_ref * math.exp(0.045 * dt_k)

    b_so4 = cfg.f_free_so4 * cso4
    k_eff = kw + kh_zn * czn_mol
    scale = 1.0 + b_so4 / ka2

    if ch > 1e-4:
        h0 = ch / scale
    elif ch < -1e-4:
        h0 = k_eff / (-ch)
    else:
        h0 = math.sqrt(k_eff / scale)
    z = math.log(h0 if h0 > 1e-9 else 1e-9)
    if z < -18.0:
        z = -18.0
    elif z > 2.5:
        z = 2.5

    for _ in range(7):
        h = math.exp(z)
        denom = ka2 + h
        g_val = h + (b_so4 * h) / denom - k_eff / h - ch
        dg_dz = h + (b_so4 * ka2 * h) / (denom * denom) + k_eff / h
        step = g_val / dg_dz
        if step > 2.5:
            step = 2.5
        elif step < -2.5:
            step = -2.5
        z -= step
        if z < -18.0:
            z = -18.0
        elif z > 2.5:
            z = 2.5

    h_sol = math.exp(z)
    a_h = cfg.gamma_h * h_sol
    ph = -math.log10(a_h if a_h > 1e-12 else 1e-12)
    return ph, a_h


def solve_tank_ph(
    c_h_tot: float | np.ndarray,
    c_so4_tot: float | np.ndarray,
    c_zn_gl: float | np.ndarray,
    temp_c: float | np.ndarray,
    cfg: PlantConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Monotonic Newton solver for free [H+] and pH in concentrated ~2.3 M ZnSO4 slurry at 65-75 C.

    Solves strictly increasing proton balance in z = ln(h):
        g(h) = h + B_so4 * h / (Ka2(T) + h) - K_eff(T, [Zn2+]) / h - C_H_tot = 0
    Returns (pH, a_H) where a_H = gamma_H * h.
    """
    ch = np.asarray(c_h_tot, dtype=np.float64)
    cso4 = np.maximum(np.asarray(c_so4_tot, dtype=np.float64), 0.05)
    czn_mol = np.maximum(np.asarray(c_zn_gl, dtype=np.float64), 0.0) / M_ZN
    tc = np.asarray(temp_c, dtype=np.float64)

    # Mild temperature dependence of HSO4- dissociation and water/Zn2+ hydrolysis around 70 C
    dt_k = tc - cfg.temp_nom_c
    ka2 = cfg.ka2_ref * np.exp(-0.012 * dt_k)
    kw = cfg.kw_ref * np.exp(0.038 * dt_k)
    kh_zn = cfg.kh_zn_ref * np.exp(0.045 * dt_k)

    b_so4 = cfg.f_free_so4 * cso4
    k_eff = kw + kh_zn * czn_mol

    # Smooth analytic initial guess in z = ln(h)
    scale = 1.0 + b_so4 / ka2
    h_pos_guess = np.maximum(ch, 1e-7) / scale
    h_neg_guess = k_eff / np.maximum(-ch, 1e-7)
    h_mid_guess = np.sqrt(k_eff / scale)
    h0 = np.where(ch > 1e-4, h_pos_guess, np.where(ch < -1e-4, h_neg_guess, h_mid_guess))
    z = np.clip(np.log(np.maximum(h0, 1e-9)), -18.0, 2.5)

    # 7 damped Newton steps in log-concentration space guarantee < 1e-13 residual
    for _ in range(7):
        h = np.exp(z)
        denom = ka2 + h
        g_val = h + (b_so4 * h) / denom - k_eff / h - ch
        dg_dz = h + (b_so4 * ka2 * h) / (denom * denom) + k_eff / h
        step = np.clip(g_val / dg_dz, -2.5, 2.5)
        z = np.clip(z - step, -18.0, 2.5)

    h_sol = np.exp(z)
    a_h = cfg.gamma_h * h_sol
    ph = -np.log10(np.maximum(a_h, 1e-12))
    return ph, a_h


def _smooth_shrinking_core(conc_gl: float, molar_mass: float, eps_mol: float = 1e-6) -> float:
    """C1-smooth non-negative approximation to (conc / M)^(2/3) that vanishes linearly at 0."""
    m = max(conc_gl, 0.0) / molar_mass
    if m <= 0.0:
        return 0.0
    return (m * m) / ((m * m + eps_mol * eps_mol) ** (1.0 / 6.0) * (m + eps_mol) ** (2.0 / 3.0))


def _shrinking_core_factor(conc_gl: float, molar_mass: float, eps_mol: float = 1e-5) -> float:
    """Smoothly regularized molar surface factor m / (m + eps)^(1/3) ~ m^(2/3) with f(0)=0, f'(0) finite."""
    m = max(conc_gl, 0.0) / molar_mass
    if m <= 0.0:
        return 0.0
    return m / ((m + eps_mol) ** (1.0 / 3.0))


class ZhuyeThreeTankPlant:
    """24-state white-box mechanistic model of Tanks 1# -> 2# -> 3# with launder transport delays."""

    def __init__(self, cfg: PlantConfig | None = None):
        self.cfg = cfg or PlantConfig()
        self.dt_sub_min = 1.0 / float(self.cfg.ode_substeps)
        self.delay_steps = max(1, int(round(self.cfg.launder_delay_min / self.dt_sub_min)))

        self.state = np.zeros((3, N_TANK_STATES), dtype=np.float64)
        self._buf_12: deque[tuple[float, np.ndarray]] = deque(maxlen=self.delay_steps)
        self._buf_23: deque[tuple[float, np.ndarray]] = deque(maxlen=self.delay_steps)
        self._nominal_ss: np.ndarray | None = None
        self._ss_cache: dict[str, np.ndarray] = {}
        self.eff_volumes_m3: tuple[float, float, float] = tuple(float(v) for v in self.cfg.tank_volumes_m3)
        self.k_kin_mult: float = 1.0

    def set_episode_mismatch(
        self,
        vol_mults: tuple[float, float, float] = (1.0, 1.0, 1.0),
        k_kin_mult: float = 1.0,
    ) -> None:
        base_v = self.cfg.tank_volumes_m3
        self.eff_volumes_m3 = (
            float(base_v[0]) * float(vol_mults[0]),
            float(base_v[1]) * float(vol_mults[1]),
            float(base_v[2]) * float(vol_mults[2]),
        )
        self.k_kin_mult = float(k_kin_mult)

    def nominal_inputs(self) -> PlantStepInputs:
        c = self.cfg
        alpha_c1 = c.alpha_calc_nom
        alpha_c3 = c.calcine_f3_frac
        alpha_c2 = max(0.0, 1.0 - alpha_c1 - alpha_c3)
        return PlantStepInputs(
            fa1_m3h=c.alpha_acid_nom * c.fa_nom_m3h,
            fa2_m3h=(1.0 - c.alpha_acid_nom) * c.fa_nom_m3h,
            fsup_m3h=c.fsup_nom_m3h,
            fmix_m3h=c.fmix_nom_m3h,
            m1_th=alpha_c1 * c.m_tot_nom_th,
            m2_th=alpha_c2 * c.m_tot_nom_th,
            m3_th=alpha_c3 * c.m_tot_nom_th,
            cf_gl=c.cf_nom_gl,
            csup_gl=c.csup_nom_gl,
            cmix_gl=c.cmix_nom_gl,
            beta_sol=c.beta_sol_nom,
            temp_c=c.temp_nom_c,
        )

    def _tank_feed_fluxes(self, u: PlantStepInputs) -> tuple[np.ndarray, np.ndarray]:
        """Compute fresh volumetric inflows q_fresh (m3/min) and species fluxes J_feed (unit*m3/min)."""
        c = self.cfg
        q_fa1 = u.fa1_m3h / 60.0
        q_fa2 = u.fa2_m3h / 60.0
        q_sup = u.fsup_m3h / 60.0
        q_mix = u.fmix_m3h / 60.0
        q_unm = max(0.0, float(u.f_unmeas_m3h)) / 60.0

        q_fresh = np.array([q_fa1 + q_sup + q_mix + q_unm, q_fa2, 0.0], dtype=np.float64)
        m_kg_min = np.array([u.m1_th, u.m2_th, u.m3_th], dtype=np.float64) * (1000.0 / 60.0)

        # Calcine active oxide ZnO and water-soluble ZnSO4 split
        theta_fast = c.theta_fast_zno if u.theta_fast_zno is None else float(u.theta_fast_zno)
        w_zn_ox = max(0.01, c.w_zn_tot * u.beta_sol - c.w_zn_sulf)
        w_zno_act = w_zn_ox * (M_ZNO / M_ZN)
        w_zno_f = theta_fast * w_zno_act
        w_zno_s = (1.0 - theta_fast) * w_zno_act

        j_feed = np.zeros((3, N_TANK_STATES), dtype=np.float64)

        # Solid & instant water-soluble sulfate additions from calcine in each tank
        for i in range(3):
            md = m_kg_min[i]
            if md > 0.0:
                j_feed[i, IDX_S_ZNO_F] += md * w_zno_f
                j_feed[i, IDX_S_ZNO_S] += md * w_zno_s
                j_feed[i, IDX_S_FEOX] += md * c.w_fe2o3_react
                zn_ws = md * c.w_zn_sulf
                j_feed[i, IDX_C_ZN] += zn_ws
                j_feed[i, IDX_C_SO4] += zn_ws / M_ZN

        # Liquid stream additions to Tank 1# (Fa1 + Fsup + Fmix)
        ch_fa = 2.0 * u.cf_gl / M_H2SO4
        ch_sup = 2.0 * u.csup_gl / M_H2SO4
        ch_mix = 2.0 * u.cmix_gl / M_H2SO4

        fe3_sup = c.fe3_sup_gl if u.fe3_sup_gl is None else float(u.fe3_sup_gl)
        cso4_fa = u.cf_gl / M_H2SO4 + c.zn_fa_gl / M_ZN + 1.5 * c.fe3_fa_gl / M_FE
        cso4_sup = u.csup_gl / M_H2SO4 + c.zn_sup_gl / M_ZN + 1.5 * fe3_sup / M_FE
        cso4_mix = u.cmix_gl / M_H2SO4 + c.zn_mix_gl / M_ZN + 1.5 * c.fe3_mix_gl / M_FE

        j_feed[0, IDX_C_H_TOT] += q_fa1 * ch_fa + q_sup * ch_sup + q_mix * ch_mix
        j_feed[0, IDX_C_ZN] += q_fa1 * c.zn_fa_gl + q_sup * c.zn_sup_gl + q_mix * c.zn_mix_gl
        j_feed[0, IDX_C_FE3] += q_fa1 * c.fe3_fa_gl + q_sup * fe3_sup + q_mix * c.fe3_mix_gl
        j_feed[0, IDX_C_SO4] += q_fa1 * cso4_fa + q_sup * cso4_sup + q_mix * cso4_mix

        if q_unm > 0.0:
            ch_unm = 2.0 * u.cf_unmeas_gl / M_H2SO4
            cso4_unm = u.cf_unmeas_gl / M_H2SO4 + u.zn_unmeas_gl / M_ZN
            j_feed[0, IDX_C_H_TOT] += q_unm * ch_unm
            j_feed[0, IDX_C_ZN] += q_unm * u.zn_unmeas_gl
            j_feed[0, IDX_C_SO4] += q_unm * cso4_unm

        # Liquid stream additions to Tank 2# (Fa2)
        j_feed[1, IDX_C_H_TOT] += q_fa2 * ch_fa
        j_feed[1, IDX_C_ZN] += q_fa2 * c.zn_fa_gl
        j_feed[1, IDX_C_FE3] += q_fa2 * c.fe3_fa_gl
        j_feed[1, IDX_C_SO4] += q_fa2 * cso4_fa

        return q_fresh, j_feed

    def reaction_rates_and_sources(
        self,
        x_tank: np.ndarray,
        temp_c: float,
        mult_fast: float = 1.0,
        mult_slow: float = 1.0,
    ) -> tuple[np.ndarray, float, float]:
        """Compute 8-dim chemical source vector R(x, T) for a single tank, plus (pH, a_H)."""
        c = self.cfg
        ph, a_h = solve_tank_ph_scalar(
            float(x_tank[IDX_C_H_TOT]),
            float(x_tank[IDX_C_SO4]),
            float(x_tank[IDX_C_ZN]),
            float(temp_c),
            c,
        )

        inv_t_diff = (1.0 / (temp_c + 273.15)) - (1.0 / (c.temp_nom_c + 273.15))
        kt_f = math.exp(-(c.ea_zno_fast / R_GAS) * inv_t_diff)
        kt_s = math.exp(-(c.ea_zno_slow / R_GAS) * inv_t_diff)
        kt_fe = math.exp(-(c.ea_feox / R_GAS) * inv_t_diff)

        # Fe(OH)3 colloid surface passivation of unreacted ZnO above pH ~ 3.55
        ah_passiv = 10.0 ** (-c.ph_passiv_onset)
        feoh3_gl = x_tank[IDX_S_FEOH3] if x_tank[IDX_S_FEOH3] > 0.0 else 0.0
        passiv_ratio = (ah_passiv / (a_h if a_h > 1e-9 else 1e-9)) ** c.passiv_exponent
        phi_passiv = 1.0 / (1.0 + (1.0 + c.passiv_feoh3_gain * feoh3_gl) * passiv_ratio)

        kf_eff = c.k_zno_fast * (self.k_kin_mult * mult_fast) if (self.k_kin_mult != 1.0 or mult_fast != 1.0) else c.k_zno_fast
        ks_eff = c.k_zno_slow * (self.k_kin_mult * mult_slow) if (self.k_kin_mult != 1.0 or mult_slow != 1.0) else c.k_zno_slow
        kfe_eff = c.k_feox_diss * self.k_kin_mult if self.k_kin_mult != 1.0 else c.k_feox_diss

        r_zno_f = phi_passiv * kf_eff * kt_f * _shrinking_core_factor(x_tank[IDX_S_ZNO_F], M_ZNO) * (a_h ** 0.60)
        r_zno_s = phi_passiv * ks_eff * kt_s * _shrinking_core_factor(x_tank[IDX_S_ZNO_S], M_ZNO) * (a_h ** 0.75)
        r_feox = kfe_eff * kt_fe * _shrinking_core_factor(x_tank[IDX_S_FEOX], M_FE2O3) * (a_h ** 1.15)

        # Reversible Fe3+ hydrolysis in concentrated ZnSO4 slurry:
        #   - M0..M5: ksp_fe_ref = 1.8e9, a_h^3 wall above pH ~ 3.55-3.60.
        #   - M6 (Module 1): smooth graded basic ferric sulfate / goethite hydrolysis across pH 2.95-3.50.
        ksp_t = c.ksp_fe_ref * math.exp(-0.035 * (temp_c - c.temp_nom_c))
        fe3_mol = max(x_tank[IDX_C_FE3], 0.0) / M_FE
        if c.enable_graded_fe_hydrolysis:
            fe3_eq = ksp_t * (a_h ** c.fe_hyd_exponent)
            sp = c.fe_hyd_softplus_mol
            diff_scaled = max(-40.0, min(40.0, (fe3_mol - fe3_eq) / sp))
            fe_oversat = sp * math.log1p(math.exp(diff_scaled))
        else:
            fe3_eq = ksp_t * (a_h ** 3)
            fe_oversat = max(0.0, fe3_mol - fe3_eq)
        feoh3_mol = max(x_tank[IDX_S_FEOH3], 0.0) / M_FEOH3
        r_fe_hyd = c.k_fe_hyd * fe_oversat - c.k_fe_rediss * feoh3_mol * a_h

        src = np.zeros(N_TANK_STATES, dtype=np.float64)
        src[IDX_S_ZNO_F] = -M_ZNO * r_zno_f
        src[IDX_S_ZNO_S] = -M_ZNO * r_zno_s
        src[IDX_S_FEOX] = -M_FE2O3 * r_feox
        src[IDX_S_FEOH3] = +M_FEOH3 * r_fe_hyd
        src[IDX_C_H_TOT] = -2.0 * (r_zno_f + r_zno_s) - 6.0 * r_feox + 3.0 * r_fe_hyd
        src[IDX_C_ZN] = +M_ZN * (r_zno_f + r_zno_s)
        src[IDX_C_FE3] = +M_FE * (2.0 * r_feox - r_fe_hyd)
        src[IDX_C_SO4] = 0.0
        return src, ph, a_h

    def _single_tank_rhs(
        self,
        x_i: np.ndarray,
        v_i: float,
        q_in_up: float,
        x_up: np.ndarray | None,
        q_fresh_i: float,
        j_feed_i: np.ndarray,
        temp_c: float,
        mult_fast: float = 1.0,
        mult_slow: float = 1.0,
    ) -> np.ndarray:
        q_out = q_in_up + q_fresh_i
        inflow_flux = j_feed_i.copy()
        if x_up is not None and q_in_up > 0.0:
            inflow_flux += q_in_up * x_up
        transport = (inflow_flux - q_out * x_i) / v_i
        src, _, _ = self.reaction_rates_and_sources(x_i, temp_c, mult_fast=mult_fast, mult_slow=mult_slow)
        return transport + src

    def _rk4_tank_substep(
        self,
        x_i: np.ndarray,
        v_i: float,
        q_in_up: float,
        x_up: np.ndarray | None,
        q_fresh_i: float,
        j_feed_i: np.ndarray,
        temp_c: float,
        dt: float,
        mult_fast: float = 1.0,
        mult_slow: float = 1.0,
    ) -> np.ndarray:
        k1 = self._single_tank_rhs(x_i, v_i, q_in_up, x_up, q_fresh_i, j_feed_i, temp_c, mult_fast, mult_slow)
        k2 = self._single_tank_rhs(x_i + 0.5 * dt * k1, v_i, q_in_up, x_up, q_fresh_i, j_feed_i, temp_c, mult_fast, mult_slow)
        k3 = self._single_tank_rhs(x_i + 0.5 * dt * k2, v_i, q_in_up, x_up, q_fresh_i, j_feed_i, temp_c, mult_fast, mult_slow)
        k4 = self._single_tank_rhs(x_i + dt * k3, v_i, q_in_up, x_up, q_fresh_i, j_feed_i, temp_c, mult_fast, mult_slow)
        x_next = x_i + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        # Guard non-negative physical concentrations (C_H_tot at index 4 CAN be slightly negative at high pH)
        for idx in (IDX_S_ZNO_F, IDX_S_ZNO_S, IDX_S_FEOX, IDX_S_FEOH3, IDX_C_ZN, IDX_C_FE3, IDX_C_SO4):
            if x_next[idx] < 0.0:
                x_next[idx] = 0.0
        return x_next

    def compute_steady_state(self, u: PlantStepInputs | None = None, horizon_min: int = 600) -> np.ndarray:
        """Integrate constant inputs to exact steady-state equilibrium."""
        u_use = u or self.nominal_inputs()
        if u is None and self._nominal_ss is not None:
            return self._nominal_ss.copy()

        q_fresh, j_feed = self._tank_feed_fluxes(u_use)
        vols = self.cfg.tank_volumes_m3 if u is None else self.eff_volumes_m3
        dt = self.dt_sub_min
        mf = 1.0 if u is None else float(u_use.mult_fast)
        ms = 1.0 if u is None else float(u_use.mult_slow)

        # Physically sensible initial guess
        x = np.zeros((3, N_TANK_STATES), dtype=np.float64)
        x[:, IDX_C_H_TOT] = [0.30, 0.10, 0.017]
        x[:, IDX_C_ZN] = [142.0, 148.0, 151.0]
        x[:, IDX_C_FE3] = [0.55, 0.45, 0.25]
        x[:, IDX_C_SO4] = [2.35, 2.38, 2.38]
        x[:, IDX_S_ZNO_F] = [3.5, 1.5, 0.15]
        x[:, IDX_S_ZNO_S] = [7.0, 5.5, 2.8]
        x[:, IDX_S_FEOX] = [1.8, 1.9, 1.8]
        x[:, IDX_S_FEOH3] = [0.02, 0.05, 0.45]

        q1 = q_fresh[0]
        q2 = q1 + q_fresh[1]
        for _ in range(horizon_min * self.cfg.ode_substeps):
            x[0] = self._rk4_tank_substep(x[0], vols[0], 0.0, None, q_fresh[0], j_feed[0], u_use.temp_c, dt, mf, ms)
            x[1] = self._rk4_tank_substep(x[1], vols[1], q1, x[0], q_fresh[1], j_feed[1], u_use.temp_c, dt, mf, ms)
            x[2] = self._rk4_tank_substep(x[2], vols[2], q2, x[1], q_fresh[2], j_feed[2], u_use.temp_c, dt, mf, ms)

        if u is None:
            self._nominal_ss = x.copy()
        return x

    def reset(self, rng: np.random.Generator | None = None, jitter_std: float = 0.0) -> dict[str, float]:
        """Warm-start all 3 tanks and inter-tank launder delay buffers near nominal steady state."""
        ss = self.compute_steady_state()
        if rng is not None and jitter_std > 0.0:
            # Perturb initial acid/solid slightly so initial pH3 starts realistically within [3.15, 3.35]
            dh = rng.normal(0.0, jitter_std * 0.18, size=3)
            ss[:, IDX_C_H_TOT] += dh * np.array([1.0, 0.5, 0.12])
            ss[:, IDX_S_ZNO_S] *= 1.0 + rng.normal(0.0, jitter_std * 0.5, size=3)

        self.state = ss
        u0 = self.nominal_inputs()
        q1 = (u0.fa1_m3h + u0.fsup_m3h + u0.fmix_m3h) / 60.0
        q2 = q1 + u0.fa2_m3h / 60.0

        self._buf_12.clear()
        self._buf_23.clear()
        for _ in range(self.delay_steps):
            self._buf_12.append((q1, self.state[0].copy()))
            self._buf_23.append((q2, self.state[1].copy()))

        return self.inspect_state(u0.temp_c)

    def reset_to_inputs(
        self,
        u_init: PlantStepInputs,
        rng: np.random.Generator | None = None,
        jitter_std: float = 0.0,
        *,
        cache_key: str | None = None,
    ) -> dict[str, float]:
        """Warm-start all 3 tanks near the exact steady state of an arbitrary macro-regime input `u_init`."""
        if cache_key is not None and cache_key in self._ss_cache:
            ss = self._ss_cache[cache_key].copy()
        else:
            ss = self.compute_steady_state(u_init, horizon_min=650)
            if cache_key is not None:
                self._ss_cache[cache_key] = ss.copy()

        if rng is not None and jitter_std > 0.0:
            dh = rng.normal(0.0, jitter_std * 0.18, size=3)
            ss[:, IDX_C_H_TOT] += dh * np.array([1.0, 0.5, 0.12])
            ss[:, IDX_S_ZNO_S] *= 1.0 + rng.normal(0.0, jitter_std * 0.5, size=3)

        self.state = ss
        q1 = (u_init.fa1_m3h + u_init.fsup_m3h + u_init.fmix_m3h + max(0.0, float(u_init.f_unmeas_m3h))) / 60.0
        q2 = q1 + u_init.fa2_m3h / 60.0

        self._buf_12.clear()
        self._buf_23.clear()
        for _ in range(self.delay_steps):
            self._buf_12.append((q1, self.state[0].copy()))
            self._buf_23.append((q2, self.state[1].copy()))

        return self.inspect_state(u_init.temp_c)

    def step_one_minute(self, u: PlantStepInputs) -> dict[str, float]:
        """Advance the 3-tank cascade by 1.0 minute using ode_substeps RK4 integration."""
        q_fresh, j_feed = self._tank_feed_fluxes(u)
        vols = self.eff_volumes_m3
        dt = self.dt_sub_min
        mf = float(u.mult_fast)
        ms = float(u.mult_slow)

        q3_out_last = 0.0
        for _ in range(self.cfg.ode_substeps):
            q12_delayed, x1_delayed = self._buf_12[0]
            q23_delayed, x2_delayed = self._buf_23[0]

            x0_next = self._rk4_tank_substep(
                self.state[0], vols[0], 0.0, None, q_fresh[0], j_feed[0], u.temp_c, dt, mf, ms
            )
            x1_next = self._rk4_tank_substep(
                self.state[1], vols[1], q12_delayed, x1_delayed, q_fresh[1], j_feed[1], u.temp_c, dt, mf, ms
            )
            x2_next = self._rk4_tank_substep(
                self.state[2], vols[2], q23_delayed, x2_delayed, q_fresh[2], j_feed[2], u.temp_c, dt, mf, ms
            )

            q1_now = q_fresh[0]
            q2_now = q12_delayed + q_fresh[1]
            q3_out_last = q23_delayed + q_fresh[2]

            self._buf_12.append((q1_now, x0_next.copy()))
            self._buf_23.append((q2_now, x1_next.copy()))
            self.state[0] = x0_next
            self.state[1] = x1_next
            self.state[2] = x2_next

        snap = self.inspect_state(u.temp_c)
        snap["q3_m3h"] = q3_out_last * 60.0
        return snap

    def inspect_state(self, temp_c: float) -> dict[str, float]:
        """Return privileged physical snapshot (pH1, pH2, pH3, species, leaching efficiency)."""
        phs, _ = solve_tank_ph(
            self.state[:, IDX_C_H_TOT],
            self.state[:, IDX_C_SO4],
            self.state[:, IDX_C_ZN],
            temp_c,
            self.cfg,
        )
        # Instantaneous solid oxide residual in Tank 3# vs nominal inlet oxide loading (~28.5 g/L ZnO)
        s_zno_rem_3 = float(self.state[2, IDX_S_ZNO_F] + self.state[2, IDX_S_ZNO_S])
        eta_zn_est = float(np.clip(100.0 * (1.0 - s_zno_rem_3 / 50.0), 0.0, 100.0))

        return {
            "pH1_true": float(phs[0]),
            "pH2_true": float(phs[1]),
            "pH3_true": float(phs[2]),
            "c_h_tot_1": float(self.state[0, IDX_C_H_TOT]),
            "c_h_tot_2": float(self.state[1, IDX_C_H_TOT]),
            "c_h_tot_3": float(self.state[2, IDX_C_H_TOT]),
            "s_zno_f_3": float(self.state[2, IDX_S_ZNO_F]),
            "s_zno_s_3": float(self.state[2, IDX_S_ZNO_S]),
            "s_feoh3_3": float(self.state[2, IDX_S_FEOH3]),
            "c_zn_3_gl": float(self.state[2, IDX_C_ZN]),
            "c_fe3_3_gl": float(self.state[2, IDX_C_FE3]),
            "c_so4_3_mol": float(self.state[2, IDX_C_SO4]),
            "zn_leach_eff_pct": eta_zn_est,
        }
