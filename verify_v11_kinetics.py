"""Stage 1 empirical white-box verification for M1 (V1.1) ZnO fast/slow kinetics fix.

Computes exact root Fa*(pH3 = 3.25), per-tank effective shrinking-core dissolution rates,
3# outlet unreacted fast/slow solid fractions, total soluble-Zn leach efficiency, residual
free-acid equivalent c_res_gl, and nominal vs white-box feedforward Jacobian gamma_m.
"""
from __future__ import annotations

import copy
from pathlib import Path
import time
import numpy as np
import pandas as pd

from baseline_controllers import _nominal_ff_coefficients
from config import LeachBenchmarkConfig, PlantConfig
from leach_plant import (
    IDX_C_H_TOT,
    IDX_C_SO4,
    IDX_C_ZN,
    IDX_S_FEOH3,
    IDX_S_ZNO_F,
    IDX_S_ZNO_S,
    M_H2SO4,
    M_ZN,
    M_ZNO,
    ZhuyeThreeTankPlant,
    _shrinking_core_factor,
    solve_tank_ph_scalar,
)


def _integrate_from(plant: ZhuyeThreeTankPlant, u, x_init: np.ndarray, horizon_min: int) -> np.ndarray:
    q_fresh, j_feed = plant._tank_feed_fluxes(u)
    vols = plant.cfg.tank_volumes_m3
    dt = plant.dt_sub_min
    x = x_init.copy()
    q1 = q_fresh[0]
    q2 = q1 + q_fresh[1]
    for _ in range(int(horizon_min * plant.cfg.ode_substeps)):
        x[0] = plant._rk4_tank_substep(x[0], vols[0], 0.0, None, q_fresh[0], j_feed[0], u.temp_c, dt)
        x[1] = plant._rk4_tank_substep(x[1], vols[1], q1, x[0], q_fresh[1], j_feed[1], u.temp_c, dt)
        x[2] = plant._rk4_tank_substep(x[2], vols[2], q2, x[1], q_fresh[2], j_feed[2], u.temp_c, dt)
    return x


def solve_steady_fa_for_target_ph(
    pcfg: PlantConfig,
    target_ph: float = 3.25,
    m_tot_override: float | None = None,
) -> tuple[float, np.ndarray, dict]:
    """Warm-started bisection root-finder for exact steady-state Fa* giving pH3_true == target_ph."""
    plant = ZhuyeThreeTankPlant(pcfg)
    x_warm = plant.compute_steady_state(horizon_min=550)

    def eval_fa(fa_tot: float, x0: np.ndarray, h_min: int) -> tuple[float, np.ndarray, object]:
        u = plant.nominal_inputs()
        u.fa1_m3h = pcfg.alpha_acid_nom * fa_tot
        u.fa2_m3h = (1.0 - pcfg.alpha_acid_nom) * fa_tot
        if m_tot_override is not None:
            alpha_c1 = pcfg.alpha_calc_nom
            alpha_c3 = pcfg.calcine_f3_frac
            alpha_c2 = max(0.0, 1.0 - alpha_c1 - alpha_c3)
            u.m1_th = alpha_c1 * m_tot_override
            u.m2_th = alpha_c2 * m_tot_override
            u.m3_th = alpha_c3 * m_tot_override
        ss = _integrate_from(plant, u, x0, h_min)
        ph3, _ = solve_tank_ph_scalar(
            float(ss[2, IDX_C_H_TOT]),
            float(ss[2, IDX_C_SO4]),
            float(ss[2, IDX_C_ZN]),
            float(u.temp_c),
            pcfg,
        )
        return ph3, ss, u

    lo, hi = 110.0, 190.0
    x_cur = x_warm
    for it in range(20):
        mid = 0.5 * (lo + hi)
        h_use = 360 if it < 4 else 220
        ph_m, x_cur, _ = eval_fa(mid, x_cur, h_use)
        if ph_m > target_ph:
            lo = mid
        else:
            hi = mid
    fa_star = 0.5 * (lo + hi)
    ph3, ss, u_star = eval_fa(fa_star, x_cur, 500)

    q_fresh, j_feed = plant._tank_feed_fluxes(u_star)
    q_out_3_m3_min = float(np.sum(q_fresh))
    in_zno_f_kg_min = float(np.sum(j_feed[:, IDX_S_ZNO_F]))
    in_zno_s_kg_min = float(np.sum(j_feed[:, IDX_S_ZNO_S]))
    out_zno_f_kg_min = q_out_3_m3_min * float(ss[2, IDX_S_ZNO_F])
    out_zno_s_kg_min = q_out_3_m3_min * float(ss[2, IDX_S_ZNO_S])

    rem_fast_pct = 100.0 * out_zno_f_kg_min / max(1e-12, in_zno_f_kg_min)
    rem_slow_pct = 100.0 * out_zno_s_kg_min / max(1e-12, in_zno_s_kg_min)

    m_tot_kg_min = (u_star.m1_th + u_star.m2_th + u_star.m3_th) * (1000.0 / 60.0)
    in_sol_zn_kg_min = m_tot_kg_min * pcfg.w_zn_tot * u_star.beta_sol
    out_unreact_zn_kg_min = (out_zno_f_kg_min + out_zno_s_kg_min) * (M_ZN / M_ZNO)
    true_sol_zn_eff_pct = 100.0 * (1.0 - out_unreact_zn_kg_min / max(1e-12, in_sol_zn_kg_min))

    phs, keff_f, keff_s = [], [], []
    for ti in range(3):
        ph_i, ah_i = solve_tank_ph_scalar(
            float(ss[ti, IDX_C_H_TOT]),
            float(ss[ti, IDX_C_SO4]),
            float(ss[ti, IDX_C_ZN]),
            float(u_star.temp_c),
            pcfg,
        )
        phs.append(ph_i)
        mf = max(float(ss[ti, IDX_S_ZNO_F]) / M_ZNO, 1e-12)
        ms = max(float(ss[ti, IDX_S_ZNO_S]) / M_ZNO, 1e-12)
        rf = pcfg.k_zno_fast * _shrinking_core_factor(float(ss[ti, IDX_S_ZNO_F]), M_ZNO) * (ah_i ** 0.60)
        rs = pcfg.k_zno_slow * _shrinking_core_factor(float(ss[ti, IDX_S_ZNO_S]), M_ZNO) * (ah_i ** 0.75)
        keff_f.append(rf / mf)
        keff_s.append(rs / ms)

    c_res_gl = 0.5 * float(ss[2, IDX_C_H_TOT]) * M_H2SO4
    info = {
        "fa_star_m3h": fa_star,
        "pH1": phs[0],
        "pH2": phs[1],
        "pH3": phs[2],
        "s_zno_f_3_gl": float(ss[2, IDX_S_ZNO_F]),
        "s_zno_s_3_gl": float(ss[2, IDX_S_ZNO_S]),
        "s_feoh3_3_gl": float(ss[2, IDX_S_FEOH3]),
        "rem_fast_pct": rem_fast_pct,
        "rem_slow_pct": rem_slow_pct,
        "true_sol_zn_eff_pct": true_sol_zn_eff_pct,
        "keff_fast_1": keff_f[0],
        "keff_slow_1": keff_s[0],
        "keff_fast_2": keff_f[1],
        "keff_slow_2": keff_s[1],
        "keff_fast_3": keff_f[2],
        "keff_slow_3": keff_s[2],
        "c_res_gl": c_res_gl,
    }
    return fa_star, ss, info


def main() -> None:
    t0 = time.perf_counter()
    rows = []
    p_v1 = PlantConfig()
    fa_v1, _, inf_v1 = solve_steady_fa_for_target_ph(p_v1, 3.25)
    fa_v1_hi, _, _ = solve_steady_fa_for_target_ph(p_v1, 3.25, m_tot_override=p_v1.m_tot_nom_th + 0.5)
    fa_v1_lo, _, _ = solve_steady_fa_for_target_ph(p_v1, 3.25, m_tot_override=p_v1.m_tot_nom_th - 0.5)
    jac_v1 = (fa_v1_hi - fa_v1_lo) / 1.0
    gm_v1, _, _ = _nominal_ff_coefficients(LeachBenchmarkConfig(plant=copy.deepcopy(p_v1)))
    rows.append(
        {
            "label": "V1_orig (theta=0.78, kf=1.35, ks=2.80)",
            "theta_fast": p_v1.theta_fast_zno,
            "k_fast": p_v1.k_zno_fast,
            "k_slow": p_v1.k_zno_slow,
            **inf_v1,
            "gamma_m_nom": gm_v1,
            "gamma_m_true": jac_v1,
            "gamma_m_err_pct": 100.0 * (gm_v1 - jac_v1) / jac_v1,
        }
    )

    for ks in (0.80, 1.00, 1.20, 1.40):
        pc = PlantConfig(theta_fast_zno=0.72, k_zno_fast=2.80, k_zno_slow=ks)
        fa_s, _, inf_s = solve_steady_fa_for_target_ph(pc, 3.25)
        pc.fa_nom_m3h = round(fa_s, 2)
        fa_hi, _, _ = solve_steady_fa_for_target_ph(pc, 3.25, m_tot_override=pc.m_tot_nom_th + 0.5)
        fa_lo, _, _ = solve_steady_fa_for_target_ph(pc, 3.25, m_tot_override=pc.m_tot_nom_th - 0.5)
        jac_s = (fa_hi - fa_lo) / 1.0
        gm_s, _, _ = _nominal_ff_coefficients(LeachBenchmarkConfig(plant=copy.deepcopy(pc)))
        rows.append(
            {
                "label": f"Scan_ks={ks:.2f}" + (" [SELECTED M1]" if abs(ks - 1.20) < 1e-6 else ""),
                "theta_fast": pc.theta_fast_zno,
                "k_fast": pc.k_zno_fast,
                "k_slow": ks,
                **inf_s,
                "gamma_m_nom": gm_s,
                "gamma_m_true": jac_s,
                "gamma_m_err_pct": 100.0 * (gm_s - jac_s) / jac_s,
            }
        )

    df = pd.DataFrame(rows)
    res_dir = Path(__file__).resolve().parent / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(res_dir / "stage1_v11_kinetics_scan.csv", index=False)

    txt = [
        "=========================================================================================================",
        f"  节点 1 白盒实测复核报告：V1 倒挂诊断 vs M1 (V1.1) 快/慢溶 ZnO 动力学扫描表 (elapsed={time.perf_counter()-t0:.2f}s)",
        "=========================================================================================================",
        df[
            [
                "label",
                "fa_star_m3h",
                "rem_fast_pct",
                "rem_slow_pct",
                "true_sol_zn_eff_pct",
                "pH1",
                "pH2",
                "keff_fast_1",
                "keff_slow_1",
                "c_res_gl",
                "gamma_m_nom",
                "gamma_m_true",
                "gamma_m_err_pct",
            ]
        ]
        .round(4)
        .to_string(index=False),
        "",
    ]
    report = "\n".join(txt)
    (res_dir / "stage1_v11_kinetics_report.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
