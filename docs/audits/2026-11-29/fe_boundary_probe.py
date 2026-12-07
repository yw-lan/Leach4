"""Audit the Fe3 nonnegative boundary and archived samples, without changing the plant.

Boundary rates set dissolved Fe3 and Fe(OH)3 to zero at a specified pH and 70 C.
These are reaction-only rates, not net whole-tank rates including incoming iron.
Archives store only the last minute of each five-minute block in tank 3; absence
of a zero there cannot exclude intermediate-minute or upstream-tank clipping.
"""
from pathlib import Path
import sys
import math
import json
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from config import make_v2_config
from leach_plant import M_FE, M_FEOH3, M_ZN, ZhuyeThreeTankPlant


def main():
    result = {}
    for stage, name in (("M5", "zhuye_v2_mixed"), ("M6", "zhuye_m6_mixed")):
        c = make_v2_config(stage).plant
        plant = ZhuyeThreeTankPlant(c)
        boundary = []
        for ph in (3., 3.25, 3.5, 3.75, 4.):
            exponent = c.fe_hyd_exponent if c.enable_graded_fe_hydrolysis else 3.
            eq = c.ksp_fe_ref * 10 ** (-ph * exponent)
            sp = c.fe_hyd_softplus_mol
            oversaturation = (
                sp * math.log1p(math.exp(max(-40., min(40., -eq / sp))))
                if c.enable_graded_fe_hydrolysis else 0.
            )
            rate = c.k_fe_hyd * oversaturation
            # Independent call through the actual reaction implementation.
            # Invert its acid-equilibrium equation at fixed Zn/SO4, with zero
            # iron in every solid/aqueous form and no unreacted ZnO.
            x = np.zeros(8)
            x[5], x[7] = 150., 2.35
            h = 10. ** (-ph) / c.gamma_h
            x[4] = h + c.f_free_so4*x[7]*h/(c.ka2_ref+h) - (c.kw_ref+c.kh_zn_ref*x[5]/M_ZN)/h
            src, actual_ph, _ = plant.reaction_rates_and_sources(x, c.temp_nom_c)
            assert abs(actual_ph-ph)<1e-10
            assert np.isclose(-src[6], M_FE*rate, rtol=1e-10, atol=1e-30)
            assert np.isclose(src[4], 3.*rate, rtol=1e-10, atol=1e-30)
            # Closed, iron-free tank: the chemical source vector balances iron,
            # but clipping only the negative aqueous term can create inventory.
            nxt = plant._rk4_tank_substep(x, 300., 0., None, 0., np.zeros(8), c.temp_nom_c, .1)
            created_fe = nxt[6] + nxt[3] * M_FE / M_FEOH3
            boundary.append({
                "pH": ph, "equilibrium_Fe3_gl": eq * M_FE,
                "hydrolysis_mol_L_min": rate,
                "Fe3_consumption_gl_min": M_FE * rate,
                "H_production_mol_L_min": 3. * rate,
                "FeOH3_production_gl_min": M_FEOH3 * rate,
                "actual_source_Fe3_gl_min": float(src[6]),
                "closed_iron_free_tank_dt_min": .1,
                "created_total_Fe_gl_after_clipped_RK4": float(created_fe),
                "acid_increment_mol_L_after_clipped_RK4": float(nxt[4]-x[4]),
            })
        diag_path = ROOT / "datasets" / (name + "_diagnostics.npz")
        with np.load(diag_path, allow_pickle=False) as packed:
            d = dict(packed)
        fe, ph = d["c_fe3_true_5m"], d["pH3_true_5m"]
        zero = fe == 0.
        zero_indices = np.flatnonzero(zero)
        episodes = []
        for episode in np.unique(d["episode_id"][zero]):
            mask = zero & (d["episode_id"] == episode)
            episodes.append({
                "episode_id": int(episode), "count": int(mask.sum()),
                "scenario_ids": np.unique(d["scenario_id"][mask]).tolist(),
                "policy_ids": np.unique(d["policy_id"][mask]).tolist(),
                "pH_range": [float(ph[mask].min()), float(ph[mask].max())],
            })
        result[stage] = {
            "boundary_conditions": "Fe3=0, FeOH3=0, T=70 C; reaction-only rates",
            "boundary_rates": boundary,
            "archive_sha256": hashlib.sha256(diag_path.read_bytes()).hexdigest(),
            "archive_count": int(fe.size),
            "Fe3_zero_count": int(zero.sum()),
            "Fe3_zero_percent": float(100. * zero.mean()),
            "Fe3_negative_count": int((fe < 0).sum()),
            "Fe3_percentiles_0_1_5_50_95_99_100": np.percentile(fe, [0, 1, 5, 50, 95, 99, 100]).tolist(),
            "zero_pH_percentiles_0_25_50_75_100": np.percentile(ph[zero], [0, 25, 50, 75, 100]).tolist() if zero.any() else [],
            "zero_in_target_band_count": int((zero & (ph >= 3.) & (ph <= 3.5)).sum()),
            "zero_archive_indices": zero_indices.tolist(),
            "zero_episode_groups": episodes,
        }
    result["limitations"] = [
        "Boundary rates demonstrate nonnegative invariance of the unprojected reaction model can fail; whole-tank iron inflow is omitted.",
        "Closed iron-free tank is a controlled boundary counterexample through the actual reaction/RK4 methods, not a replay of a production trajectory.",
        "Archived exact-zero Fe3 establishes that actual M6 trajectories reach the projected boundary, not their cumulative iron or proton balance error.",
        "No claim that this rare stored boundary event explains the average improvement or fast learning; requires instrumented conservation and performance ablations.",
        "Only tank 3 block-end snapshots are available; cannot exclude unrecorded clipping in other tanks or minutes.",
    ]
    result["plant_sha256"] = hashlib.sha256((ROOT / "leach_plant.py").read_bytes()).hexdigest()
    (HERE / "fe_boundary_probe.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
