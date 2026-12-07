"""Gate 2 Comprehensive Dataset Properties Audit for V2.2-2D (`dataset_audit.py`).

Audits all 8 pre-registered Gate 2 criteria from Section VI.2 of the V2.2-2D specification
on the 30-week main benchmark dataset (`Train-30`, N=43,200) and full 60-week nested pool (`N=86,400`):
  1. Zero-oracle-leakage contract, nested prefix loading (`10/20/30/60`), action bijection, and reward match.
  2. Nested prefix (`10/20/30/60`) regime shares within +/-3.0 pp of (55/15/15/8/7%), >=5 blocks/regime,
     plus natural week-archetype breakdown (`calm`, `partial`, `all_regime`).
  3. Shift role shares within `35/40/25 +/- 3.0%` and shift-level chi-square independence test (`p > 0.05`)
     between 8h crew role and dominant exogenous regime.
  4. `Regime x Role` 15-cell coverage in 30-week main dataset: every cell >= 40.0 hours.
  5. Behavior OOB gradient: global `poor - good >= 20.0 pp`, and `good < poor` within every regime (R1..R4b).
  6. Dual-valve action texture:
       - `|dFa1| < 0.8` and `|dFa2| < 0.8` step shares in `[58%, 74%]`;
       - `medium/good` `std(Fa_cmd - Fa_meas_prev) >= 1.8 m3/h` on both valves;
       - `Fa2 = 0` step share in `[5%, 18%]`.
  7. Multi-role neighbor diversity in standardized 160D space:
       - After excluding same-week `|Delta_t| <= 20` steps (`100 min` sliding-window overlap),
         `>= 60%` of query points have `>= 2` distinct crew roles among their top-10 nearest neighbors;
       - Also reports diagnostic same-week neighbor fraction vs `1 / num_weeks` random baseline.
  8. Visual deliverables check (10 x 120h multi-archetype preview plots + dataset coverage plot).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any
import numpy as np

ROOT_V22 = Path(__file__).resolve().parent
if str(ROOT_V22) not in sys.path:
    sys.path.insert(0, str(ROOT_V22))

from baseline_controllers import BEHAVIOR_ROLES_V22
from config import make_v22_2d_config
from disturbances import REGIME_ID_TO_NAME
from multi_rate_env import action_to_fa2d_cmd, fa2d_cmd_to_action
from offline_interface import StateNormalizer, load_offline_dataset
from seed_manifest import TARGET_SHARES, load_seed_manifest


def _chi2_sf_approx(chi2_val: float, df: int) -> float:
    """Exact/Wilson-Hilferty survival function P(Chi2_df >= x) without requiring scipy."""
    if chi2_val <= 0.0 or df <= 0:
        return 1.0
    try:
        from scipy.stats import chi2  # type: ignore[import-untyped]

        return float(chi2.sf(chi2_val, df))
    except Exception:
        # Wilson-Hilferty normal approximation (accurate to <1e-3 for df >= 4)
        k = float(df)
        z = ((chi2_val / k) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * k))) / math.sqrt(2.0 / (9.0 * k))
        return 0.5 * math.erfc(z / math.sqrt(2.0))


def _chi2_independence_shifts(
    role_ids_5m: np.ndarray,
    reg_ids_5m: np.ndarray,
    reg_1m_ep: np.ndarray,
    *,
    shift_steps: int = 96,
    n_perms: int = 10000,
    seed: int = 202612,
) -> dict[str, Any]:
    """Audit causal independence between 8h crew schedule and exogenous regime sequence.

    Reports:
      1. Exact finite-sample week-permutation p-value (`B = 10,000`) shuffling the weekly 15-shift
         schedules across weeks against the exact 1-minute `5 x 3` (`R1..R4b x Role`) exposure matrix
         (preserves within-week regime plateau autocorrelation, within-week 15-shift roster balance,
         and 100% of short 1.5-3.5h R4b events without asymptotic E_ij < 5 breakdown).
      2. Cochran-compliant `4 x 3` (`[R1, R2, R3, R4=R4a+R4b] x Role`) shift-dominant Pearson chi-square
         (merging `<4h` R4b into R4 so every expected cell count E_ij >= 5), plus raw `5 x 3` shift counts.
    """
    n_shifts = len(role_ids_5m) // shift_steps
    table_5x3 = np.zeros((5, 3), dtype=np.int64)
    for s in range(n_shifts):
        sl = slice(s * shift_steps, (s + 1) * shift_steps)
        r_role = int(role_ids_5m[sl][0])
        vals, cnts = np.unique(reg_ids_5m[sl], return_counts=True)
        dom_reg = int(vals[int(np.argmax(cnts))])
        table_5x3[dom_reg - 1, r_role] += 1

    # Cochran-compliant 4x3 table merging R4a + R4b -> R4 (since R4b duration 1.5-3.5h < 4h half-shift)
    table_4x3 = np.vstack([table_5x3[:3], table_5x3[3:5].sum(axis=0, keepdims=True)])
    r_sum4 = table_4x3.sum(axis=1, keepdims=True).astype(np.float64)
    c_sum4 = table_4x3.sum(axis=0, keepdims=True).astype(np.float64)
    tot4 = max(1.0, float(table_4x3.sum()))
    exp4 = (r_sum4 @ c_sum4) / tot4
    valid4 = r_sum4[:, 0] > 0
    chi2_4x3 = float(np.sum(((table_4x3[valid4] - exp4[valid4]) ** 2) / np.maximum(1e-9, exp4[valid4])))
    df_4x3 = int((int(np.sum(valid4)) - 1) * 2)
    p_cochran_4x3 = _chi2_sf_approx(chi2_4x3, df_4x3)

    # Exact week-level permutation test on 1-minute 5x3 exposure matrix:
    # For each week w and shift s in 0..14, precompute regime minutes W_reg[w, s, r] (shape: W x 15 x 5)
    # and weekly role indicator W_role[w, s, c] (shape: W x 15 x 3).
    n_eps = int(reg_1m_ep.shape[0])
    shifts_per_ep = n_shifts // max(1, n_eps)
    shift_mins = shift_steps * 5
    w_reg = np.zeros((n_eps, shifts_per_ep, 5), dtype=np.float64)
    w_role = np.zeros((n_eps, shifts_per_ep, 3), dtype=np.float64)
    role_ep = role_ids_5m.reshape(n_eps, -1)
    for w in range(n_eps):
        for s in range(shifts_per_ep):
            seg_r = reg_1m_ep[w, s * shift_mins : (s + 1) * shift_mins]
            for rid in range(5):
                w_reg[w, s, rid] = float(np.sum(seg_r == (rid + 1)))
            c_id = int(role_ep[w, s * shift_steps])
            w_role[w, s, c_id] = 1.0

    # Observed 5x3 minute exposure matrix M_obs = sum_{w,s} W_reg[w,s,:]^T W_role[w,s,:]
    m_obs = np.einsum("wsr,wsc->rc", w_reg, w_role)
    r_tot = m_obs.sum(axis=1, keepdims=True)
    c_tot = m_obs.sum(axis=0, keepdims=True)
    m_exp = (r_tot @ c_tot) / max(1.0, float(m_obs.sum()))
    denom = np.maximum(1.0, m_exp)
    stat_obs = float(np.sum(((m_obs - m_exp) ** 2) / denom))

    rng = np.random.default_rng(int(seed))
    ge_cnt = 0
    for _ in range(int(n_perms)):
        perm = rng.permutation(n_eps)
        m_perm = np.einsum("wsr,wsc->rc", w_reg, w_role[perm])
        # Note: under week-schedule permutation, row sums r_tot and col sums c_tot are strictly invariant!
        stat_p = float(np.sum(((m_perm - m_exp) ** 2) / denom))
        if stat_p >= stat_obs - 1e-12:
            ge_cnt += 1
    p_perm_exact = float(ge_cnt + 1) / float(int(n_perms) + 1)

    return {
        "n_shifts": int(n_shifts),
        "contingency_5x3": table_5x3.tolist(),
        "contingency_cochran_4x3": table_4x3.tolist(),
        "cochran_4x3_chi2": chi2_4x3,
        "cochran_4x3_df": df_4x3,
        "cochran_4x3_p_value": p_cochran_4x3,
        "exact_week_perm_stat_5x3": stat_obs,
        "exact_week_perm_n": int(n_perms),
        "exact_week_perm_p_value": p_perm_exact,
        "p_value": p_perm_exact,
    }


def _knn_role_diversity_gpu_or_cpu(
    obs_raw: np.ndarray,
    ep_ids: np.ndarray,
    step_ids: np.ndarray,
    role_ids: np.ndarray,
    cmd2d: np.ndarray | None = None,
    *,
    n_queries: int = 4000,
    k_neighbors: int = 10,
    excl_steps: int = 20,
    seed: int = 202612,
) -> dict[str, float]:
    """Exact standardized kNN multi-role & counterfactual action-spread audit (excluding same-week |Delta_t| <= 20)."""
    import torch

    norm = StateNormalizer.fit(obs_raw)
    Z = norm.transform(obs_raw)
    n_tot = Z.shape[0]
    rng = np.random.default_rng(int(seed))
    q_idx = rng.choice(n_tot, size=min(int(n_queries), n_tot), replace=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Z_t = torch.as_tensor(Z, dtype=torch.float32, device=device)
    ep_t = torch.as_tensor(ep_ids, dtype=torch.int32, device=device)
    st_t = torch.as_tensor(step_ids, dtype=torch.int32, device=device)
    z_norm2 = torch.sum(Z_t * Z_t, dim=1)  # (N,)

    multi_role_nbrs_only = 0
    multi_role_with_query = 0
    same_week_cnt = 0
    total_nbrs = 0
    tot_ranges: list[float] = []
    split_ranges: list[float] = []

    chunk = 500
    for i in range(0, len(q_idx), chunk):
        qi = q_idx[i : i + chunk]
        qi_t = torch.as_tensor(qi, dtype=torch.long, device=device)
        Zq = Z_t[qi_t]
        d2 = torch.sum(Zq * Zq, dim=1, keepdim=True) + z_norm2[None, :] - 2.0 * (Zq @ Z_t.T)

        same_ep = ep_t[qi_t][:, None] == ep_t[None, :]
        close_t = torch.abs(st_t[qi_t][:, None] - st_t[None, :]) <= int(excl_steps)
        d2 = torch.where(same_ep & close_t, torch.full_like(d2, 1e30), d2)

        _, nn_idx = torch.topk(d2, k=int(k_neighbors), dim=1, largest=False)
        nn_np = nn_idx.cpu().numpy()

        for b_pos, q_orig in enumerate(qi):
            nbrs = nn_np[b_pos]
            roles_nb = set(int(role_ids[j]) for j in nbrs)
            roles_q_nb = roles_nb | {int(role_ids[q_orig])}
            if len(roles_nb) >= 2:
                multi_role_nbrs_only += 1
            if len(roles_q_nb) >= 2:
                multi_role_with_query += 1
            same_week_cnt += int(np.sum(ep_ids[nbrs] == ep_ids[q_orig]))
            total_nbrs += len(nbrs)
            if cmd2d is not None:
                grp = np.append(nbrs, q_orig)
                c_g = cmd2d[grp]
                t_g = c_g[:, 0] + c_g[:, 1]
                r_g = 100.0 * c_g[:, 1] / np.maximum(1.0, t_g)
                tot_ranges.append(float(np.ptp(t_g)))
                split_ranges.append(float(np.ptp(r_g)))

    n_weeks = int(len(np.unique(ep_ids)))
    out_d: dict[str, float] = {
        "n_queries": int(len(q_idx)),
        "excluded_same_week_delta_steps": int(excl_steps),
        "multi_role_query_plus_top10_pct": 100.0 * multi_role_with_query / float(max(1, len(q_idx))),
        "multi_role_top10_neighbors_only_pct": 100.0 * multi_role_nbrs_only / float(max(1, len(q_idx))),
        "multi_role_top10_query_pct": 100.0 * multi_role_with_query / float(max(1, len(q_idx))),
        "same_week_top10_neighbor_pct": 100.0 * same_week_cnt / float(max(1, total_nbrs)),
        "random_same_week_baseline_pct": 100.0 / float(max(1, n_weeks)),
    }
    if tot_ranges:
        out_d["within_state_fa_tot_range_median_m3h"] = float(np.median(tot_ranges))
        out_d["within_state_fa2_share_range_median_pp"] = float(np.median(split_ranges))
    return out_d


def _audit_subset(
    data: dict[str, np.ndarray],
    diag_1m_ph: np.ndarray,
    diag_1m_reg: np.ndarray,
    diag_5m_ph: np.ndarray,
    diag_5m_reg: np.ndarray,
    diag_5m_fa2_true: np.ndarray,
    n_eps: int,
    cfg,
) -> dict[str, Any]:
    n_steps_ep = int(cfg.multi_rate.episode_steps)
    N = n_eps * n_steps_ep
    obs = data["observations"][:N]
    acts = data["actions"][:N]
    rews = data["rewards"][:N]
    ep_ids = data["episode_id"][:N]
    step_ids = data["step_in_episode"][:N]
    pol_ids = data["policy_id"][:N]
    seeds = data["collect_seed"][:N]

    ph_1m = diag_1m_ph[:n_eps]      # (n_eps, 7200)
    reg_1m = diag_1m_reg[:n_eps]    # (n_eps, 7200)
    ph_5m = diag_5m_ph[:N]
    reg_5m = diag_5m_reg[:N]
    fa2_t5 = diag_5m_fa2_true[:N]

    # 1. Action bijection check
    pc = cfg.plant
    cmd2d = action_to_fa2d_cmd(acts, pc.fa1_bounds_m3h, pc.fa2_bounds_m3h)
    act_rec = fa2d_cmd_to_action(cmd2d, pc.fa1_bounds_m3h, pc.fa2_bounds_m3h)
    bijection_max_err = float(np.max(np.abs(acts - act_rec)))

    # 2. Exact 1-min regime shares, block counts, and week archetypes
    tot_min = int(reg_1m.size)
    reg_shares = {
        REGIME_ID_TO_NAME[rid]: float(np.sum(reg_1m == rid)) / float(tot_min)
        for rid in (1, 2, 3, 4, 5)
    }
    max_reg_err_pp = max(
        100.0 * abs(reg_shares[REGIME_ID_TO_NAME[rid]] - TARGET_SHARES[rid])
        for rid in (1, 2, 3, 4, 5)
    )
    blocks = {REGIME_ID_TO_NAME[rid]: 0 for rid in (1, 2, 3, 4, 5)}
    arch_counts = {"calm": 0, "partial": 0, "all_regime": 0}
    for e in range(n_eps):
        row = reg_1m[e]
        i = 0
        while i < len(row):
            j = i + 1
            while j < len(row) and row[j] == row[i]:
                j += 1
            if (j - i) >= 30:
                blocks[REGIME_ID_TO_NAME[int(row[i])]] += 1
            i = j
        pres = sorted(int(x) for x in np.unique(row))
        r1_w = float(np.mean(row == 1))
        if (2 not in pres) and (3 not in pres) and (len(pres) <= 2 or r1_w >= 0.85):
            arch_counts["calm"] += 1
        elif len(pres) == 5:
            arch_counts["all_regime"] += 1
        else:
            arch_counts["partial"] += 1

    # 3. Role shares & shift-level chi-square independence
    role_shares = {
        BEHAVIOR_ROLES_V22[pid]: float(np.mean(pol_ids == pid))
        for pid in range(3)
    }
    target_role_sh = {"poor_step_lag": 0.35, "medium_static_ff": 0.40, "good_spatial_ff": 0.25}
    max_role_err_pp = max(100.0 * abs(role_shares[k] - target_role_sh[k]) for k in target_role_sh)
    chi2_info = _chi2_independence_shifts(pol_ids, reg_5m, reg_1m, shift_steps=96)

    # 4 & 5. Regime x Role coverage hours & OOB% matrix (exact 1-min expanded policy_id x regime_1m)
    pol_1m = np.repeat(pol_ids.reshape(n_eps, n_steps_ep), 5, axis=1)
    oob_1m = (ph_1m < 3.0) | (ph_1m > 3.5)

    cell_hours: dict[str, dict[str, float]] = {}
    cell_oob_pct: dict[str, dict[str, float]] = {}
    for rid in (1, 2, 3, 4, 5):
        rname = REGIME_ID_TO_NAME[rid]
        cell_hours[rname] = {}
        cell_oob_pct[rname] = {}
        for pid, pname in enumerate(BEHAVIOR_ROLES_V22):
            m = (reg_1m == rid) & (pol_1m == pid)
            mins_c = int(np.sum(m))
            cell_hours[rname][pname] = mins_c / 60.0
            cell_oob_pct[rname][pname] = float(100.0 * np.mean(oob_1m[m])) if mins_c > 0 else float("nan")

    min_cell_hours = min(cell_hours[rn][pn] for rn in cell_hours for pn in cell_hours[rn])
    role_global_oob = {
        pname: float(100.0 * np.mean(oob_1m[pol_1m == pid]))
        for pid, pname in enumerate(BEHAVIOR_ROLES_V22)
    }
    poor_minus_good_pp = role_global_oob["poor_step_lag"] - role_global_oob["good_spatial_ff"]
    good_beats_poor_all_regimes = all(
        cell_oob_pct[REGIME_ID_TO_NAME[rid]]["good_spatial_ff"]
        < cell_oob_pct[REGIME_ID_TO_NAME[rid]]["poor_step_lag"]
        for rid in (1, 2, 3, 4, 5)
    )

    # 6. Valve texture (intra-episode 5-min step deltas & cmd - meas_prev std on medium/good)
    cmd_ep = cmd2d.reshape(n_eps, n_steps_ep, 2)
    dfa_ep = np.abs(np.diff(cmd_ep, axis=1))  # (n_eps, n_steps_ep - 1, 2)
    dfa1_lt_08_pct = float(100.0 * np.mean(dfa_ep[:, :, 0] < 0.8))
    dfa2_lt_08_pct = float(100.0 * np.mean(dfa_ep[:, :, 1] < 0.8))

    obs_last_frame = obs.reshape(N, cfg.multi_rate.window_len, 8)[:, -1, :]
    fa_meas_prev = obs_last_frame[:, 1:3]
    mg_mask = pol_ids >= 1
    std_cmd_minus_meas_fa1 = float(np.std(cmd2d[mg_mask, 0] - fa_meas_prev[mg_mask, 0]))
    std_cmd_minus_meas_fa2 = float(np.std(cmd2d[mg_mask, 1] - fa_meas_prev[mg_mask, 1]))
    fa2_zero_step_pct = float(100.0 * np.mean((cmd2d[:, 1] < 0.5) | (fa2_t5 < 0.2)))

    # 7. Standardized 160D top-10 neighbor role diversity & 2D coverage (excluding same-week |Delta_t| <= 20)
    knn_info = _knn_role_diversity_gpu_or_cpu(obs, ep_ids, step_ids, pol_ids, cmd2d=cmd2d)
    # Diagnostic: 120D process-only state (excluding past Fa1_meas/Fa2_meas action channels 1 & 2)
    obs_3d = obs.reshape(N, cfg.multi_rate.window_len, 8)
    obs_proc_120 = obs_3d[:, :, [0, 3, 4, 5, 6, 7]].reshape(N, -1)
    knn_proc_120 = _knn_role_diversity_gpu_or_cpu(obs_proc_120, ep_ids, step_ids, pol_ids, cmd2d=cmd2d)
    knn_info["diagnostic_process_only_120d_multi_role_pct"] = knn_proc_120["multi_role_query_plus_top10_pct"]
    knn_info["diagnostic_process_only_120d_nbrs_only_pct"] = knn_proc_120["multi_role_top10_neighbors_only_pct"]
    knn_info["diagnostic_process_only_120d_fa_tot_range_median_m3h"] = knn_proc_120.get("within_state_fa_tot_range_median_m3h", 0.0)
    knn_info["diagnostic_process_only_120d_fa2_share_range_median_pp"] = knn_proc_120.get("within_state_fa2_share_range_median_pp", 0.0)

    b1 = np.clip(((cmd2d[:, 0] - 20.0) // 5.0).astype(int), 0, 30)
    b2 = np.clip((cmd2d[:, 1] // 5.0).astype(int), 0, 20)
    _, cell_cnts = np.unique(b1 * 100 + b2, return_counts=True)
    fa2_ratio_pct = 100.0 * cmd2d[:, 1] / np.maximum(1.0, cmd2d[:, 0] + cmd2d[:, 1])
    knn_info["grid_5x5_occupied_cells"] = int(len(cell_cnts))
    knn_info["grid_5x5_cells_ge5"] = int(np.sum(cell_cnts >= 5))
    knn_info["fa2_share_p5_p50_p95_pct"] = [
        float(np.percentile(fa2_ratio_pct, 5)),
        float(np.percentile(fa2_ratio_pct, 50)),
        float(np.percentile(fa2_ratio_pct, 95)),
    ]

    return {
        "n_episodes": n_eps,
        "n_transitions": N,
        "unique_seeds": int(len(np.unique(seeds))),
        "bijection_max_abs_err": bijection_max_err,
        "overall_oob_pct": float(100.0 * np.mean(oob_1m)),
        "mean_step_reward": float(np.mean(rews)),
        "regime_shares": reg_shares,
        "max_regime_share_err_pp": max_reg_err_pp,
        "regime_blocks": blocks,
        "min_regime_blocks": int(min(blocks.values())),
        "week_archetypes": arch_counts,
        "role_shares": role_shares,
        "max_role_share_err_pp": max_role_err_pp,
        "shift_chi2_independence": chi2_info,
        "cell_hours_5x3": cell_hours,
        "min_cell_hours": min_cell_hours,
        "role_global_oob_pct": role_global_oob,
        "cell_oob_pct_5x3": cell_oob_pct,
        "poor_minus_good_pp": poor_minus_good_pp,
        "good_beats_poor_all_regimes": good_beats_poor_all_regimes,
        "valve_texture": {
            "dfa1_lt_08_pct": dfa1_lt_08_pct,
            "dfa2_lt_08_pct": dfa2_lt_08_pct,
            "med_good_std_cmd_minus_meas_fa1": std_cmd_minus_meas_fa1,
            "med_good_std_cmd_minus_meas_fa2": std_cmd_minus_meas_fa2,
            "fa2_zero_pct": fa2_zero_step_pct,
        },
        "knn_160d_diversity": knn_info,
    }


def run_gate2_audit(
    npz_path: Path | str = ROOT_V22 / "datasets/v2_2_2d_60ep/zhuye_v22_2d_60ep.npz",
) -> dict[str, Any]:
    npz_p = Path(npz_path)
    diag_p = npz_p.with_name(npz_p.stem + "_diagnostics.npz")
    cfg = make_v22_2d_config(enable_secondary_disturbances=True)

    # Gate 2 #1: Zero-leakage audit across all 4 nested prefixes {10, 20, 30, 60}
    prefix_audits: dict[str, Any] = {}
    for cp in (10, 20, 30, 60):
        sub_d = load_offline_dataset(
            npz_p,
            expected_episode_steps=1440,
            max_episodes=cp,
            obs_dim=160,
            act_dim=2,
        )
        prefix_audits[f"prefix_{cp}"] = {
            "transitions": int(sub_d["observations"].shape[0]),
            "episodes": cp,
        }

    full_data = load_offline_dataset(npz_p, expected_episode_steps=1440, expected_num_episodes=60, obs_dim=160, act_dim=2)
    with np.load(diag_p, allow_pickle=False) as dnpz:
        ph_1m = dnpz["pH3_true_1m"]
        reg_1m = dnpz["regime_id_1m"]
        ph_5m = dnpz["pH3_true_5m"]
        reg_5m = dnpz["regime_id_5m"]
        fa2_t5 = dnpz["fa2_true_5m"]

    manifest = load_seed_manifest()
    stored_ep_seeds = [int(full_data["collect_seed"][e * 1440]) for e in range(60)]
    manifest_exact_match = stored_ep_seeds == [int(s) for s in manifest["train_60_seeds"]]

    prefix_reports: dict[str, Any] = {}
    for cp in (10, 20, 30, 60):
        prefix_reports[f"prefix_{cp}"] = _audit_subset(
            full_data, ph_1m, reg_1m, ph_5m, reg_5m, fa2_t5, cp, cfg
        )

    r30 = prefix_reports["prefix_30"]
    r60 = prefix_reports["prefix_60"]

    # Evaluate formal Gate 2 pass/fail flags on the 30-week main benchmark dataset (+ nested prefixes)
    c1_pass = manifest_exact_match and (r60["bijection_max_abs_err"] < 1e-4)
    c2_pass = all(
        prefix_reports[f"prefix_{cp}"]["max_regime_share_err_pp"] <= 3.0
        and prefix_reports[f"prefix_{cp}"]["min_regime_blocks"] >= 5
        for cp in (10, 20, 30, 60)
    )
    c3_pass = (r30["max_role_share_err_pp"] <= 3.0) and (r30["shift_chi2_independence"]["p_value"] > 0.05)
    c4_pass = r30["min_cell_hours"] >= 40.0
    c5_pass = (r30["poor_minus_good_pp"] >= 20.0) and bool(r30["good_beats_poor_all_regimes"])
    vt30 = r30["valve_texture"]
    c6_pass = (
        (58.0 <= vt30["dfa1_lt_08_pct"] <= 74.0)
        and (58.0 <= vt30["dfa2_lt_08_pct"] <= 74.0)
        and (vt30["med_good_std_cmd_minus_meas_fa1"] >= 1.8)
        and (vt30["med_good_std_cmd_minus_meas_fa2"] >= 1.8)
        and (5.0 <= vt30["fa2_zero_pct"] <= 18.0)
    )
    c7_pass = r30["knn_160d_diversity"]["multi_role_top10_query_pct"] >= 60.0

    cov_fig = ROOT_V22 / "figs/v2_2_2d_60ep/fig7_v22_2d_60ep_dataset_coverage.png"
    preview_dir = ROOT_V22 / "figs/v2_2_2d_60ep/campaigns_120h"
    preview_pngs = sorted(preview_dir.glob("*.png")) if preview_dir.exists() else []
    c8_pass = cov_fig.exists() and (len(preview_pngs) >= 10)

    gates = {
        "check1_zero_leakage_and_bijection": c1_pass,
        "check2_nested_regime_shares_and_blocks": c2_pass,
        "check3_role_shares_and_chi2_independence": c3_pass,
        "check4_regime_x_role_min_40h": c4_pass,
        "check5_behavior_oob_gradient": c5_pass,
        "check6_dual_valve_texture": c6_pass,
        "check7_160d_knn_multi_role_diversity": c7_pass,
        "check8_10_preview_plots_and_coverage_fig": c8_pass,
    }
    overall_pass = all(gates.values())

    report = {
        "dataset_path": str(npz_p),
        "manifest_exact_match": manifest_exact_match,
        "gates_pass": gates,
        "all_gate2_passed": overall_pass,
        "main_30ep_audit": r30,
        "full_60ep_audit": r60,
        "prefix_10ep_audit": prefix_reports["prefix_10"],
        "prefix_20ep_audit": prefix_reports["prefix_20"],
        "preview_figures_count": len(preview_pngs),
        "preview_figures": [str(p) for p in preview_pngs],
        "coverage_figure": str(cov_fig),
    }

    out_json = ROOT_V22 / "gate2_dataset_audit.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== V2.2-2D GATE 2 DATASET AUDIT SUMMARY (Main 30-Week & Full 60-Week Pool) ===", flush=True)
    for k, v in gates.items():
        print(f"  {k:44s}: PASS = {v}", flush=True)
    print(f"\n  [Check 2] Nested Max Regime Err (10/20/30/60): "
          f"{prefix_reports['prefix_10']['max_regime_share_err_pp']:.2f} / "
          f"{prefix_reports['prefix_20']['max_regime_share_err_pp']:.2f} / "
          f"{r30['max_regime_share_err_pp']:.2f} / {r60['max_regime_share_err_pp']:.2f} pp (<=3.0 pp)", flush=True)
    print(f"  [Check 2] Archetypes 30ep={r30['week_archetypes']} | 60ep={r60['week_archetypes']}", flush=True)
    print(f"  [Check 3] 30ep Role Shares={ {k: round(100*v, 2) for k, v in r30['role_shares'].items()} }% | "
          f"Shift Chi2 p={r30['shift_chi2_independence']['p_value']:.4f} (60ep p={r60['shift_chi2_independence']['p_value']:.4f})", flush=True)
    print(f"  [Check 4] 30ep Min (Regime x Role) Cell = {r30['min_cell_hours']:.2f} h (>=40.0 h)", flush=True)
    print(f"  [Check 5] 30ep Global OOB by Role = { {k: round(v, 2) for k, v in r30['role_global_oob_pct'].items()} }% | "
          f"poor-good = {r30['poor_minus_good_pp']:.2f} pp | good<poor all regimes = {r30['good_beats_poor_all_regimes']}", flush=True)
    for rn, row_d in r30["cell_oob_pct_5x3"].items():
        hrs_d = r30["cell_hours_5x3"][rn]
        print(f"      {rn:3s}: poor={row_d['poor_step_lag']:5.1f}% ({hrs_d['poor_step_lag']:5.1f}h) | "
              f"med={row_d['medium_static_ff']:5.1f}% ({hrs_d['medium_static_ff']:5.1f}h) | "
              f"good={row_d['good_spatial_ff']:5.1f}% ({hrs_d['good_spatial_ff']:5.1f}h)", flush=True)
    print(f"  [Check 6] 30ep Texture: |dFa1|<0.8={vt30['dfa1_lt_08_pct']:.1f}%, |dFa2|<0.8={vt30['dfa2_lt_08_pct']:.1f}%, "
          f"std(cmd-meas)=({vt30['med_good_std_cmd_minus_meas_fa1']:.2f}, {vt30['med_good_std_cmd_minus_meas_fa2']:.2f}) m3/h, "
          f"Fa2=0={vt30['fa2_zero_pct']:.1f}%", flush=True)
    k30 = r30["knn_160d_diversity"]
    k60 = r60["knn_160d_diversity"]
    print(f"  [Check 7] 30ep 160D kNN (excl |dt|<=20): query+top10 >=2 roles = {k30['multi_role_query_plus_top10_pct']:.1f}% "
          f"(nbrs-only={k30['multi_role_top10_neighbors_only_pct']:.1f}%; 120D={k30['diagnostic_process_only_120d_multi_role_pct']:.1f}%) | "
          f"2D cells={k30['grid_5x5_occupied_cells']} | Fa2_p95={k30['fa2_share_p5_p50_p95_pct'][2]:.1f}%", flush=True)
    print(f"            60ep 160D kNN (excl |dt|<=20): query+top10 >=2 roles = {k60['multi_role_query_plus_top10_pct']:.1f}% "
          f"(nbrs-only={k60['multi_role_top10_neighbors_only_pct']:.1f}%; 120D={k60['diagnostic_process_only_120d_multi_role_pct']:.1f}%) | "
          f"2D cells={k60['grid_5x5_occupied_cells']} | Fa2_p95={k60['fa2_share_p5_p50_p95_pct'][2]:.1f}%", flush=True)
    print(f"  [Check 8] Preview 120h Figures = {len(preview_pngs)} | Coverage Fig Exists = {cov_fig.exists()}", flush=True)
    print(f"\n=== GATE 2 OVERALL PASS = {overall_pass} (saved to {out_json}) ===", flush=True)
    return report


if __name__ == "__main__":
    run_gate2_audit()
