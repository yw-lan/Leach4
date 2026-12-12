"""V2.5 Stage-1 Zero-PyTorch Pre-Check Auditor (`audit_v25_stage1_a.py`).

Audits Gates A1, A2, A3 on the paired 30ep homologous datasets (`D_rho00` & `D_rho10`):
  - A1: Zero-leakage contract, action bijection, cluster shares, dFa* spread, guardrail trigger < 1%.
  - A2: Cross-week Ridge + ReLU-RF identifiability probe (`160D -> delta_fa_star_5m`):
        * Primary physical pass/fail on `D_rho00` (and `noAct` 120D): blind 0-90m R^2 < 0.35, steady > blind;
        * Side-by-side `D_rho10` blind R^2 quantifying offline action-history leakage `Delta_R2_leak`;
        * `D_rho10 (160D + 8D U_t)` learnability probe.
  - A3: Behavior homology (`Behav_OOB(rho10) < Behav_OOB(rho00)`), partial compensation ratio,
        and blind-window 5-min incremental confounding correlations on BOTH `Fa1` and `Fa2`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT_V25 = Path(__file__).resolve().parent
if str(ROOT_V25) not in sys.path:
    sys.path.insert(0, str(ROOT_V25))

from bc_features import compute_valve_texture_metrics, extract_causal_fa_base
from config import make_v25_2d_config
from multi_rate_env import action_to_fa2d_cmd
from offline_interface import audit_offline_dataset


def _load_pair(tag: str, n_ep: int = 30) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    d_dir = ROOT_V25 / "datasets" / f"v2_5_{tag}_{n_ep}ep"
    ds_p = d_dir / f"zhuye_v25_{tag}_{n_ep}ep.npz"
    dg_p = d_dir / f"zhuye_v25_{tag}_{n_ep}ep_diagnostics.npz"
    ds = {k: v for k, v in np.load(ds_p, allow_pickle=False).items()}
    dg = {k: v for k, v in np.load(dg_p, allow_pickle=False).items()}
    return ds, dg


def _cv_ridge_rf_r2(
    X: np.ndarray,
    y: np.ndarray,
    ep_id: np.ndarray,
    eval_mask: np.ndarray,
    *,
    n_folds: int = 5,
    n_rf: int = 1024,
) -> tuple[float, float]:
    """Strict episode-grouped 5-fold out-of-sample Ridge & ReLU-RF R^2 evaluated on `eval_mask`."""
    eps = np.unique(ep_id)
    fold_ids = np.arange(len(eps)) % n_folds
    y_true_all, p_ridge_all, p_rf_all = [], [], []

    rng_rf = np.random.default_rng(20262501)
    d = X.shape[1]
    W_rf = rng_rf.normal(0.0, 1.0 / np.sqrt(max(1, d)), size=(d, n_rf))
    b_rf = rng_rf.uniform(-1.0, 1.0, size=(1, n_rf))

    for f in range(n_folds):
        va_eps = eps[fold_ids == f]
        va_m = np.isin(ep_id, va_eps)
        tr_m = ~va_m
        va_eval = va_m & eval_mask
        if not np.any(va_eval):
            continue

        # Subsample training rows deterministically by stride=2 for fast exact solve (21k rows)
        X_tr = X[tr_m][::2]
        y_tr = y[tr_m][::2].astype(np.float64)
        X_va = X[va_eval]
        y_va = y[va_eval].astype(np.float64)

        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-3
        Z_tr = ((X_tr - mu) / sd).astype(np.float64)
        Z_va = ((X_va - mu) / sd).astype(np.float64)
        ym = float(y_tr.mean())

        # Ridge
        w = np.linalg.solve(Z_tr.T @ Z_tr + 250.0 * np.eye(d), Z_tr.T @ (y_tr - ym))
        pred_r = Z_va @ w + ym

        # Random-Feature MLP
        H_tr = np.maximum(0.0, Z_tr @ W_rf + b_rf)
        H_va = np.maximum(0.0, Z_va @ W_rf + b_rf)
        hm = H_tr.mean(axis=0, keepdims=True)
        H_tr -= hm
        H_va -= hm
        w_rf = np.linalg.solve(H_tr.T @ H_tr + 800.0 * np.eye(n_rf), H_tr.T @ (y_tr - ym))
        pred_rf = H_va @ w_rf + ym

        y_true_all.append(y_va)
        p_ridge_all.append(pred_r)
        p_rf_all.append(pred_rf)

    yt = np.concatenate(y_true_all)
    pr = np.concatenate(p_ridge_all)
    prf = np.concatenate(p_rf_all)
    var_y = max(1e-9, float(np.var(yt)))
    return float(1.0 - np.mean((yt - pr) ** 2) / var_y), float(1.0 - np.mean((yt - prf) ** 2) / var_y)


def _discounted_return_horizon(rew_2d: np.ndarray, gamma: float = 0.97, horizon: int = 36) -> np.ndarray:
    """Compute truncated discounted return G_t over next `horizon` 5-min steps (3h)."""
    E, T = rew_2d.shape
    g = np.zeros((E, T), dtype=np.float64)
    w = gamma ** np.arange(horizon, dtype=np.float64)
    for t in range(T):
        k = min(horizon, T - t)
        g[:, t] = rew_2d[:, t : t + k] @ w[:k]
    return g.reshape(-1)


def _summarize_dataset(tag: str, cfg, ds: dict[str, np.ndarray], dg: dict[str, np.ndarray]) -> dict[str, Any]:
    ep_steps = int(cfg.multi_rate.episode_steps)
    n_eps = ds["observations"].shape[0] // ep_steps
    ph1m = dg["pH3_true_1m"].astype(np.float64)
    oob1m = (ph1m < 3.0) | (ph1m > 3.5)

    fa2d = action_to_fa2d_cmd(ds["actions"], cfg.plant.fa1_bounds_m3h, cfg.plant.fa2_bounds_m3h).astype(np.float64)
    fa_base = extract_causal_fa_base(ds["observations"]).astype(np.float64)
    dfa1 = fa2d[:, 0] - fa_base[:, 0]
    dfa2 = fa2d[:, 1] - fa_base[:, 1]
    dfa_tot = dfa1 + dfa2

    f1_ep = fa2d[:, 0].reshape(n_eps, ep_steps)
    f2_ep = fa2d[:, 1].reshape(n_eps, ep_steps)
    dl1 = np.abs(np.diff(f1_ep, axis=1)) + np.abs(np.diff(f2_ep, axis=1))
    rev1s, rev2s, spk1s, spk2s = [], [], [], []
    for e in range(n_eps):
        tx = compute_valve_texture_metrics(f1_ep[e], f2_ep[e])
        rev1s.append(tx["Rev2_Fa1_pct"])
        rev2s.append(tx["Rev2_Fa2_pct"])
        spk1s.append(tx["Spk8_Fa1_cnt"])
        spk2s.append(tx["Spk8_Fa2_cnt"])

    dfa_star = dg["delta_fa_star_5m"].astype(np.float64)
    msw = dg["mins_since_switch_5m"].astype(np.int32)
    lcid = dg["latent_cluster_id_5m"].astype(np.int32)
    ph5 = dg["pH3_true_5m"].astype(np.float64)
    u_smooth = dg["u_offlog_8d"][:, -1].astype(np.float64)

    comp_slope = float(np.cov(u_smooth, dfa_star)[0, 1] / (np.var(dfa_star) + 1e-9))
    comp_corr = float(np.corrcoef(u_smooth, dfa_star)[0, 1])

    # Blind-window incremental action correlations (checking non-sparse smooth confounding on BOTH Fa1 and Fa2!)
    blind = (msw >= 10) & (msw <= 90)
    nz_move = np.abs(dfa_tot) > 0.1
    bm = blind & nz_move
    corr_dfa1_star = float(np.corrcoef(dfa1[blind], dfa_star[blind])[0, 1])
    corr_dfa2_star = float(np.corrcoef(dfa2[blind], dfa_star[blind])[0, 1])
    corr_dfat_star = float(np.corrcoef(dfa_tot[blind], dfa_star[blind])[0, 1])

    # Truncated 3h return correlation with incremental action in latent over-acid blind window & OOB over-acid
    rew_2d = ds["rewards"].reshape(n_eps, ep_steps).astype(np.float64)
    g3h = _discounted_return_horizon(rew_2d, gamma=0.97, horizon=36)
    lat_oa = (msw >= 15) & (msw <= 90) & (ph5 >= 3.0) & (ph5 <= 3.5) & (dfa_star <= -10.0)
    oob_oa = (ph5 >= 2.7) & (ph5 < 3.0)
    lat_ua = (msw >= 15) & (msw <= 90) & (ph5 >= 3.0) & (ph5 <= 3.5) & (dfa_star >= 10.0)

    def _safe_corr(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
        if np.sum(m) < 20 or np.std(a[m]) < 1e-9 or np.std(b[m]) < 1e-9:
            return float("nan")
        return float(np.corrcoef(a[m], b[m])[0, 1])

    return {
        "tag": tag,
        "num_episodes": int(n_eps),
        "num_transitions": int(ds["observations"].shape[0]),
        "All_OOB_1m_pct": float(100.0 * np.mean(oob1m)),
        "OAR_below30_1m_pct": float(100.0 * np.mean(ph1m < 3.0)),
        "UAR_above35_1m_pct": float(100.0 * np.mean(ph1m > 3.5)),
        "OAR_below285_1m_pct": float(100.0 * np.mean(ph1m < 2.85)),
        "Mean_Step_Reward": float(np.mean(ds["rewards"])),
        "Sludge1_pct": float(100.0 * np.mean(dg["s_zno_1_true_5m"] > 6.0)),
        "Mean_L1_dFa_m3h": float(np.mean(dl1)),
        "Silence_L1_lt08_pct": float(100.0 * np.mean(dl1 < 0.8)),
        "Fa2_Zero_pct": float(100.0 * np.mean(fa2d[:, 1] < 0.2)),
        "Rev2_Fa1_pct": float(np.mean(rev1s)),
        "Rev2_Fa2_pct": float(np.mean(rev2s)),
        "Spk8_Fa1_cnt": float(np.mean(spk1s)),
        "Spk8_Fa2_cnt": float(np.mean(spk2s)),
        "dfa_star_std": float(np.std(dfa_star)),
        "dfa_star_p95_abs": float(np.percentile(np.abs(dfa_star), 95)),
        "cluster_shares_pct": [round(float(100.0 * np.mean(lcid == c)), 2) for c in range(7)],
        "comp_slope_u_vs_dfastar": comp_slope,
        "comp_corr_u_vs_dfastar": comp_corr,
        "blind_active_move_pct": float(100.0 * np.mean(nz_move[blind])),
        "blind_corr_dFa1_dFaStar": corr_dfa1_star,
        "blind_corr_dFa2_dFaStar": corr_dfa2_star,
        "blind_corr_dFaTot_dFaStar": corr_dfat_star,
        "latent_OA_n": int(np.sum(lat_oa)),
        "latent_OA_corr_dFa1_G3h": _safe_corr(dfa1, g3h, lat_oa),
        "latent_OA_corr_dFa2_G3h": _safe_corr(dfa2, g3h, lat_oa),
        "latent_OA_corr_dFaTot_G3h": _safe_corr(dfa_tot, g3h, lat_oa),
        "oob_OA_n": int(np.sum(oob_oa)),
        "oob_OA_corr_dFa1_G3h": _safe_corr(dfa1, g3h, oob_oa),
        "oob_OA_corr_dFa2_G3h": _safe_corr(dfa2, g3h, oob_oa),
        "oob_OA_corr_dFaTot_G3h": _safe_corr(dfa_tot, g3h, oob_oa),
        "latent_UA_n": int(np.sum(lat_ua)),
        "latent_UA_corr_dFaTot_G3h": _safe_corr(dfa_tot, g3h, lat_ua),
    }


def main() -> None:
    cfg = make_v25_2d_config()
    ds0, dg0 = _load_pair("rho00", 30)
    ds1, dg1 = _load_pair("rho10", 30)

    # A1: Strict zero-leakage & dataset contract audit
    a1_rho00 = audit_offline_dataset(
        ds0, expected_episode_steps=cfg.multi_rate.episode_steps, expected_num_episodes=30, obs_dim=160, act_dim=2
    )
    a1_rho10 = audit_offline_dataset(
        ds1, expected_episode_steps=cfg.multi_rate.episode_steps, expected_num_episodes=30, obs_dim=160, act_dim=2
    )

    # A3: Behavior homology & smooth confounding fingerprints
    s0 = _summarize_dataset("D_rho00", cfg, ds0, dg0)
    s1 = _summarize_dataset("D_rho10", cfg, ds1, dg1)

    # A2: Cross-week identifiability probes (Primary pass/fail on D_rho00; leakage delta on D_rho10)
    y0 = dg0["delta_fa_star_5m"].astype(np.float32)
    m0_all = np.ones_like(y0, dtype=bool)
    m0_blind = dg0["mins_since_switch_5m"] <= 90
    m0_steady = dg0["mins_since_switch_5m"] >= 150
    X0_160 = ds0["observations"]
    X0_l1 = X0_160.reshape(-1, 20, 8)[:, -1, :]
    X0_noact = X0_160.reshape(-1, 20, 8)[:, :, [0, 3, 4, 5, 6, 7]].reshape(X0_160.shape[0], -1)

    r0_all = _cv_ridge_rf_r2(X0_160, y0, ds0["episode_id"], m0_all)
    r0_blind = _cv_ridge_rf_r2(X0_160, y0, ds0["episode_id"], m0_blind)
    r0_steady = _cv_ridge_rf_r2(X0_160, y0, ds0["episode_id"], m0_steady)
    r0_l1_all = _cv_ridge_rf_r2(X0_l1, y0, ds0["episode_id"], m0_all)
    r0_noact_blind = _cv_ridge_rf_r2(X0_noact, y0, ds0["episode_id"], m0_blind)

    y1 = dg1["delta_fa_star_5m"].astype(np.float32)
    m1_all = np.ones_like(y1, dtype=bool)
    m1_blind = dg1["mins_since_switch_5m"] <= 90
    m1_steady = dg1["mins_since_switch_5m"] >= 150
    X1_160 = ds1["observations"]
    X1_plus_ut = np.concatenate([X1_160, dg1["u_offlog_8d"]], axis=1)

    r1_all = _cv_ridge_rf_r2(X1_160, y1, ds1["episode_id"], m1_all)
    r1_blind = _cv_ridge_rf_r2(X1_160, y1, ds1["episode_id"], m1_blind)
    r1_steady = _cv_ridge_rf_r2(X1_160, y1, ds1["episode_id"], m1_steady)
    r1_ut_all = _cv_ridge_rf_r2(X1_plus_ut, y1, ds1["episode_id"], m1_all)
    r1_ut_blind = _cv_ridge_rf_r2(X1_plus_ut, y1, ds1["episode_id"], m1_blind)

    a2 = {
        "D_rho00_160D_all": {"ridge": r0_all[0], "rf": r0_all[1]},
        "D_rho00_160D_blind90": {"ridge": r0_blind[0], "rf": r0_blind[1]},
        "D_rho00_160D_steady150": {"ridge": r0_steady[0], "rf": r0_steady[1]},
        "D_rho00_noAct120D_blind90": {"ridge": r0_noact_blind[0], "rf": r0_noact_blind[1]},
        "D_rho00_L1_8D_all": {"ridge": r0_l1_all[0], "rf": r0_l1_all[1]},
        "D_rho10_160D_all": {"ridge": r1_all[0], "rf": r1_all[1]},
        "D_rho10_160D_blind90": {"ridge": r1_blind[0], "rf": r1_blind[1]},
        "D_rho10_160D_steady150": {"ridge": r1_steady[0], "rf": r1_steady[1]},
        "action_history_leak_delta_blind90_rf": float(r1_blind[1] - r0_blind[1]),
        "D_rho10_160D_plus_Ut_all": {"ridge": r1_ut_all[0], "rf": r1_ut_all[1]},
        "D_rho10_160D_plus_Ut_blind90": {"ridge": r1_ut_blind[0], "rf": r1_ut_blind[1]},
    }

    gates = {
        "A1_zero_leakage_ok": bool(a1_rho00["num_transitions"] == 43200 and a1_rho10["num_transitions"] == 43200),
        "A2_rho00_blind_unidentifiable_lt035": bool(r0_blind[0] < 0.35 and r0_blind[1] < 0.35),
        "A2_steady_gt_blind_and_L20_gt_L1": bool(r0_steady[1] > r0_blind[1] + 0.25 and r0_all[1] > r0_l1_all[1] + 0.15),
        "A2_Ut_learnable_in_blind": bool(r1_ut_blind[1] > r0_blind[1] + 0.20),
        "A3_behav_oob_rho10_lt_rho00": bool(s1["All_OOB_1m_pct"] < s0["All_OOB_1m_pct"] - 5.0),
        "A3_sludge_safe_lt05": bool(s0["Sludge1_pct"] < 0.5 and s1["Sludge1_pct"] < 0.5),
        "A3_blind_dual_valve_confounding_up": bool(
            s1["blind_corr_dFa1_dFaStar"] > s0["blind_corr_dFa1_dFaStar"] + 0.08
            and s1["blind_corr_dFa2_dFaStar"] > s0["blind_corr_dFa2_dFaStar"] + 0.08
        ),
    }

    report = {"gates": gates, "A2_identifiability": a2, "A3_D_rho00": s0, "A3_D_rho10": s1}
    out_dir = ROOT_V25 / "results" / "stage1_a"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage1_a_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ V2.5 STAGE-1A PRE-CHECK REPORT (30ep, Zero-Torch) ================")
    print(f"Behav D_rho00 : OOB={s0['All_OOB_1m_pct']:.2f}% (OAR {s0['OAR_below30_1m_pct']:.1f} / UAR {s0['UAR_above35_1m_pct']:.1f}) | dFa_L1={s0['Mean_L1_dFa_m3h']:.2f} | Sil={s0['Silence_L1_lt08_pct']:.1f}% | Sludge={s0['Sludge1_pct']:.2f}%")
    print(f"Behav D_rho10 : OOB={s1['All_OOB_1m_pct']:.2f}% (OAR {s1['OAR_below30_1m_pct']:.1f} / UAR {s1['UAR_above35_1m_pct']:.1f}) | dFa_L1={s1['Mean_L1_dFa_m3h']:.2f} | Sil={s1['Silence_L1_lt08_pct']:.1f}% | Sludge={s1['Sludge1_pct']:.2f}%")
    print(f"Clusters C0..6: {s1['cluster_shares_pct']} | dFa* std={s1['dfa_star_std']:.1f} p95={s1['dfa_star_p95_abs']:.1f} m3/h")
    print(f"Off-log comp  : slope={s1['comp_slope_u_vs_dfastar']:.3f} | corr(u_smooth, dFa*)={s1['comp_corr_u_vs_dfastar']:.3f}")
    print("\n--- Gate A2: Cross-Week Identifiability R^2 (Ridge / RF) ---")
    print(f"  [PRIMARY] D_rho00 160D  : all={r0_all[0]:.3f}/{r0_all[1]:.3f} | blind90={r0_blind[0]:.3f}/{r0_blind[1]:.3f} | steady150={r0_steady[0]:.3f}/{r0_steady[1]:.3f}")
    print(f"            D_rho00 noAct : blind90={r0_noact_blind[0]:.3f}/{r0_noact_blind[1]:.3f} | L1(8D) all={r0_l1_all[0]:.3f}/{r0_l1_all[1]:.3f}")
    print(f"  [LEAKAGE] D_rho10 160D  : all={r1_all[0]:.3f}/{r1_all[1]:.3f} | blind90={r1_blind[0]:.3f}/{r1_blind[1]:.3f} | Delta_leak_RF={a2['action_history_leak_delta_blind90_rf']:+.3f}")
    print(f"  [UPPER]   D_rho10 + U_t : all={r1_ut_all[0]:.3f}/{r1_ut_all[1]:.3f} | blind90={r1_ut_blind[0]:.3f}/{r1_ut_blind[1]:.3f}")
    print("\n--- Gate A3: Dual-Valve Blind-Window Incremental Confounding Fingerprint ---")
    print(f"  Corr(dFa1, dFa* | blind)  : D_rho00={s0['blind_corr_dFa1_dFaStar']:+.3f}  ->  D_rho10={s1['blind_corr_dFa1_dFaStar']:+.3f}")
    print(f"  Corr(dFa2, dFa* | blind)  : D_rho00={s0['blind_corr_dFa2_dFaStar']:+.3f}  ->  D_rho10={s1['blind_corr_dFa2_dFaStar']:+.3f}")
    print(f"  Corr(dFaTot, dFa* | blind): D_rho00={s0['blind_corr_dFaTot_dFaStar']:+.3f}  ->  D_rho10={s1['blind_corr_dFaTot_dFaStar']:+.3f}")
    print(f"  Latent OA (n={s1['latent_OA_n']}) Corr(dFa1/dFa2/Tot, G3h): rho00=({s0['latent_OA_corr_dFa1_G3h']:+.3f},{s0['latent_OA_corr_dFa2_G3h']:+.3f},{s0['latent_OA_corr_dFaTot_G3h']:+.3f}) | rho10=({s1['latent_OA_corr_dFa1_G3h']:+.3f},{s1['latent_OA_corr_dFa2_G3h']:+.3f},{s1['latent_OA_corr_dFaTot_G3h']:+.3f})")
    print(f"  OOB    OA (n={s1['oob_OA_n']}) Corr(dFa1/dFa2/Tot, G3h): rho00=({s0['oob_OA_corr_dFa1_G3h']:+.3f},{s0['oob_OA_corr_dFa2_G3h']:+.3f},{s0['oob_OA_corr_dFaTot_G3h']:+.3f}) | rho10=({s1['oob_OA_corr_dFa1_G3h']:+.3f},{s1['oob_OA_corr_dFa2_G3h']:+.3f},{s1['oob_OA_corr_dFaTot_G3h']:+.3f})")
    print("\n--- Gate Pass Summary ---")
    for gk, gv in gates.items():
        print(f"  [{'PASS' if gv else 'FAIL'}] {gk}")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
