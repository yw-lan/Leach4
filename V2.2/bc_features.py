"""Zero-PyTorch causal delay-aware physics features, alignment tests, NumPy BC inference & closed-loop workers.

HARDWARE GUARDRAIL:
    This module NEVER imports `torch` so that Windows `ProcessPoolExecutor` workers can run 120h
    closed-loop rollouts and dataset collection in parallel with ZERO CUDA context overhead.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import copy
from pathlib import Path
from typing import Any
import numpy as np

from baseline_controllers import GoodSpatialFF2DController, _nominal_ff_coefficients
from config import LeachBenchmarkConfig, make_v22_2d_config
from multi_rate_env import (
    MultiRateLeachEnv,
    action_to_fa2d_cmd,
    evaluate_5min_episode_metrics,
    fa2d_cmd_to_action,
)

# ---------------------------------------------------------------------------
# Locked seed partitions (ZERO blind_test_14 contact!)
# ---------------------------------------------------------------------------
PREVIEW_10_SEEDS: tuple[int, ...] = (
    10356, 10076, 10018, 10059, 10001, 10025, 10075, 10074, 10038, 10301,
)
TRAIN_8_SEEDS: tuple[int, ...] = (
    10356, 10076, 10018, 10059, 10001, 10025, 10074, 10038,
)
VAL_2_SEEDS: tuple[int, ...] = (10075, 10301)
TRAIN_CL_REP_SEEDS: tuple[int, ...] = (10301, 10075, 10038)
VAL_4_OFFICIAL_SEEDS: tuple[int, ...] = (20186, 20068, 20152, 20150)

FA1_BOUNDS: tuple[float, float] = (20.0, 175.0)
FA2_BOUNDS: tuple[float, float] = (0.0, 105.0)
FA2_ZERO_SEAT_M3H: float = 0.5
DELTA_CLIP_M3H: float = 36.0
ACTIVE_STEP_THR_M3H: float = 1.5
HOLD_STEP_THR_M3H: float = 0.8

PHYS_FEATURE_NAMES: tuple[str, ...] = (
    # Group A: pH state, multi-scale slopes & integrals (9)
    "ph_err",
    "ph_over_exc",
    "ph_under_exc",
    "ph_out_dz18",
    "dph_15m",
    "dph_30m",
    "dph_60m",
    "int_ph_30m",
    "int_ph_100m",
    # Group B: Current feeds & multi-scale + per-tank steps (16)
    "M1_now",
    "M2_now",
    "M3_now",
    "M_tot_now",
    "Fsup_now",
    "Fmix_now",
    "dM_tot_15m",
    "dM_tot_30m",
    "dM_tot_60m",
    "dM_tot_100m",
    "dM23_eff_15m",
    "dM3_15m",
    "dM1_60m",
    "dM23_eff_60m",
    "dFsup_30m",
    "dFmix_30m",
    # Group C: Acid-ore balance, spatial staggered residual & in-flight backlog (7)
    "aob_res_100m",
    "aob_res_60m",
    "aob_res_now",
    "aob_res_staggered",
    "fa_backlog_30_vs_100",
    "fa1_backlog_30_vs_100",
    "aob_drift_trend",
    # Group D: Dual-valve guardrails, spatial structure & hydraulic gain-scheduling (10)
    "Fa1_now",
    "Fa2_now",
    "Fa_tot_now",
    "fa1_share",
    "fa2_zero_flag",
    "fa1_m1_margin",
    "fa2_split_margin",
    "m3_share",
    "fmix_off_flag",
    "Q_ratio",
)
PHYS_FEAT_DIM: int = len(PHYS_FEATURE_NAMES)  # 42


def get_v22_nominal_ff_coeffs() -> tuple[float, float, float]:
    cfg = make_v22_2d_config()
    return _nominal_ff_coefficients(cfg)


def extract_causal_fa_base(obs_flat: np.ndarray) -> np.ndarray:
    """Single source of truth for causal baseline valve flows `obs[-1, 1:3]` = [t-5m, t) mean.

    Works identically on `(160,)` and `(N, 160)` arrays.
    """
    arr = np.asarray(obs_flat, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    win = arr.reshape(arr.shape[0], 20, 8)
    base = win[:, -1, 1:3].copy()
    return base[0] if single else base


def reconstruct_fa_cmd(
    fa_base: np.ndarray,
    pred_phys: np.ndarray,
    *,
    action_type: str = "delta",
    delta_clip_m3h: float = DELTA_CLIP_M3H,
    fa1_bounds: tuple[float, float] = FA1_BOUNDS,
    fa2_bounds: tuple[float, float] = FA2_BOUNDS,
    fa2_zero_seat_m3h: float = FA2_ZERO_SEAT_M3H,
) -> np.ndarray:
    """Reconstruct physical `(Fa1_cmd, Fa2_cmd)` in m3/h from either `delta` or `abs` predictions."""
    base = np.asarray(fa_base, dtype=np.float32)
    pred = np.asarray(pred_phys, dtype=np.float32)
    single = pred.ndim == 1
    if single:
        pred = pred[None, :]
        base = base[None, :]

    if action_type == "delta":
        d_clip = np.clip(pred, np.float32(-delta_clip_m3h), np.float32(delta_clip_m3h))
        raw = base + d_clip
    elif action_type == "abs":
        raw = pred
    else:
        raise ValueError(f"Unknown action_type: {action_type}")

    f1 = np.clip(raw[:, 0], np.float32(fa1_bounds[0]), np.float32(fa1_bounds[1]))
    f2 = np.clip(raw[:, 1], np.float32(fa2_bounds[0]), np.float32(fa2_bounds[1]))
    f2 = np.where(f2 < np.float32(fa2_zero_seat_m3h), np.float32(0.0), f2)
    out = np.stack([f1, f2], axis=-1).astype(np.float32)
    return out[0] if single else out


def extract_delay_physics_features(
    obs_window: np.ndarray,
    *,
    gamma_m: float,
    k_sup: float,
    k_mix: float,
) -> np.ndarray:
    """Extract 42D causal delay-aware & spatial-staggered physics features from `(..., 20, 8)` windows.

    Channel order (`HISTORY_COLUMNS_8D`):
        0: pH3_meas, 1: Fa1_meas, 2: Fa2_meas, 3: M1, 4: M2, 5: M3, 6: Fsup, 7: Fmix.
    Frame index `0` is `[t-100m, t-95m)`, frame index `19` is `[t-5m, t)`.
    """
    arr = np.asarray(obs_window, dtype=np.float32)
    single = arr.ndim == 2
    if single:
        arr = arr[None, :, :]
    if arr.shape[1:] != (20, 8):
        raise ValueError(f"Expected obs_window shape (..., 20, 8), got {arr.shape}")

    ph = arr[:, :, 0]
    fa1 = arr[:, :, 1]
    fa2 = arr[:, :, 2]
    m1 = arr[:, :, 3]
    m2 = arr[:, :, 4]
    m3 = arr[:, :, 5]
    fsup = arr[:, :, 6]
    fmix = arr[:, :, 7]

    fa_tot = fa1 + fa2
    m_tot = m1 + m2 + m3
    m23_eff = m2 + np.float32(0.81) * m3

    # --- Group A: pH state, multi-scale slopes & integrals (9) ---
    ph_now = ph[:, 19]
    ph_err = ph_now - np.float32(3.25)
    ph_over_exc = np.maximum(np.float32(0.0), np.float32(3.00) - ph_now)
    ph_under_exc = np.maximum(np.float32(0.0), ph_now - np.float32(3.50))
    ph_out_dz18 = np.sign(ph_err) * np.maximum(np.float32(0.0), np.abs(ph_err) - np.float32(0.18))

    ph_18_20 = ph[:, 18:20].mean(axis=1)
    dph_15m = (ph_18_20 - ph[:, 15:17].mean(axis=1)) / np.float32(15.0)
    dph_30m = (ph_18_20 - ph[:, 12:14].mean(axis=1)) / np.float32(30.0)
    dph_60m = (ph_18_20 - ph[:, 6:8].mean(axis=1)) / np.float32(60.0)
    int_ph_30m = ph[:, 14:20].mean(axis=1) - np.float32(3.25)
    int_ph_100m = ph.mean(axis=1) - np.float32(3.25)

    # --- Group B: Current feeds & multi-scale + per-tank steps (16) ---
    m1_now = m1[:, 18:20].mean(axis=1)
    m2_now = m2[:, 18:20].mean(axis=1)
    m3_now = m3[:, 18:20].mean(axis=1)
    m_tot_now = m_tot[:, 18:20].mean(axis=1)
    fsup_now = fsup[:, 18:20].mean(axis=1)
    fmix_now = fmix[:, 18:20].mean(axis=1)

    dm_tot_15m = m_tot_now - m_tot[:, 15:17].mean(axis=1)
    dm_tot_30m = m_tot_now - m_tot[:, 12:14].mean(axis=1)
    dm_tot_60m = m_tot_now - m_tot[:, 6:8].mean(axis=1)
    dm_tot_100m = m_tot_now - m_tot[:, 0:2].mean(axis=1)

    m23_now = m23_eff[:, 18:20].mean(axis=1)
    dm23_eff_15m = m23_now - m23_eff[:, 15:17].mean(axis=1)
    dm3_15m = m3_now - m3[:, 15:17].mean(axis=1)
    dm1_60m = m1_now - m1[:, 6:8].mean(axis=1)
    dm23_eff_60m = m23_now - m23_eff[:, 6:8].mean(axis=1)
    dfsup_30m = fsup_now - fsup[:, 12:14].mean(axis=1)
    dfmix_30m = fmix_now - fmix[:, 12:14].mean(axis=1)

    # --- Group C: Acid-ore balance, spatial staggered residual & in-flight backlog (7) ---
    gm = np.float32(gamma_m)
    ks = np.float32(k_sup)
    km = np.float32(k_mix)
    fa_nom = gm * (m1 + m23_eff) - ks * fsup - km * fmix
    r_aob = fa_tot - fa_nom

    aob_res_100m = r_aob.mean(axis=1)
    aob_res_60m = r_aob[:, 8:20].mean(axis=1)
    aob_res_now = r_aob[:, 18:20].mean(axis=1)

    # Spatial residence-staggered acid-ore balance arriving simultaneously at Tank 3#:
    #   Tank 1# feeds (Fa1, M1, Fsup, Fmix) from 60-100m ago (frames 0:8)
    #   Tank 2# feeds (Fa2, M2)             from 35-70m ago  (frames 6:13)
    #   Tank 3# feed  (0.81 * M3)           from 5-30m ago   (frames 14:19)
    fa1_t1 = fa1[:, 0:8].mean(axis=1)
    m1_t1 = m1[:, 0:8].mean(axis=1)
    fsup_t1 = fsup[:, 0:8].mean(axis=1)
    fmix_t1 = fmix[:, 0:8].mean(axis=1)
    fa2_t2 = fa2[:, 6:13].mean(axis=1)
    m2_t2 = m2[:, 6:13].mean(axis=1)
    m3_t3 = m3[:, 14:19].mean(axis=1)
    aob_res_staggered = (fa1_t1 + fa2_t2) - (
        gm * (m1_t1 + m2_t2 + np.float32(0.81) * m3_t3) - ks * fsup_t1 - km * fmix_t1
    )

    fa_backlog_30_vs_100 = fa_tot[:, 14:20].mean(axis=1) - fa_tot[:, 0:8].mean(axis=1)
    fa1_backlog_30_vs_100 = fa1[:, 14:20].mean(axis=1) - fa1[:, 0:8].mean(axis=1)
    aob_drift_trend = r_aob[:, 14:20].mean(axis=1) - r_aob[:, 0:6].mean(axis=1)

    # --- Group D: Dual-valve guardrails, spatial structure & hydraulic gain-scheduling (10) ---
    fa1_now = fa1[:, 19]
    fa2_now = fa2[:, 19]
    fa_tot_now = fa_tot[:, 19]
    fa1_share = fa1_now / np.maximum(fa_tot_now, np.float32(1.0))
    fa2_zero_flag = (fa2_now < np.float32(1.0)).astype(np.float32)
    m1_15m = np.maximum(m1[:, 17:20].mean(axis=1), np.float32(1.0))
    fa1_m1_margin = (fa1_now / m1_15m) - np.float32(1.90)
    fa2_split_margin = (np.float32(1.0) - fa1_share) - np.float32(0.46)
    m3_share = m3_now / np.maximum(m_tot_now, np.float32(1.0))
    fmix_off_flag = (fmix_now < np.float32(15.0)).astype(np.float32)
    q_ratio = (fa_tot_now + fsup_now + fmix_now) / np.float32(552.8)

    feats = np.stack(
        [
            ph_err, ph_over_exc, ph_under_exc, ph_out_dz18,
            dph_15m, dph_30m, dph_60m, int_ph_30m, int_ph_100m,
            m1_now, m2_now, m3_now, m_tot_now, fsup_now, fmix_now,
            dm_tot_15m, dm_tot_30m, dm_tot_60m, dm_tot_100m,
            dm23_eff_15m, dm3_15m, dm1_60m, dm23_eff_60m, dfsup_30m, dfmix_30m,
            aob_res_100m, aob_res_60m, aob_res_now, aob_res_staggered,
            fa_backlog_30_vs_100, fa1_backlog_30_vs_100, aob_drift_trend,
            fa1_now, fa2_now, fa_tot_now, fa1_share, fa2_zero_flag,
            fa1_m1_margin, fa2_split_margin, m3_share, fmix_off_flag, q_ratio,
        ],
        axis=-1,
    ).astype(np.float32)
    return feats[0] if single else feats


def compute_delayed_advantage_cv(
    obs_flat: np.ndarray,
    rewards: np.ndarray,
    episode_keys: np.ndarray,
    *,
    gamma_m: float,
    k_sup: float,
    k_mix: float,
    h_start: int = 12,
    h_end: int = 36,
    gamma: float = 0.97,
    ridge_lambda: float = 100.0,
) -> dict[str, np.ndarray | float]:
    """Zero-leakage delayed window return G_{t,[12:36]} minus leave-one-week-out Ridge V(s_t).

    Strictly consumes ONLY observable `(obs_flat, rewards, episode_keys)` — NEVER `policy_id`!
    """
    n = obs_flat.shape[0]
    g_delayed = np.zeros(n, dtype=np.float64)
    uniq_eps = np.unique(episode_keys)
    for ep in uniq_eps:
        idx = np.where(episode_keys == ep)[0]
        r_ep = rewards[idx].astype(np.float64)
        t_len = len(r_ep)
        g_ep = np.zeros(t_len, dtype=np.float64)
        for t in range(t_len):
            lo = min(t + h_start, t_len - 1)
            hi = min(t + h_end, t_len)
            if hi <= lo:
                lo = max(0, t_len - 1)
                hi = t_len
            seg = r_ep[lo:hi]
            w = gamma ** np.arange(len(seg), dtype=np.float64)
            g_ep[t] = float(np.dot(w, seg) / w.sum())
        g_delayed[idx] = g_ep

    win = obs_flat.reshape(n, 20, 8)
    x_phys = extract_delay_physics_features(win, gamma_m=gamma_m, k_sup=k_sup, k_mix=k_mix).astype(np.float64)
    v_hat = np.zeros(n, dtype=np.float64)

    if len(uniq_eps) >= 2:
        for ep in uniq_eps:
            tr = episode_keys != ep
            te = episode_keys == ep
            mu = x_phys[tr].mean(axis=0)
            sd = np.maximum(x_phys[tr].std(axis=0), 1e-3)
            xtr = np.hstack([(x_phys[tr] - mu) / sd, np.ones((int(tr.sum()), 1), dtype=np.float64)])
            xte = np.hstack([(x_phys[te] - mu) / sd, np.ones((int(te.sum()), 1), dtype=np.float64)])
            d = xtr.shape[1]
            reg_m = ridge_lambda * np.eye(d, dtype=np.float64)
            reg_m[-1, -1] = 0.0
            w = np.linalg.solve(xtr.T @ xtr + reg_m, xtr.T @ g_delayed[tr])
            v_hat[te] = xte @ w
    else:
        v_hat[:] = g_delayed.mean()

    # Also fit frozen full-train Ridge parameters strictly on this training split for leak-free Val scoring
    mu_full = x_phys.mean(axis=0)
    sd_full = np.maximum(x_phys.std(axis=0), 1e-3)
    x_full = np.hstack([(x_phys - mu_full) / sd_full, np.ones((n, 1), dtype=np.float64)])
    d_full = x_full.shape[1]
    reg_full = ridge_lambda * np.eye(d_full, dtype=np.float64)
    reg_full[-1, -1] = 0.0
    w_full = np.linalg.solve(x_full.T @ x_full + reg_full, x_full.T @ g_delayed)

    adv = g_delayed - v_hat
    ss_res = float(np.sum((g_delayed - v_hat) ** 2))
    ss_tot = float(np.sum((g_delayed - g_delayed.mean()) ** 2)) + 1e-12
    v_r2 = 1.0 - ss_res / ss_tot
    return {
        "g_delayed": g_delayed.astype(np.float32),
        "v_hat": v_hat.astype(np.float32),
        "advantage": adv.astype(np.float32),
        "v_cv_r2": float(v_r2),
        "ridge_full_mu": mu_full.astype(np.float64),
        "ridge_full_sd": sd_full.astype(np.float64),
        "ridge_full_w": w_full.astype(np.float64),
    }


def score_delayed_advantage_with_frozen_ridge(
    obs_flat: np.ndarray,
    rewards: np.ndarray,
    episode_keys: np.ndarray,
    *,
    ridge_mu: np.ndarray,
    ridge_sd: np.ndarray,
    ridge_w: np.ndarray,
    gamma_m: float,
    k_sup: float,
    k_mix: float,
    h_start: int = 12,
    h_end: int = 36,
    gamma: float = 0.97,
) -> np.ndarray:
    """Score offline-val delayed advantage Â_[12:36] using frozen Train-split Ridge V(s) (zero val fitting)."""
    n = obs_flat.shape[0]
    g_delayed = np.zeros(n, dtype=np.float64)
    for ep in np.unique(episode_keys):
        idx = np.where(episode_keys == ep)[0]
        r_ep = rewards[idx].astype(np.float64)
        t_len = len(r_ep)
        g_ep = np.zeros(t_len, dtype=np.float64)
        for t in range(t_len):
            lo = min(t + h_start, t_len - 1)
            hi = min(t + h_end, t_len)
            if hi <= lo:
                lo = max(0, t_len - 1)
                hi = t_len
            seg = r_ep[lo:hi]
            w = gamma ** np.arange(len(seg), dtype=np.float64)
            g_ep[t] = float(np.dot(w, seg) / w.sum())
        g_delayed[idx] = g_ep

    win = obs_flat.reshape(n, 20, 8)
    x_phys = extract_delay_physics_features(win, gamma_m=gamma_m, k_sup=k_sup, k_mix=k_mix).astype(np.float64)
    x_in = np.hstack([(x_phys - ridge_mu) / ridge_sd, np.ones((n, 1), dtype=np.float64)])
    v_hat = x_in @ ridge_w
    return (g_delayed - v_hat).astype(np.float32)


def run_causal_alignment_tests(
    obs: np.ndarray,
    next_obs: np.ndarray,
    actions: np.ndarray,
    step_in_episode: np.ndarray,
    *,
    gamma_m: float,
    k_sup: float,
    k_mix: float,
) -> dict[str, Any]:
    """Execute the 4 mandatory causal alignment & round-trip assertions before any BC training."""
    n = obs.shape[0]
    win = obs.reshape(n, 20, 8)
    nwin = next_obs.reshape(n, 20, 8)
    fa_cmd = action_to_fa2d_cmd(actions, FA1_BOUNDS, FA2_BOUNDS)
    fa_base = extract_causal_fa_base(obs)

    # Assertion 1: Exact temporal continuity obs[t][-1, 1:3] == next_obs[t-1][-1, 1:3]
    non_init = step_in_episode > 0
    idx_non_init = np.where(non_init)[0]
    cont_err = float(np.max(np.abs(win[idx_non_init, -1, 1:3] - nwin[idx_non_init - 1, -1, 1:3])))
    assert cont_err == 0.0, f"Assertion 1 FAILED: temporal continuity err={cont_err}"

    # Assertion 2: Zero future leakage on jump steps (|Fa_cmd[t] - Fa_cmd[t-1]| > 8 m3/h)
    cmd_jump = np.linalg.norm(fa_cmd[idx_non_init] - fa_cmd[idx_non_init - 1], axis=1)
    jump_idx = idx_non_init[cmd_jump > 8.0]
    assert len(jump_idx) >= 20, f"Too few jump steps ({len(jump_idx)}) to audit zero leakage!"
    base_to_prev_cmd = float(np.mean(np.linalg.norm(fa_base[jump_idx] - fa_cmd[jump_idx - 1], axis=1)))
    base_to_cur_cmd = float(np.mean(np.linalg.norm(fa_base[jump_idx] - fa_cmd[jump_idx], axis=1)))
    next_to_cur_cmd = float(np.mean(np.linalg.norm(nwin[jump_idx, -1, 1:3] - fa_cmd[jump_idx], axis=1)))
    assert base_to_prev_cmd < 3.5, f"Assertion 2a FAILED: obs[-1] should track Fa_cmd[t-1], got {base_to_prev_cmd:.3f}"
    assert base_to_cur_cmd > 7.5, f"Assertion 2b FAILED: obs[-1] leaked Fa_cmd[t]! dist={base_to_cur_cmd:.3f}"
    assert next_to_cur_cmd < 3.5, f"Assertion 2c FAILED: next_obs[-1] should track Fa_cmd[t], got {next_to_cur_cmd:.3f}"

    # Assertion 3: Exact round-trip reconstruction on delta targets (within non-clipped range)
    delta_true = fa_cmd - fa_base
    in_clip = np.all(np.abs(delta_true) < DELTA_CLIP_M3H - 1e-3, axis=1)
    fa_rec = reconstruct_fa_cmd(fa_base[in_clip], delta_true[in_clip], action_type="delta")
    # Apply same fa2_zero_seat to fa_cmd reference for exact comparison
    fa_ref = fa_cmd[in_clip].copy()
    fa_ref[:, 1] = np.where(fa_ref[:, 1] < FA2_ZERO_SEAT_M3H, 0.0, fa_ref[:, 1])
    rec_err = float(np.max(np.abs(fa_rec - fa_ref)))
    assert rec_err < 1e-4, f"Assertion 3 FAILED: delta round-trip max err={rec_err}"

    # Assertion 4: Batch vs single-step physics feature exact parity & finiteness
    f_batch = extract_delay_physics_features(win[:32], gamma_m=gamma_m, k_sup=k_sup, k_mix=k_mix)
    assert f_batch.shape == (32, PHYS_FEAT_DIM) and np.isfinite(f_batch).all()
    f_single = np.stack(
        [extract_delay_physics_features(win[i], gamma_m=gamma_m, k_sup=k_sup, k_mix=k_mix) for i in range(32)],
        axis=0,
    )
    feat_parity = float(np.max(np.abs(f_batch - f_single)))
    assert feat_parity < 1e-5, f"Assertion 4 FAILED: batch vs single feature err={feat_parity}"

    return {
        "pass": True,
        "n_transitions": int(n),
        "n_jump_steps_audited": int(len(jump_idx)),
        "continuity_max_abs_err": cont_err,
        "jump_base_to_prev_cmd_m3h": base_to_prev_cmd,
        "jump_base_to_cur_cmd_m3h": base_to_cur_cmd,
        "jump_next_to_cur_cmd_m3h": next_to_cur_cmd,
        "roundtrip_max_abs_err": rec_err,
        "feature_batch_single_max_err": feat_parity,
        "phys_feat_dim": PHYS_FEAT_DIM,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy inference policy (supports `raw_mlp` and `delay_tcn`, `delta` and `abs`)
# ---------------------------------------------------------------------------
def _silu_np(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(x, np.float32(-60.0), np.float32(60.0))
    return (x / (np.float32(1.0) + np.exp(-x64))).astype(np.float32)


def _layernorm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True, dtype=np.float32)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True, dtype=np.float32)
    return (((x - mean) / np.sqrt(var + np.float32(eps))) * w + b).astype(np.float32)


def _causal_conv1d_np(x_bct: np.ndarray, w_oik: np.ndarray, b_o: np.ndarray, dilation: int) -> np.ndarray:
    """Exact NumPy equivalent of left-padded causal `torch.nn.functional.conv1d`."""
    bsz, _in_c, t_len = x_bct.shape
    out_c, _in_c2, k_sz = w_oik.shape
    pad = (k_sz - 1) * dilation
    x_pad = np.pad(x_bct, ((0, 0), (0, 0), (pad, 0)), mode="constant").astype(np.float32)
    out = np.broadcast_to(b_o[None, :, None], (bsz, out_c, t_len)).copy().astype(np.float32)
    for k in range(k_sz):
        sl = x_pad[:, :, k * dilation : k * dilation + t_len]
        # (out_c, in_c) @ (bsz, in_c, t_len) -> (bsz, out_c, t_len)
        out += np.einsum("oi,bit->bot", w_oik[:, :, k], sl, optimize=True).astype(np.float32)
    return out


class BCNumpyPolicy:
    """Standalone zero-PyTorch inference wrapper for V2.2 BC experiments (`raw_mlp` & `delay_tcn`)."""

    def __init__(self, payload: dict[str, Any]):
        self.name: str = str(payload["name"])
        self.arch: str = str(payload["arch"])
        self.action_type: str = str(payload["action_type"])
        self.gamma_m: float = float(payload["gamma_m"])
        self.k_sup: float = float(payload["k_sup"])
        self.k_mix: float = float(payload["k_mix"])
        self.delta_clip_m3h: float = float(payload.get("delta_clip_m3h", DELTA_CLIP_M3H))

        self.win_mean: np.ndarray = np.asarray(payload["win_mean"], dtype=np.float32)  # (8,)
        self.win_std: np.ndarray = np.asarray(payload["win_std"], dtype=np.float32)    # (8,)
        self.obs_mean: np.ndarray = np.asarray(payload["obs_mean"], dtype=np.float32)  # (160,)
        self.obs_std: np.ndarray = np.asarray(payload["obs_std"], dtype=np.float32)    # (160,)
        self.phys_mean: np.ndarray = np.asarray(payload["phys_mean"], dtype=np.float32)  # (42,)
        self.phys_std: np.ndarray = np.asarray(payload["phys_std"], dtype=np.float32)    # (42,)
        self.tgt_mean: np.ndarray = np.asarray(payload["tgt_mean"], dtype=np.float32)  # (2,)
        self.tgt_std: np.ndarray = np.asarray(payload["tgt_std"], dtype=np.float32)    # (2,)
        self.weights: dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.float32) for k, v in payload["weights"].items()
        }

    def save_npz(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        flat: dict[str, Any] = {
            "__name": np.array(self.name),
            "__arch": np.array(self.arch),
            "__action_type": np.array(self.action_type),
            "__gamma_m": np.array(self.gamma_m, dtype=np.float64),
            "__k_sup": np.array(self.k_sup, dtype=np.float64),
            "__k_mix": np.array(self.k_mix, dtype=np.float64),
            "__delta_clip_m3h": np.array(self.delta_clip_m3h, dtype=np.float32),
            "__win_mean": self.win_mean,
            "__win_std": self.win_std,
            "__obs_mean": self.obs_mean,
            "__obs_std": self.obs_std,
            "__phys_mean": self.phys_mean,
            "__phys_std": self.phys_std,
            "__tgt_mean": self.tgt_mean,
            "__tgt_std": self.tgt_std,
        }
        for k, v in self.weights.items():
            flat[f"w__{k}"] = v
        tmp = p.with_name(p.stem + "_tmp.npz")
        np.savez(tmp, **flat)
        tmp.replace(p)
        return p

    @classmethod
    def load_npz(cls, path: str | Path) -> "BCNumpyPolicy":
        with np.load(path, allow_pickle=False) as z:
            weights = {k[3:]: z[k] for k in z.files if k.startswith("w__")}
            payload = {
                "name": str(z["__name"].item()),
                "arch": str(z["__arch"].item()),
                "action_type": str(z["__action_type"].item()),
                "gamma_m": float(z["__gamma_m"].item()),
                "k_sup": float(z["__k_sup"].item()),
                "k_mix": float(z["__k_mix"].item()),
                "delta_clip_m3h": float(z["__delta_clip_m3h"].item()),
                "win_mean": z["__win_mean"],
                "win_std": z["__win_std"],
                "obs_mean": z["__obs_mean"],
                "obs_std": z["__obs_std"],
                "phys_mean": z["__phys_mean"],
                "phys_std": z["__phys_std"],
                "tgt_mean": z["__tgt_mean"],
                "tgt_std": z["__tgt_std"],
                "weights": weights,
            }
        return cls(payload)

    def predict_raw_target_batch(self, obs_flat_batch: np.ndarray) -> np.ndarray:
        """Predict physical target (`delta` in m3/h or `abs` in m3/h) for `(B, 160)`."""
        arr = np.asarray(obs_flat_batch, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        w = self.weights

        if self.arch == "raw_mlp":
            x = ((arr - self.obs_mean) / self.obs_std).astype(np.float32)
            h = _silu_np(_layernorm_np(x @ w["fc1.weight"].T + w["fc1.bias"], w["ln1.weight"], w["ln1.bias"]))
            h = _silu_np(_layernorm_np(h @ w["fc2.weight"].T + w["fc2.bias"], w["ln2.weight"], w["ln2.bias"]))
            y_norm = (h @ w["out.weight"].T + w["out.bias"]).astype(np.float32)
        elif self.arch == "delay_tcn":
            win = arr.reshape(arr.shape[0], 20, 8)
            # Branch 1: Causal 1D-CNN on standardized (B, 8, 20)
            win_norm = ((win - self.win_mean[None, None, :]) / self.win_std[None, None, :]).astype(np.float32)
            x_bct = np.transpose(win_norm, (0, 2, 1))
            c1 = _silu_np(_causal_conv1d_np(x_bct, w["conv1.weight"], w["conv1.bias"], dilation=1))
            c2 = _silu_np(_causal_conv1d_np(c1, w["conv2.weight"], w["conv2.bias"], dilation=3))
            tcn_emb = np.concatenate(
                [c2[:, :, -1], c2[:, :, 14:20].mean(axis=-1), c2.mean(axis=-1)],
                axis=-1,
            ).astype(np.float32)

            # Branch 2: 42D Causal Delay + Staggered Physics Front-End
            phys = extract_delay_physics_features(
                win, gamma_m=self.gamma_m, k_sup=self.k_sup, k_mix=self.k_mix
            )
            phys_norm = ((phys - self.phys_mean) / self.phys_std).astype(np.float32)
            p_emb = _silu_np(
                _layernorm_np(
                    phys_norm @ w["phys_proj.weight"].T + w["phys_proj.bias"],
                    w["phys_ln.weight"],
                    w["phys_ln.bias"],
                )
            )

            # Fusion Residual MLP + Direct Linear Physics Skip
            z = np.concatenate([tcn_emb, p_emb], axis=-1).astype(np.float32)
            h1 = _silu_np(_layernorm_np(z @ w["mlp1.weight"].T + w["mlp1.bias"], w["mln1.weight"], w["mln1.bias"]))
            h2 = _silu_np(_layernorm_np(h1 @ w["mlp2.weight"].T + w["mlp2.bias"], w["mln2.weight"], w["mln2.bias"]))
            h_res = (h1 + h2).astype(np.float32)
            y_mlp = (h_res @ w["head.weight"].T + w["head.bias"]).astype(np.float32)
            y_skip = (phys_norm @ w["phys_skip.weight"].T + w["phys_skip.bias"]).astype(np.float32)
            y_norm = (y_mlp + y_skip).astype(np.float32)
        else:
            raise ValueError(f"Unknown arch: {self.arch}")

        return (y_norm * self.tgt_std + self.tgt_mean).astype(np.float32)

    def act_fa_cmd_batch(self, obs_flat_batch: np.ndarray) -> np.ndarray:
        """Predict final physical `(Fa1_cmd, Fa2_cmd)` in m3/h."""
        arr = np.asarray(obs_flat_batch, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        pred_phys = self.predict_raw_target_batch(arr)
        fa_base = extract_causal_fa_base(arr)
        cmd = reconstruct_fa_cmd(
            fa_base,
            pred_phys,
            action_type=self.action_type,
            delta_clip_m3h=self.delta_clip_m3h,
        )
        return cmd[0] if single else cmd


def compute_valve_texture_metrics(fa1_5m: np.ndarray, fa2_5m: np.ndarray) -> dict[str, float]:
    """Compute single-valve reversal, spike (>8 m3/h) and anti-phase fighting metrics over 120h."""
    d1 = np.diff(np.asarray(fa1_5m, dtype=np.float64))
    d2 = np.diff(np.asarray(fa2_5m, dtype=np.float64))
    rev1 = float(np.mean((d1[:-1] * d1[1:] < 0.0) & (np.abs(d1[:-1]) > 2.0) & (np.abs(d1[1:]) > 2.0)) * 100.0)
    rev2 = float(np.mean((d2[:-1] * d2[1:] < 0.0) & (np.abs(d2[:-1]) > 2.0) & (np.abs(d2[1:]) > 2.0)) * 100.0)
    spk8_1 = float(np.sum(np.abs(d1) > 8.0))
    spk8_2 = float(np.sum(np.abs(d2) > 8.0))
    anti = float(np.mean((d1 * d2 < 0.0) & (np.abs(d1) > 1.5) & (np.abs(d2) > 1.5)) * 100.0)
    return {
        "Rev2_Fa1_pct": rev1,
        "Rev2_Fa2_pct": rev2,
        "Spk8_Fa1_cnt": spk8_1,
        "Spk8_Fa2_cnt": spk8_2,
        "AntiPhase_pct": anti,
    }


def eval_bc_numpy_episode_worker(
    payload: tuple[str, int, bool],
) -> dict[str, Any]:
    """Zero-PyTorch subprocess worker: evaluates one 120h closed-loop episode for `BCNumpyPolicy`."""
    import sys
    assert "torch" not in sys.modules, "Guardrail violation: closed-loop worker must NEVER import torch!"

    npz_path, eval_seed, return_trace = payload
    policy = BCNumpyPolicy.load_npz(npz_path)
    cfg = make_v22_2d_config()
    cfg.disturbance.scenario = "S3_multi_ou_drift"
    env = MultiRateLeachEnv(cfg)
    obs, _ = env.reset(seed=int(eval_seed))

    pc = cfg.plant
    cmd_deltas: list[float] = []
    fa1_seq: list[float] = []
    fa2_seq: list[float] = []
    obs_ret = 0.0

    while True:
        fa_cmd = policy.act_fa_cmd_batch(obs["flat"])
        fa1_seq.append(float(fa_cmd[0]))
        fa2_seq.append(float(fa_cmd[1]))
        obs, r_k, term, trunc, s_info = env.step(fa_cmd)
        obs_ret += float(r_k)
        cmd_deltas.append(float(s_info["cmd_delta_m3h"]))
        if term or trunc:
            break

    diag = env.get_diagnostics()
    metrics = evaluate_5min_episode_metrics(
        diag,
        obs_ret,
        cmd_deltas,
        fa_min_m3h=pc.fa_min_m3h,
        fa_max_m3h=pc.fa_max_m3h,
        fa1_bounds_m3h=pc.fa1_bounds_m3h,
        fa2_bounds_m3h=pc.fa2_bounds_m3h,
    )
    tex = compute_valve_texture_metrics(np.array(fa1_seq), np.array(fa2_seq))
    out: dict[str, Any] = {
        "policy": policy.name,
        "scenario": "S3_multi_ou_drift",
        "seed": int(eval_seed),
        **metrics,
        **tex,
    }
    if return_trace:
        out["diagnostics"] = diag
    return out


def collect_clean_good_episode_worker(seed: int) -> dict[str, Any]:
    """Zero-PyTorch subprocess worker: collects 1 clean 120h episode of deterministic `GoodSpatialFF_5m`."""
    import sys
    assert "torch" not in sys.modules, "Guardrail violation: collection worker must NEVER import torch!"

    cfg = make_v22_2d_config()
    cfg.disturbance.scenario = "S3_multi_ou_drift"
    env = MultiRateLeachEnv(cfg)
    obs, r_info = env.reset(seed=int(seed))

    ctrl = GoodSpatialFF2DController(cfg, crew_bias_m3h=58.4, k_m3_bias=-1.95, ff_scale=1.0)
    ctrl.reset(seed=int(seed) * 31 + 17)
    ctrl.bumpless_init(
        r_info["fa2d_cmd0"],
        r_info["obs_1min"],
        r_info.get("warmup_obs_1min_seq"),
        dt_min_ref=cfg.multi_rate.decision_minutes,
    )

    n_steps = cfg.multi_rate.episode_steps
    obs_arr = np.zeros((n_steps, 160), dtype=np.float32)
    next_obs_arr = np.zeros((n_steps, 160), dtype=np.float32)
    act_arr = np.zeros((n_steps, 2), dtype=np.float32)
    rew_arr = np.zeros((n_steps,), dtype=np.float32)
    step_arr = np.arange(n_steps, dtype=np.int16)
    seed_arr = np.full((n_steps,), int(seed), dtype=np.int32)
    reg_arr = np.zeros((n_steps,), dtype=np.int8)

    obs_1min = r_info["obs_1min"]
    pc = cfg.plant
    cmd_deltas: list[float] = []
    obs_ret = 0.0

    for k in range(n_steps):
        obs_arr[k] = obs["flat"]
        fa_cmd = ctrl.decide(obs_1min, dt_min=cfg.multi_rate.decision_minutes)
        a_norm = fa2d_cmd_to_action(fa_cmd, pc.fa1_bounds_m3h, pc.fa2_bounds_m3h)
        act_arr[k] = a_norm
        next_obs, r_k, term, trunc, s_info = env.step(fa_cmd)
        for o1 in s_info["obs_1min_seq"]:
            ctrl.observe_minute(o1)
        obs_1min = s_info["obs_1min"]
        next_obs_arr[k] = next_obs["flat"]
        rew_arr[k] = float(r_k)
        obs_ret += float(r_k)
        cmd_deltas.append(float(s_info["cmd_delta_m3h"]))
        reg_arr[k] = int(env._eval_diagnostics[-1].get("regime_id", 1))
        obs = next_obs
        if term or trunc:
            break

    diag = env.get_diagnostics()
    metrics = evaluate_5min_episode_metrics(
        diag,
        obs_ret,
        cmd_deltas,
        fa_min_m3h=pc.fa_min_m3h,
        fa_max_m3h=pc.fa_max_m3h,
        fa1_bounds_m3h=pc.fa1_bounds_m3h,
        fa2_bounds_m3h=pc.fa2_bounds_m3h,
    )
    return {
        "seed": int(seed),
        "observations": obs_arr,
        "next_observations": next_obs_arr,
        "actions": act_arr,
        "rewards": rew_arr,
        "step_in_episode": step_arr,
        "collect_seed": seed_arr,
        "regime_id": reg_arr,
        "policy_id": np.full((n_steps,), 2, dtype=np.int8),
        "oob_pct": float(metrics["OOB_pct"]),
        "avg_step_ret": float(metrics["Avg_Step_Return"]),
    }
