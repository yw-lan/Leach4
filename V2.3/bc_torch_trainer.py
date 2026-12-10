"""PyTorch GPU Behavior Cloning trainer for V2.2-2D with exact pure-NumPy export & parity verification.

Supports all switches from the approved BC plan (`v22_bc_training_plan.md`):
  - `arch`: `"delay_tcn"` (Causal 1D-CNN + 42D Delay/Staggered Physics Front-End + Linear Skip) or `"raw_mlp"`
  - `action_type`: `"delta"` (independent ΔFa normalization) or `"abs"`
  - `loss_type`: `"huber"` (Smooth-L1, delta=1.5) or `"mse"`
  - `active_weight`: 1.0 or 2.0 on active steps (`max(|ΔFa1|, |ΔFa2|) > 1.5 m3/h`)
  - `filter_mode`: `"none"`, `"top_adv_35"`, or `"awbc_adv"` (strictly zero `policy_id` leakage!)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bc_features import (
    ACTIVE_STEP_THR_M3H,
    DELTA_CLIP_M3H,
    FA1_BOUNDS,
    FA2_BOUNDS,
    HOLD_STEP_THR_M3H,
    PHYS_FEAT_DIM,
    BCNumpyPolicy,
    extract_causal_fa_base,
    extract_delay_physics_features,
    reconstruct_fa_cmd,
)
from multi_rate_env import action_to_fa2d_cmd


@dataclass
class BCTrainConfig:
    name: str
    arch: str = "delay_tcn"          # "delay_tcn" | "raw_mlp"
    action_type: str = "delta"       # "delta" | "abs"
    loss_type: str = "huber"         # "huber" | "mse"
    huber_delta: float = 1.5
    active_weight: float = 1.0
    filter_mode: str = "none"        # "none" | "top_adv_35" | "awbc_adv"
    awbc_beta: float = 1.5
    awbc_w_min: float = 0.15
    awbc_w_max: float = 8.0
    fa_input_noise_fa1: float = 0.6
    fa_input_noise_fa2: float = 0.4
    fa_noise_last_frames: int = 3
    dropout: float = 0.05
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    epochs: int = 100
    min_epoch: int = 1
    match_val_weights: bool = False  # If True, early-stop on same filtered/weighted distribution as training
    seed: int = 42
    delta_clip_m3h: float = DELTA_CLIP_M3H


def extract_delay_physics_features_torch(
    win: torch.Tensor,
    *,
    gamma_m: float,
    k_sup: float,
    k_mix: float,
) -> torch.Tensor:
    """Bit-for-bit PyTorch equivalent of `bc_features.extract_delay_physics_features` on `(B, 20, 8)`."""
    ph = win[:, :, 0]
    fa1 = win[:, :, 1]
    fa2 = win[:, :, 2]
    m1 = win[:, :, 3]
    m2 = win[:, :, 4]
    m3 = win[:, :, 5]
    fsup = win[:, :, 6]
    fmix = win[:, :, 7]

    fa_tot = fa1 + fa2
    m_tot = m1 + m2 + m3
    m23_eff = m2 + 0.81 * m3

    # Group A (9)
    ph_now = ph[:, 19]
    ph_err = ph_now - 3.25
    ph_over_exc = torch.clamp(3.00 - ph_now, min=0.0)
    ph_under_exc = torch.clamp(ph_now - 3.50, min=0.0)
    ph_out_dz18 = torch.sign(ph_err) * torch.clamp(torch.abs(ph_err) - 0.18, min=0.0)

    ph_18_20 = ph[:, 18:20].mean(dim=1)
    dph_15m = (ph_18_20 - ph[:, 15:17].mean(dim=1)) / 15.0
    dph_30m = (ph_18_20 - ph[:, 12:14].mean(dim=1)) / 30.0
    dph_60m = (ph_18_20 - ph[:, 6:8].mean(dim=1)) / 60.0
    int_ph_30m = ph[:, 14:20].mean(dim=1) - 3.25
    int_ph_100m = ph.mean(dim=1) - 3.25

    # Group B (16)
    m1_now = m1[:, 18:20].mean(dim=1)
    m2_now = m2[:, 18:20].mean(dim=1)
    m3_now = m3[:, 18:20].mean(dim=1)
    m_tot_now = m_tot[:, 18:20].mean(dim=1)
    fsup_now = fsup[:, 18:20].mean(dim=1)
    fmix_now = fmix[:, 18:20].mean(dim=1)

    dm_tot_15m = m_tot_now - m_tot[:, 15:17].mean(dim=1)
    dm_tot_30m = m_tot_now - m_tot[:, 12:14].mean(dim=1)
    dm_tot_60m = m_tot_now - m_tot[:, 6:8].mean(dim=1)
    dm_tot_100m = m_tot_now - m_tot[:, 0:2].mean(dim=1)

    m23_now = m23_eff[:, 18:20].mean(dim=1)
    dm23_eff_15m = m23_now - m23_eff[:, 15:17].mean(dim=1)
    dm3_15m = m3_now - m3[:, 15:17].mean(dim=1)
    dm1_60m = m1_now - m1[:, 6:8].mean(dim=1)
    dm23_eff_60m = m23_now - m23_eff[:, 6:8].mean(dim=1)
    dfsup_30m = fsup_now - fsup[:, 12:14].mean(dim=1)
    dfmix_30m = fmix_now - fmix[:, 12:14].mean(dim=1)

    # Group C (7)
    fa_nom = gamma_m * (m1 + m23_eff) - k_sup * fsup - k_mix * fmix
    r_aob = fa_tot - fa_nom

    aob_res_100m = r_aob.mean(dim=1)
    aob_res_60m = r_aob[:, 8:20].mean(dim=1)
    aob_res_now = r_aob[:, 18:20].mean(dim=1)

    fa1_t1 = fa1[:, 0:8].mean(dim=1)
    m1_t1 = m1[:, 0:8].mean(dim=1)
    fsup_t1 = fsup[:, 0:8].mean(dim=1)
    fmix_t1 = fmix[:, 0:8].mean(dim=1)
    fa2_t2 = fa2[:, 6:13].mean(dim=1)
    m2_t2 = m2[:, 6:13].mean(dim=1)
    m3_t3 = m3[:, 14:19].mean(dim=1)
    aob_res_staggered = (fa1_t1 + fa2_t2) - (
        gamma_m * (m1_t1 + m2_t2 + 0.81 * m3_t3) - k_sup * fsup_t1 - k_mix * fmix_t1
    )

    fa_backlog_30_vs_100 = fa_tot[:, 14:20].mean(dim=1) - fa_tot[:, 0:8].mean(dim=1)
    fa1_backlog_30_vs_100 = fa1[:, 14:20].mean(dim=1) - fa1[:, 0:8].mean(dim=1)
    aob_drift_trend = r_aob[:, 14:20].mean(dim=1) - r_aob[:, 0:6].mean(dim=1)

    # Group D (10)
    fa1_now = fa1[:, 19]
    fa2_now = fa2[:, 19]
    fa_tot_now = fa_tot[:, 19]
    fa1_share = fa1_now / torch.clamp(fa_tot_now, min=1.0)
    fa2_zero_flag = (fa2_now < 1.0).to(win.dtype)
    m1_15m = torch.clamp(m1[:, 17:20].mean(dim=1), min=1.0)
    fa1_m1_margin = (fa1_now / m1_15m) - 1.90
    fa2_split_margin = (1.0 - fa1_share) - 0.46
    m3_share = m3_now / torch.clamp(m_tot_now, min=1.0)
    fmix_off_flag = (fmix_now < 15.0).to(win.dtype)
    q_ratio = (fa_tot_now + fsup_now + fmix_now) / 552.8

    return torch.stack(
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
        dim=-1,
    )


class RawMLPNet(nn.Module):
    def __init__(self, obs_dim: int = 160, hidden: int = 256, dropout: float = 0.05):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 2)

    def forward(self, obs_norm: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.silu(self.ln1(self.fc1(obs_norm))))
        h = self.drop(F.silu(self.ln2(self.fc2(h))))
        return self.out(h)


class DelayTCNNet(nn.Module):
    """Causal multi-scale 1D-CNN + 42D Delay/Staggered Physics Front-End + Linear Physics Skip."""

    def __init__(self, phys_dim: int = PHYS_FEAT_DIM, dropout: float = 0.05):
        super().__init__()
        self.conv1 = nn.Conv1d(8, 24, kernel_size=3, dilation=1, padding=0)
        self.conv2 = nn.Conv1d(24, 16, kernel_size=3, dilation=3, padding=0)
        self.phys_proj = nn.Linear(phys_dim, 64)
        self.phys_ln = nn.LayerNorm(64)
        self.mlp1 = nn.Linear(16 * 3 + 64, 128)
        self.mln1 = nn.LayerNorm(128)
        self.mlp2 = nn.Linear(128, 128)
        self.mln2 = nn.LayerNorm(128)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(128, 2)
        self.phys_skip = nn.Linear(phys_dim, 2)
        # Small init on MLP head & skip bias keeps early epochs well-conditioned
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.phys_skip.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.phys_skip.bias)

    def forward(self, win_norm_bct: torch.Tensor, phys_norm: torch.Tensor) -> torch.Tensor:
        # Causal left padding: pad = (kernel_size - 1) * dilation
        c1 = F.silu(self.conv1(F.pad(win_norm_bct, (2, 0))))
        c2 = F.silu(self.conv2(F.pad(c1, (6, 0))))
        tcn_emb = torch.cat([c2[:, :, -1], c2[:, :, 14:20].mean(dim=-1), c2.mean(dim=-1)], dim=-1)

        p_emb = F.silu(self.phys_ln(self.phys_proj(phys_norm)))
        z = torch.cat([tcn_emb, p_emb], dim=-1)
        h1 = self.drop(F.silu(self.mln1(self.mlp1(z))))
        h2 = self.drop(F.silu(self.mln2(self.mlp2(h1))))
        h_res = h1 + h2
        return self.head(h_res) + self.phys_skip(phys_norm)


def compute_offline_anti_zero_metrics(
    obs_val: np.ndarray,
    fa_cmd_true: np.ndarray,
    fa_cmd_pred: np.ndarray,
) -> dict[str, float]:
    """Evaluate offline open-loop predictions explicitly against the `ΔFa ≡ 0` lazy baseline."""
    fa_base = extract_causal_fa_base(obs_val)
    d_true = fa_cmd_true - fa_base
    d_pred = fa_cmd_pred - fa_base

    # Overall ΔFa MAE, RMSE, R^2 vs Zero-Baseline (ΔFa ≡ 0)
    mae_fa1 = float(np.mean(np.abs(d_pred[:, 0] - d_true[:, 0])))
    mae_fa2 = float(np.mean(np.abs(d_pred[:, 1] - d_true[:, 1])))
    zero_mae_fa1 = float(np.mean(np.abs(d_true[:, 0])))
    zero_mae_fa2 = float(np.mean(np.abs(d_true[:, 1])))

    rmse_fa1 = float(np.sqrt(np.mean((d_pred[:, 0] - d_true[:, 0]) ** 2)))
    rmse_fa2 = float(np.sqrt(np.mean((d_pred[:, 1] - d_true[:, 1]) ** 2)))
    zero_rmse_fa1 = float(np.sqrt(np.mean(d_true[:, 0] ** 2)))
    zero_rmse_fa2 = float(np.sqrt(np.mean(d_true[:, 1] ** 2)))

    r2_fa1 = float(1.0 - np.sum((d_pred[:, 0] - d_true[:, 0]) ** 2) / (np.sum((d_true[:, 0] - d_true[:, 0].mean()) ** 2) + 1e-12))
    r2_fa2 = float(1.0 - np.sum((d_pred[:, 1] - d_true[:, 1]) ** 2) / (np.sum((d_true[:, 1] - d_true[:, 1].mean()) ** 2) + 1e-12))
    r2_tot = float(
        1.0
        - np.sum(((d_pred[:, 0] + d_pred[:, 1]) - (d_true[:, 0] + d_true[:, 1])) ** 2)
        / (np.sum(((d_true[:, 0] + d_true[:, 1]) - (d_true[:, 0] + d_true[:, 1]).mean()) ** 2) + 1e-12)
    )

    # Active-step subset (|ΔFa_true| > 1.5 m3/h): Direction Accuracy & Magnitude Ratio
    act1 = np.abs(d_true[:, 0]) > ACTIVE_STEP_THR_M3H
    act2 = np.abs(d_true[:, 1]) > ACTIVE_STEP_THR_M3H
    act_tot = np.abs(d_true[:, 0] + d_true[:, 1]) > ACTIVE_STEP_THR_M3H

    def _dir_and_mag(y_t: np.ndarray, y_p: np.ndarray, m: np.ndarray) -> tuple[float, float]:
        if int(m.sum()) == 0:
            return float("nan"), float("nan")
        dir_acc = float(np.mean(np.sign(y_p[m]) == np.sign(y_t[m])) * 100.0)
        mag_ratio = float(np.mean(np.abs(y_p[m])) / (np.mean(np.abs(y_t[m])) + 1e-9))
        return dir_acc, mag_ratio

    dir1, mag1 = _dir_and_mag(d_true[:, 0], d_pred[:, 0], act1)
    dir2, mag2 = _dir_and_mag(d_true[:, 1], d_pred[:, 1], act2)
    dir_tot, mag_tot = _dir_and_mag(d_true[:, 0] + d_true[:, 1], d_pred[:, 0] + d_pred[:, 1], act_tot)

    # Hold-step false-move rate (|ΔFa_true| < 0.8 but |ΔFa_pred| > 1.5)
    hold1 = np.abs(d_true[:, 0]) < HOLD_STEP_THR_M3H
    hold2 = np.abs(d_true[:, 1]) < HOLD_STEP_THR_M3H
    fm1 = float(np.mean(np.abs(d_pred[hold1, 0]) > ACTIVE_STEP_THR_M3H) * 100.0) if hold1.any() else 0.0
    fm2 = float(np.mean(np.abs(d_pred[hold2, 1]) > ACTIVE_STEP_THR_M3H) * 100.0) if hold2.any() else 0.0

    # Absolute command MAE for full visibility
    abs_mae_fa1 = float(np.mean(np.abs(fa_cmd_pred[:, 0] - fa_cmd_true[:, 0])))
    abs_mae_fa2 = float(np.mean(np.abs(fa_cmd_pred[:, 1] - fa_cmd_true[:, 1])))

    return {
        "dFa_MAE_Fa1": mae_fa1,
        "dFa_MAE_Fa2": mae_fa2,
        "Zero_MAE_Fa1": zero_mae_fa1,
        "Zero_MAE_Fa2": zero_mae_fa2,
        "MAE_Gain_vs_Zero_pct": float(
            100.0 * (1.0 - (mae_fa1 + mae_fa2) / (zero_mae_fa1 + zero_mae_fa2 + 1e-9))
        ),
        "dFa_RMSE_Fa1": rmse_fa1,
        "dFa_RMSE_Fa2": rmse_fa2,
        "Zero_RMSE_Fa1": zero_rmse_fa1,
        "Zero_RMSE_Fa2": zero_rmse_fa2,
        "dFa_R2_Fa1": r2_fa1,
        "dFa_R2_Fa2": r2_fa2,
        "dFa_R2_Tot": r2_tot,
        "Active_DirAcc_Fa1_pct": dir1,
        "Active_DirAcc_Fa2_pct": dir2,
        "Active_DirAcc_Tot_pct": dir_tot,
        "Active_MagRatio_Fa1": mag1,
        "Active_MagRatio_Fa2": mag2,
        "Active_MagRatio_Tot": mag_tot,
        "Hold_FalseMove_Fa1_pct": fm1,
        "Hold_FalseMove_Fa2_pct": fm2,
        "Abs_MAE_Fa1": abs_mae_fa1,
        "Abs_MAE_Fa2": abs_mae_fa2,
    }


def _export_state_dict_numpy(model: nn.Module) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}


def train_bc_model(
    cfg: BCTrainConfig,
    *,
    obs_train: np.ndarray,
    act_train: np.ndarray,
    obs_val: np.ndarray,
    act_val: np.ndarray,
    gamma_m: float,
    k_sup: float,
    k_mix: float,
    sample_advantage_train: np.ndarray | None = None,
    sample_advantage_val: np.ndarray | None = None,
    save_npz_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train a single BC configuration on CUDA/CPU, export pure-NumPy policy, and verify exact parity.

    STRICT ZERO-LEAKAGE: this function NEVER receives `policy_id` or privileged plant states.
    """
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_tr = obs_train.shape[0]
    n_va = obs_val.shape[0]
    win_tr_np = obs_train.reshape(n_tr, 20, 8).astype(np.float32)
    win_va_np = obs_val.reshape(n_va, 20, 8).astype(np.float32)

    fa_cmd_tr = action_to_fa2d_cmd(act_train, FA1_BOUNDS, FA2_BOUNDS).astype(np.float32)
    fa_cmd_va = action_to_fa2d_cmd(act_val, FA1_BOUNDS, FA2_BOUNDS).astype(np.float32)
    fa_base_tr = extract_causal_fa_base(obs_train)
    fa_base_va = extract_causal_fa_base(obs_val)
    delta_tr = (fa_cmd_tr - fa_base_tr).astype(np.float32)
    delta_va = (fa_cmd_va - fa_base_va).astype(np.float32)

    # Zero-leakage filtering / advantage weighting (strictly from `sample_advantage_train`)
    keep_mask = np.ones(n_tr, dtype=bool)
    adv_weights = np.ones(n_tr, dtype=np.float32)
    val_keep_mask = np.ones(n_va, dtype=bool)
    val_adv_weights = np.ones(n_va, dtype=np.float32)

    if cfg.filter_mode == "top_adv_35":
        if sample_advantage_train is None:
            raise ValueError("filter_mode='top_adv_35' requires sample_advantage_train.")
        thr = float(np.quantile(sample_advantage_train, 0.65))
        keep_mask = sample_advantage_train >= thr
        if cfg.match_val_weights and sample_advantage_val is not None:
            val_keep_mask = sample_advantage_val >= thr
            if int(val_keep_mask.sum()) < 32:
                val_keep_mask = sample_advantage_val >= float(np.quantile(sample_advantage_val, 0.65))
    elif cfg.filter_mode == "awbc_adv":
        if sample_advantage_train is None:
            raise ValueError("filter_mode='awbc_adv' requires sample_advantage_train.")
        a_mean = float(np.mean(sample_advantage_train))
        a_std = float(np.std(sample_advantage_train)) + 1e-8
        a_z = (sample_advantage_train - a_mean) / a_std
        raw_w = np.exp(cfg.awbc_beta * np.clip(a_z, -4.0, 4.0))
        adv_weights = np.clip(raw_w, cfg.awbc_w_min, cfg.awbc_w_max).astype(np.float32)
        if cfg.match_val_weights and sample_advantage_val is not None:
            va_z = (sample_advantage_val - a_mean) / a_std
            val_adv_weights = np.clip(
                np.exp(cfg.awbc_beta * np.clip(va_z, -4.0, 4.0)), cfg.awbc_w_min, cfg.awbc_w_max
            ).astype(np.float32)
    elif cfg.filter_mode != "none":
        raise ValueError(f"Unknown filter_mode: {cfg.filter_mode}")

    # Active-step weighting (strictly observable from ΔFa_true magnitude)
    is_active_tr = np.maximum(np.abs(delta_tr[:, 0]), np.abs(delta_tr[:, 1])) > ACTIVE_STEP_THR_M3H
    act_weights = np.where(is_active_tr, np.float32(cfg.active_weight), np.float32(1.0)).astype(np.float32)
    total_weights_full = (adv_weights * act_weights).astype(np.float32)

    if cfg.match_val_weights:
        is_active_va = np.maximum(np.abs(delta_va[:, 0]), np.abs(delta_va[:, 1])) > ACTIVE_STEP_THR_M3H
        val_act_weights = np.where(is_active_va, np.float32(cfg.active_weight), np.float32(1.0)).astype(np.float32)
        val_eval_weights = (val_adv_weights * val_act_weights * val_keep_mask.astype(np.float32)).astype(np.float32)
    else:
        val_eval_weights = np.ones(n_va, dtype=np.float32)

    # Feature normalizers fit strictly on Train-8 (zero Val-2 leakage!)
    obs_mean = obs_train.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(obs_train.std(axis=0), np.float32(1e-3)).astype(np.float32)
    win_mean = win_tr_np.mean(axis=(0, 1)).astype(np.float32)
    win_std = np.maximum(win_tr_np.std(axis=(0, 1)), np.float32(1e-3)).astype(np.float32)
    phys_tr_np = extract_delay_physics_features(win_tr_np, gamma_m=gamma_m, k_sup=k_sup, k_mix=k_mix)
    phys_mean = phys_tr_np.mean(axis=0).astype(np.float32)
    phys_std = np.maximum(phys_tr_np.std(axis=0), np.float32(1e-3)).astype(np.float32)

    # Verify exact PyTorch vs NumPy physics feature parity on first 64 training rows
    with torch.no_grad():
        p_t_chk = extract_delay_physics_features_torch(
            torch.from_numpy(win_tr_np[:64]), gamma_m=gamma_m, k_sup=k_sup, k_mix=k_mix
        ).numpy()
        feat_torch_np_err = float(np.max(np.abs(p_t_chk - phys_tr_np[:64])))
        assert feat_torch_np_err < 1e-4, f"Torch vs NumPy physics feature mismatch: {feat_torch_np_err}"

    # Target selection & INDEPENDENT normalization
    if cfg.action_type == "delta":
        tgt_tr_all = delta_tr
        tgt_va_all = delta_va
        tgt_tr_kept = tgt_tr_all[keep_mask]
        tgt_mean = tgt_tr_kept.mean(axis=0).astype(np.float32)
        tgt_std = np.maximum(tgt_tr_kept.std(axis=0), np.float32(1.0)).astype(np.float32)
    elif cfg.action_type == "abs":
        tgt_tr_all = fa_cmd_tr
        tgt_va_all = fa_cmd_va
        tgt_tr_kept = tgt_tr_all[keep_mask]
        tgt_mean = tgt_tr_kept.mean(axis=0).astype(np.float32)
        tgt_std = np.maximum(tgt_tr_kept.std(axis=0), np.float32(1.0)).astype(np.float32)
    else:
        raise ValueError(f"Unknown action_type: {cfg.action_type}")

    # Slice kept training samples
    win_tr_t = torch.from_numpy(win_tr_np[keep_mask]).to(device)
    y_tr_norm_t = torch.from_numpy(((tgt_tr_kept - tgt_mean) / tgt_std).astype(np.float32)).to(device)
    w_tr_t = torch.from_numpy(total_weights_full[keep_mask]).to(device)

    win_va_t = torch.from_numpy(win_va_np).to(device)
    y_va_norm_t = torch.from_numpy(((tgt_va_all - tgt_mean) / tgt_std).astype(np.float32)).to(device)
    w_va_t = torch.from_numpy(val_eval_weights).to(device)
    w_va_sum = float(w_va_t.sum().item()) + 1e-8

    obs_mean_t = torch.from_numpy(obs_mean).to(device)
    obs_std_t = torch.from_numpy(obs_std).to(device)
    win_mean_t = torch.from_numpy(win_mean).view(1, 1, 8).to(device)
    win_std_t = torch.from_numpy(win_std).view(1, 1, 8).to(device)
    phys_mean_t = torch.from_numpy(phys_mean).to(device)
    phys_std_t = torch.from_numpy(phys_std).to(device)

    if cfg.arch == "raw_mlp":
        model: nn.Module = RawMLPNet(obs_dim=160, hidden=256, dropout=cfg.dropout).to(device)
    elif cfg.arch == "delay_tcn":
        model = DelayTCNNet(phys_dim=PHYS_FEAT_DIM, dropout=cfg.dropout).to(device)
    else:
        raise ValueError(f"Unknown arch: {cfg.arch}")

    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.05)

    def _forward_from_win(win_batch: torch.Tensor) -> torch.Tensor:
        if cfg.arch == "raw_mlp":
            x_flat = win_batch.reshape(win_batch.shape[0], 160)
            return model((x_flat - obs_mean_t) / obs_std_t)
        win_norm_bct = ((win_batch - win_mean_t) / win_std_t).permute(0, 2, 1)
        phys_b = extract_delay_physics_features_torch(
            win_batch, gamma_m=gamma_m, k_sup=k_sup, k_mix=k_mix
        )
        phys_norm_b = (phys_b - phys_mean_t) / phys_std_t
        return model(win_norm_bct, phys_norm_b)

    def _loss_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if cfg.loss_type == "huber":
            return F.huber_loss(pred, target, reduction="none", delta=cfg.huber_delta).mean(dim=-1)
        if cfg.loss_type == "mse":
            return F.mse_loss(pred, target, reduction="none").mean(dim=-1)
        raise ValueError(f"Unknown loss_type: {cfg.loss_type}")

    n_kept = int(win_tr_t.shape[0])
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.seed + 101)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, np.ndarray] | None = None
    last_train_loss = float("nan")
    use_fa_noise = (cfg.fa_input_noise_fa1 > 0.0 or cfg.fa_input_noise_fa2 > 0.0) and cfg.fa_noise_last_frames > 0
    noise_scale_t = torch.tensor([cfg.fa_input_noise_fa1, cfg.fa_input_noise_fa2], dtype=torch.float32, device=device)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_kept, generator=gen, device=device)
        tr_loss_sum = 0.0
        tr_w_sum = 0.0

        for start in range(0, n_kept, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            wb = win_tr_t[idx]
            if use_fa_noise:
                wb = wb.clone()
                lf = cfg.fa_noise_last_frames
                eps = torch.randn((wb.shape[0], lf, 2), generator=gen, device=device) * noise_scale_t
                wb[:, -lf:, 1:3] = torch.clamp(wb[:, -lf:, 1:3] + eps, min=0.0)

            pred = _forward_from_win(wb)
            l_vec = _loss_per_sample(pred, y_tr_norm_t[idx])
            wb_w = w_tr_t[idx]
            loss = (l_vec * wb_w).sum() / (wb_w.sum() + 1e-8)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            tr_loss_sum += float((l_vec.detach() * wb_w).sum().item())
            tr_w_sum += float(wb_w.sum().item())

        scheduler.step()
        last_train_loss = tr_loss_sum / max(tr_w_sum, 1e-8)

        # Offline validation on Val split (matched to training weights if `match_val_weights=True`)
        model.eval()
        with torch.no_grad():
            val_pred = _forward_from_win(win_va_t)
            val_l_vec = _loss_per_sample(val_pred, y_va_norm_t)
            val_loss = float(((val_l_vec * w_va_t).sum().item()) / w_va_sum)
        if epoch >= cfg.min_epoch and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = _export_state_dict_numpy(model)

    assert best_state is not None
    # Reload best weights into model for strict Torch vs NumPy parity test
    model.load_state_dict({k: torch.from_numpy(v).to(device) for k, v in best_state.items()})
    model.eval()

    policy = BCNumpyPolicy(
        {
            "name": cfg.name,
            "arch": cfg.arch,
            "action_type": cfg.action_type,
            "gamma_m": gamma_m,
            "k_sup": k_sup,
            "k_mix": k_mix,
            "delta_clip_m3h": cfg.delta_clip_m3h,
            "win_mean": win_mean,
            "win_std": win_std,
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "phys_mean": phys_mean,
            "phys_std": phys_std,
            "tgt_mean": tgt_mean,
            "tgt_std": tgt_std,
            "weights": best_state,
        }
    )

    # Mandatory PyTorch eval() vs pure-NumPy BCNumpyPolicy parity assertion
    with torch.no_grad():
        torch_val_norm = _forward_from_win(win_va_t).cpu().numpy().astype(np.float32)
    torch_val_phys = torch_val_norm * tgt_std + tgt_mean
    np_val_phys = policy.predict_raw_target_batch(obs_val)
    parity_max_err = float(np.max(np.abs(torch_val_phys - np_val_phys)))
    assert parity_max_err < 2e-4, f"PyTorch vs NumPy forward parity FAILED: max_abs={parity_max_err}"

    fa_cmd_pred_va = policy.act_fa_cmd_batch(obs_val)
    offline_metrics = compute_offline_anti_zero_metrics(obs_val, fa_cmd_va, fa_cmd_pred_va)

    if save_npz_path is not None:
        policy.save_npz(save_npz_path)

    return {
        "config": asdict(cfg),
        "device": str(device),
        "n_params": int(n_params),
        "n_train_kept": int(n_kept),
        "n_train_total": int(n_tr),
        "train_time_sec": round(time.time() - t0, 2),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "last_train_loss": float(last_train_loss),
        "feat_torch_np_max_err": float(feat_torch_np_err),
        "export_parity_max_err": float(parity_max_err),
        "tgt_mean": tgt_mean.tolist(),
        "tgt_std": tgt_std.tolist(),
        "keep_mask": keep_mask,
        "sample_weights": total_weights_full,
        "offline_val2": offline_metrics,
        "npz_path": str(save_npz_path) if save_npz_path is not None else None,
    }
