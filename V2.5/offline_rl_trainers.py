"""Vectorized multi-seed PyTorch Offline RL trainers for V2.2-2D pure classic baselines.

Implements all 5 unified `42D LayerNorm-MLP(256,256) + Delta(±15 m3/h)` pure classic baselines
plus the `IQL_RAW160_ABS` vanilla end-to-end ablation:
    1. `PureBCTrainer`      : Standard unweighted MSE BC (`tanh(LayerNorm-MLP(s))`), ZERO weighting/filtering
    2. `IQLDeltaTrainer`    : Implicit Q-Learning (Kostrikov et al. 2022) — also powers `IQL_RAW160_ABS`
    3. `TD3BCDeltaTrainer`  : TD3+BC (Fujimoto & Gu 2021) with delta-scaled target noise `0.10 / 0.25`
    4. `CQLDeltaTrainer`    : Conservative Q-Learning (Kumar et al. 2020) with Lagrange + 5k BC warmup
    5. `BCQDeltaTrainer`    : Batch-Constrained Q-Learning (Fujimoto et al. 2019) with CVAE + perturbation + Q1 argmax

All algorithms strictly obey:
    - Standard 1-step Bellman TD with official `gamma = 0.97` and `not_done = 1.0 - terminals`
    - Uniform `BatchedLayerNormMLP(256, 256)` (`SiLU` + `LayerNorm`) with `AdamW(wd=1e-4)` & grad clip `5.0`
    - Strict zero `policy_id` / privileged-state contact
    - Mandatory PyTorch `eval()` vs pure-NumPy `DeltaRLNumpyPolicy` forward parity verification (`< 1e-4`)
"""
from __future__ import annotations

import copy
import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bc_features import (
    FA1_BOUNDS,
    FA2_BOUNDS,
    PHYS_FEAT_DIM,
    extract_causal_fa_base,
    extract_delay_physics_features,
)
from corl_algorithms.common import BatchedLinear, soft_update_module
from multi_rate_env import action_to_fa2d_cmd
from offline_rl_policy_np import DELTA_RL_MAX_M3H, DeltaRLNumpyPolicy

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


def make_adamw(
    params,
    lr: float | torch.Tensor = 3e-4,
    weight_decay: float = 1e-4,
    device: torch.device | str = "cuda",
) -> torch.optim.AdamW:
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    return torch.optim.AdamW(
        list(params),
        lr=lr if isinstance(lr, torch.Tensor) else float(lr),
        weight_decay=float(weight_decay),
        fused=is_cuda,
        capturable=is_cuda,
    )


class BatchedLayerNorm(nn.Module):
    """Independent LayerNorm per ensemble seed `k = 0..K-1`, supporting arbitrary rank `(K, ..., D)`."""

    def __init__(self, num_seeds: int, dim: int, eps: float = 1e-5):
        super().__init__()
        self.num_seeds = int(num_seeds)
        self.dim = int(dim)
        self.eps = float(eps)
        self.gamma = nn.Parameter(torch.ones((self.num_seeds, 1, self.dim), dtype=torch.float32))
        self.beta = nn.Parameter(torch.zeros((self.num_seeds, 1, self.dim), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.layer_norm(x, (self.dim,), eps=self.eps)
        shape = [self.num_seeds] + [1] * (x.ndim - 2) + [self.dim]
        return h * self.gamma.view(*shape) + self.beta.view(*shape)

    def export_seed_numpy(self, seed_idx: int) -> tuple[np.ndarray, np.ndarray]:
        g = self.gamma[seed_idx, 0].detach().cpu().numpy().astype(np.float32).copy()
        b = self.beta[seed_idx, 0].detach().cpu().numpy().astype(np.float32).copy()
        return g, b


class BatchedLayerNormMLP(nn.Module):
    """K independent `Linear -> LayerNorm -> SiLU` MLPs (`in_dim -> 256 -> 256 -> out_dim`)."""

    def __init__(
        self,
        num_seeds: int,
        in_dim: int,
        out_dim: int,
        hidden_dims: tuple[int, ...] = (256, 256),
        seeds: Sequence[int] | None = None,
        activate_final: bool = False,
    ):
        super().__init__()
        self.num_seeds = int(num_seeds)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.activate_final = bool(activate_final)

        dims = [self.in_dim, *self.hidden_dims, self.out_dim]
        linears: list[BatchedLinear] = []
        lns: list[BatchedLayerNorm] = []
        n_lin = len(dims) - 1
        for idx in range(n_lin):
            layer_seeds = None if seeds is None else [int(s) * 97 + idx * 13 for s in seeds]
            linears.append(BatchedLinear(self.num_seeds, dims[idx], dims[idx + 1], seeds=layer_seeds))
            if idx < n_lin - 1 or self.activate_final:
                lns.append(BatchedLayerNorm(self.num_seeds, dims[idx + 1]))
        self.linears = nn.ModuleList(linears)
        self.lns = nn.ModuleList(lns)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        n_lin = len(self.linears)
        for i, layer in enumerate(self.linears):
            h = layer(h)
            if i < n_lin - 1 or self.activate_final:
                h = F.silu(self.lns[i](h))
        return h

    def export_seed_layers(self, seed_idx: int) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        n_lin = len(self.linears)
        for i, layer in enumerate(self.linears):
            w, b = layer.export_seed_numpy(seed_idx)
            out[f"w{i}"] = w
            out[f"b{i}"] = b
            if i < n_lin - 1 or self.activate_final:
                g, beta = self.lns[i].export_seed_numpy(seed_idx)
                out[f"ln_g{i}"] = g
                out[f"ln_b{i}"] = beta
        out["n_layers"] = np.array(n_lin, dtype=np.int32)
        out["activate_final"] = np.array(1 if self.activate_final else 0, dtype=np.int32)
        return out


class DeltaReplayBuffer:
    """GPU-resident replay buffer supporting `phys42_delta`, `raw160_delta`, and `raw160_abs` modes (zero `policy_id` access)."""

    def __init__(
        self,
        observations: np.ndarray,
        next_observations: np.ndarray,
        actions_npz: np.ndarray,
        rewards: np.ndarray,
        terminals: np.ndarray,
        *,
        feature_mode: str,
        gamma_m: float,
        k_sup: float,
        k_mix: float,
        delta_max_m3h: float = DELTA_RL_MAX_M3H,
        device: str | torch.device = "cuda",
        u_offlog: np.ndarray | None = None,
        next_u_offlog: np.ndarray | None = None,
    ):
        self.feature_mode = str(feature_mode)
        self.gamma_m = float(gamma_m)
        self.k_sup = float(k_sup)
        self.k_mix = float(k_mix)
        self.delta_max_m3h = float(delta_max_m3h)
        self.device = torch.device(device)

        n = int(observations.shape[0])
        if self.feature_mode == "phys42_delta":
            s_raw = extract_delay_physics_features(
                observations.reshape(n, 20, 8), gamma_m=gamma_m, k_sup=k_sup, k_mix=k_mix
            )
            ns_raw = extract_delay_physics_features(
                next_observations.reshape(n, 20, 8), gamma_m=gamma_m, k_sup=k_sup, k_mix=k_mix
            )
            fa_cmd = action_to_fa2d_cmd(actions_npz, FA1_BOUNDS, FA2_BOUNDS).astype(np.float32)
            fa_base = extract_causal_fa_base(observations)
            a_bounded = np.clip((fa_cmd - fa_base) / np.float32(self.delta_max_m3h), -1.0, 1.0).astype(np.float32)
        elif self.feature_mode == "raw160_delta":
            s_raw = np.asarray(observations, dtype=np.float32)
            ns_raw = np.asarray(next_observations, dtype=np.float32)
            fa_cmd = action_to_fa2d_cmd(actions_npz, FA1_BOUNDS, FA2_BOUNDS).astype(np.float32)
            fa_base = extract_causal_fa_base(observations)
            a_bounded = np.clip((fa_cmd - fa_base) / np.float32(self.delta_max_m3h), -1.0, 1.0).astype(np.float32)
        elif self.feature_mode == "raw160_mask_act_delta":
            s_win = np.asarray(observations, dtype=np.float32).reshape(n, 20, 8).copy()
            ns_win = np.asarray(next_observations, dtype=np.float32).reshape(n, 20, 8).copy()
            s_win[:, :19, 1:3] = np.float32(0.0)
            ns_win[:, :19, 1:3] = np.float32(0.0)
            s_raw = s_win.reshape(n, 160)
            ns_raw = ns_win.reshape(n, 160)
            fa_cmd = action_to_fa2d_cmd(actions_npz, FA1_BOUNDS, FA2_BOUNDS).astype(np.float32)
            fa_base = extract_causal_fa_base(observations)
            a_bounded = np.clip((fa_cmd - fa_base) / np.float32(self.delta_max_m3h), -1.0, 1.0).astype(np.float32)
        elif self.feature_mode == "raw160_plus_ut_delta":
            if u_offlog is None or next_u_offlog is None:
                raise ValueError("raw160_plus_ut_delta requires u_offlog and next_u_offlog.")
            s_raw = np.concatenate(
                [np.asarray(observations, dtype=np.float32), np.asarray(u_offlog, dtype=np.float32)], axis=-1
            )
            ns_raw = np.concatenate(
                [np.asarray(next_observations, dtype=np.float32), np.asarray(next_u_offlog, dtype=np.float32)], axis=-1
            )
            fa_cmd = action_to_fa2d_cmd(actions_npz, FA1_BOUNDS, FA2_BOUNDS).astype(np.float32)
            fa_base = extract_causal_fa_base(observations)
            a_bounded = np.clip((fa_cmd - fa_base) / np.float32(self.delta_max_m3h), -1.0, 1.0).astype(np.float32)
        elif self.feature_mode == "raw160_abs":
            s_raw = np.asarray(observations, dtype=np.float32)
            ns_raw = np.asarray(next_observations, dtype=np.float32)
            a_bounded = np.clip(np.asarray(actions_npz, dtype=np.float32), -1.0, 1.0).astype(np.float32)
        else:
            raise ValueError(f"Unknown feature_mode: {self.feature_mode}")

        self.state_mean = s_raw.mean(axis=0).astype(np.float32)
        self.state_std = np.maximum(s_raw.std(axis=0), np.float32(1e-3)).astype(np.float32)
        s_norm = ((s_raw - self.state_mean) / self.state_std).astype(np.float32)
        ns_norm = ((ns_raw - self.state_mean) / self.state_std).astype(np.float32)

        # Infinite-horizon continuous process: bootstrap through 120h timeouts (`terminals` is False everywhere)
        not_done = (1.0 - np.asarray(terminals, dtype=np.float32)).reshape(-1, 1)
        rew = np.asarray(rewards, dtype=np.float32).reshape(-1, 1)

        self.size = n
        self.obs_dim = int(s_norm.shape[1])
        self.act_dim = int(a_bounded.shape[1])
        self.obs = torch.as_tensor(s_norm, dtype=torch.float32, device=self.device)
        self.next_obs = torch.as_tensor(ns_norm, dtype=torch.float32, device=self.device)
        self.actions = torch.as_tensor(a_bounded, dtype=torch.float32, device=self.device)
        self.rewards = torch.as_tensor(rew, dtype=torch.float32, device=self.device)
        self.not_done = torch.as_tensor(not_done, dtype=torch.float32, device=self.device)

    def sample(self, batch_size: int, generators: Sequence[torch.Generator]) -> dict[str, torch.Tensor]:
        if len(generators) == 1:
            idx = torch.randint(0, self.size, (1, batch_size), generator=generators[0], device=self.device)
        else:
            idx = torch.stack(
                [torch.randint(0, self.size, (batch_size,), generator=g, device=self.device) for g in generators],
                dim=0,
            )
        return {
            "obs": self.obs[idx],
            "next_obs": self.next_obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "not_done": self.not_done[idx],
        }


class _BaseDeltaRLTrainer:
    algo_name: str = "BASE"

    def __init__(
        self,
        *,
        obs_dim: int,
        act_dim: int,
        seeds: Sequence[int],
        buffer: DeltaReplayBuffer,
        grad_clip_per_seed: float = 5.0,
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.seeds = tuple(int(s) for s in seeds)
        self.num_seeds = len(self.seeds)
        self.buffer = buffer
        self.device = buffer.device
        self.grad_clip = float(grad_clip_per_seed) * math.sqrt(float(self.num_seeds))
        self.total_it = 0

    def _encode_raw_obs_torch(self, raw_obs_batch: np.ndarray) -> torch.Tensor:
        arr = np.asarray(raw_obs_batch, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if self.buffer.feature_mode == "phys42_delta":
            s_raw = extract_delay_physics_features(
                arr[:, :160].reshape(arr.shape[0], 20, 8),
                gamma_m=self.buffer.gamma_m,
                k_sup=self.buffer.k_sup,
                k_mix=self.buffer.k_mix,
            )
        elif self.buffer.feature_mode == "raw160_mask_act_delta":
            w_m = arr[:, :160].reshape(arr.shape[0], 20, 8).copy()
            w_m[:, :19, 1:3] = np.float32(0.0)
            s_raw = w_m.reshape(arr.shape[0], 160)
        else:
            s_raw = arr
        s_norm = ((s_raw - self.buffer.state_mean) / self.buffer.state_std).astype(np.float32)
        return torch.as_tensor(s_norm, dtype=torch.float32, device=self.device)

    def _base_payload(self, weights: dict[str, np.ndarray], **extra: Any) -> DeltaRLNumpyPolicy:
        payload: dict[str, Any] = {
            "algo": self.algo_name,
            "feature_mode": self.buffer.feature_mode,
            "state_mean": self.buffer.state_mean,
            "state_std": self.buffer.state_std,
            "delta_max_m3h": self.buffer.delta_max_m3h,
            "gamma_m": self.buffer.gamma_m,
            "k_sup": self.buffer.k_sup,
            "k_mix": self.buffer.k_mix,
            "weights": weights,
            **extra,
        }
        return DeltaRLNumpyPolicy(payload)


# ===========================================================================
# 1. Pure Standard BC (unweighted MSE, identical LayerNorm-MLP actor, ZERO tricks)
# ===========================================================================
class PureBCTrainer(_BaseDeltaRLTrainer):
    algo_name = "BC"

    def __init__(
        self,
        *,
        seeds: Sequence[int],
        buffer: DeltaReplayBuffer,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        max_steps: int = 80_000,
    ):
        super().__init__(obs_dim=buffer.obs_dim, act_dim=buffer.act_dim, seeds=seeds, buffer=buffer)
        self.base_lr = float(lr)
        self.max_steps = max(1, int(max_steps))
        self._lr_tensor = torch.tensor(self.base_lr, dtype=torch.float32, device=self.device)
        s_a = [s * 3 + 1 for s in self.seeds]
        self.actor = BatchedLayerNormMLP(self.num_seeds, self.obs_dim, self.act_dim, (256, 256), seeds=s_a).to(self.device)
        self._actor_params = list(self.actor.parameters())
        self.opt = make_adamw(self._actor_params, lr=self._lr_tensor, weight_decay=weight_decay, device=self.device)

    def update_cosine_lr(self, step: int) -> None:
        prog = min(1.0, max(0.0, float(step) / float(self.max_steps)))
        cur_lr = self.base_lr * 0.5 * (1.0 + math.cos(math.pi * prog))
        self._lr_tensor.fill_(cur_lr)

    def train_step(self, batch: dict[str, torch.Tensor], *, compute_metrics: bool = False) -> dict[str, float]:
        self.total_it += 1
        obs = batch["obs"]
        actions = batch["actions"]
        pi = torch.tanh(self.actor(obs))
        mse_per_seed = ((pi - actions) ** 2).mean(dim=(1, 2))

        self.opt.zero_grad(set_to_none=True)
        mse_per_seed.sum().backward()
        nn.utils.clip_grad_norm_(self._actor_params, self.grad_clip)
        self.opt.step()

        if not compute_metrics:
            return {}
        with torch.no_grad():
            act_diff = (pi - actions).abs().mean().item()
        return {
            "actor_loss": float(mse_per_seed.mean().item()),
            "act_diff_l1": float(act_diff),
        }

    @torch.no_grad()
    def act_torch_batch(self, raw_obs_batch: np.ndarray, *, seed_idx: int = 0, z_samples: np.ndarray | None = None) -> np.ndarray:
        del z_samples
        t_s = self._encode_raw_obs_torch(raw_obs_batch)
        t_exp = t_s.unsqueeze(0).expand(self.num_seeds, -1, -1)
        return torch.tanh(self.actor(t_exp))[int(seed_idx)].cpu().numpy().astype(np.float32)

    def export_numpy_policy(self, seed_idx: int = 0) -> DeltaRLNumpyPolicy:
        layers = self.actor.export_seed_layers(int(seed_idx))
        weights = {f"actor_{k}": v for k, v in layers.items()}
        return self._base_payload(weights)


# ===========================================================================
# 2. IQL (Implicit Q-Learning — also powers `IQL_RAW160_ABS`)
# ===========================================================================
class IQLDeltaTrainer(_BaseDeltaRLTrainer):
    def __init__(
        self,
        *,
        seeds: Sequence[int],
        buffer: DeltaReplayBuffer,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        gamma: float = 0.97,
        tau: float = 0.005,
        iql_tau: float = 0.7,
        beta: float = 3.0,
        exp_adv_max: float = 100.0,
        max_steps: int = 80_000,
        algo_name_override: str | None = None,
    ):
        super().__init__(obs_dim=buffer.obs_dim, act_dim=buffer.act_dim, seeds=seeds, buffer=buffer)
        self.algo_name = algo_name_override or ("IQL_RAW160_ABS" if buffer.feature_mode == "raw160_abs" else "IQL")
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.iql_tau = float(iql_tau)
        self.beta = float(beta)
        self.exp_adv_max = float(exp_adv_max)

        s_v = [s * 23 + 1 for s in self.seeds]
        s_q1 = [s * 23 + 2 for s in self.seeds]
        s_q2 = [s * 23 + 3 for s in self.seeds]
        s_pi = [s * 23 + 4 for s in self.seeds]

        self.vf = BatchedLayerNormMLP(self.num_seeds, self.obs_dim, 1, (256, 256), seeds=s_v).to(self.device)
        self.q1 = BatchedLayerNormMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q1).to(self.device)
        self.q2 = BatchedLayerNormMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q2).to(self.device)
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)

        self.actor = BatchedLayerNormMLP(self.num_seeds, self.obs_dim, self.act_dim, (256, 256), seeds=s_pi).to(self.device)
        self.actor_log_std = nn.Parameter(torch.zeros((self.num_seeds, 1, self.act_dim), dtype=torch.float32, device=self.device))

        self.base_lr = float(lr)
        self.max_steps = max(1, int(max_steps))
        self._actor_lr_tensor = torch.tensor(self.base_lr, dtype=torch.float32, device=self.device)
        self._vf_params = list(self.vf.parameters())
        self._critic_params = list(self.q1.parameters()) + list(self.q2.parameters())
        self._actor_params = list(self.actor.parameters()) + [self.actor_log_std]
        self.vf_opt = make_adamw(self._vf_params, lr=lr, weight_decay=weight_decay, device=self.device)
        self.critic_opt = make_adamw(self._critic_params, lr=lr, weight_decay=weight_decay, device=self.device)
        self.actor_opt = make_adamw(self._actor_params, lr=self._actor_lr_tensor, weight_decay=weight_decay, device=self.device)

    def update_cosine_lr(self, step: int) -> None:
        prog = min(1.0, max(0.0, float(step) / float(self.max_steps)))
        cur_lr = self.base_lr * 0.5 * (1.0 + math.cos(math.pi * prog))
        self._actor_lr_tensor.fill_(cur_lr)

    def train_step(self, batch: dict[str, torch.Tensor], *, compute_metrics: bool = False) -> dict[str, float]:
        self.total_it += 1
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        not_done = batch["not_done"]

        sa = torch.cat([obs, actions], dim=-1)
        with torch.no_grad():
            q_targ_min = torch.minimum(self.q1_target(sa), self.q2_target(sa))

        # 1. Expectile Value regression
        v_pred = self.vf(obs)
        adv = q_targ_min - v_pred
        weight = torch.where(adv > 0.0, self.iql_tau, 1.0 - self.iql_tau)
        vf_per_seed = (weight * (adv ** 2)).mean(dim=(1, 2))
        self.vf_opt.zero_grad(set_to_none=True)
        vf_per_seed.sum().backward()
        nn.utils.clip_grad_norm_(self._vf_params, self.grad_clip)
        self.vf_opt.step()

        # 2. In-sample Q regression using V(next_obs)
        with torch.no_grad():
            next_v = self.vf(next_obs)
            q_backup = rewards + self.gamma * not_done * next_v
        q1_pred = self.q1(sa)
        q2_pred = self.q2(sa)
        qf_per_seed = ((q1_pred - q_backup) ** 2).mean(dim=(1, 2)) + ((q2_pred - q_backup) ** 2).mean(dim=(1, 2))
        self.critic_opt.zero_grad(set_to_none=True)
        qf_per_seed.sum().backward()
        nn.utils.clip_grad_norm_(self._critic_params, self.grad_clip)
        self.critic_opt.step()

        soft_update_module(self.q1_target, self.q1, self.tau)
        soft_update_module(self.q2_target, self.q2, self.tau)

        # 3. Advantage-Weighted Regression (AWR)
        exp_adv = torch.exp(self.beta * adv.detach()).clamp(max=self.exp_adv_max)
        mean = torch.tanh(self.actor(obs))
        log_std = self.actor_log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)
        log_prob = -0.5 * (((actions - mean) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        actor_per_seed = -(exp_adv * log_prob).mean(dim=(1, 2))

        self.actor_opt.zero_grad(set_to_none=True)
        actor_per_seed.sum().backward()
        nn.utils.clip_grad_norm_(self._actor_params, self.grad_clip)
        self.actor_opt.step()

        if not compute_metrics:
            return {}
        with torch.no_grad():
            q_pi = self.q1(torch.cat([obs, mean], dim=-1))
            q_gap = (q_pi - q1_pred).mean().item()
            act_diff = (mean - actions).abs().mean().item()
            exp_p95 = torch.quantile(exp_adv.reshape(-1), 0.95).item()
        return {
            "vf_loss": float(vf_per_seed.mean().item()),
            "critic_loss": float(qf_per_seed.mean().item()),
            "actor_loss": float(actor_per_seed.mean().item()),
            "q_mean": float(q1_pred.mean().item()),
            "q_max": float(q1_pred.max().item()),
            "adv_std": float(adv.detach().std().item()),
            "exp_adv_p95": float(exp_p95),
            "act_diff_l1": float(act_diff),
            "q_gap": float(q_gap),
        }

    @torch.no_grad()
    def act_torch_batch(self, raw_obs_batch: np.ndarray, *, seed_idx: int = 0, z_samples: np.ndarray | None = None) -> np.ndarray:
        del z_samples
        t_s = self._encode_raw_obs_torch(raw_obs_batch)
        t_exp = t_s.unsqueeze(0).expand(self.num_seeds, -1, -1)
        return torch.tanh(self.actor(t_exp))[int(seed_idx)].cpu().numpy().astype(np.float32)

    def export_numpy_policy(self, seed_idx: int = 0) -> DeltaRLNumpyPolicy:
        layers = self.actor.export_seed_layers(int(seed_idx))
        weights = {f"actor_{k}": v for k, v in layers.items()}
        return self._base_payload(weights)


# ===========================================================================
# 3. TD3+BC (Fujimoto & Gu 2021, delta-matched target noise 0.10 / 0.25)
# ===========================================================================
class TD3BCDeltaTrainer(_BaseDeltaRLTrainer):
    algo_name = "TD3_BC"

    def __init__(
        self,
        *,
        seeds: Sequence[int],
        buffer: DeltaReplayBuffer,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        gamma: float = 0.97,
        tau: float = 0.005,
        policy_noise: float = 0.10,
        noise_clip: float = 0.25,
        policy_freq: int = 2,
        alpha: float = 2.5,
        max_steps: int = 80_000,
    ):
        del max_steps
        super().__init__(obs_dim=buffer.obs_dim, act_dim=buffer.act_dim, seeds=seeds, buffer=buffer)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.policy_freq = int(policy_freq)
        self.alpha = float(alpha)

        s_a = [s * 11 + 1 for s in self.seeds]
        s_q1 = [s * 11 + 2 for s in self.seeds]
        s_q2 = [s * 11 + 3 for s in self.seeds]

        self.actor = BatchedLayerNormMLP(self.num_seeds, self.obs_dim, self.act_dim, (256, 256), seeds=s_a).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        self.q1 = BatchedLayerNormMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q1).to(self.device)
        self.q2 = BatchedLayerNormMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q2).to(self.device)
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)

        self._actor_params = list(self.actor.parameters())
        self._critic_params = list(self.q1.parameters()) + list(self.q2.parameters())
        self.actor_opt = make_adamw(self._actor_params, lr=lr, weight_decay=weight_decay, device=self.device)
        self.critic_opt = make_adamw(self._critic_params, lr=lr, weight_decay=weight_decay, device=self.device)
        self._last_actor_loss = 0.0
        self._last_lmbda = 0.0
        self._last_act_diff = 0.0
        self._last_q_gap = 0.0

    def train_step(self, batch: dict[str, torch.Tensor], *, compute_metrics: bool = False) -> dict[str, float]:
        self.total_it += 1
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        not_done = batch["not_done"]

        with torch.no_grad():
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (torch.tanh(self.actor_target(next_obs)) + noise).clamp(-1.0, 1.0)
            sa_next = torch.cat([next_obs, next_action], dim=-1)
            target_q = torch.minimum(self.q1_target(sa_next), self.q2_target(sa_next))
            td_target = rewards + self.gamma * not_done * target_q

        sa = torch.cat([obs, actions], dim=-1)
        q1_pred = self.q1(sa)
        q2_pred = self.q2(sa)
        q1_mse = ((q1_pred - td_target) ** 2).mean(dim=(1, 2))
        q2_mse = ((q2_pred - td_target) ** 2).mean(dim=(1, 2))

        self.critic_opt.zero_grad(set_to_none=True)
        (q1_mse + q2_mse).sum().backward()
        nn.utils.clip_grad_norm_(self._critic_params, self.grad_clip)
        self.critic_opt.step()

        if self.total_it % self.policy_freq == 0:
            pi = torch.tanh(self.actor(obs))
            q_pi = self.q1(torch.cat([obs, pi], dim=-1))
            denom = q_pi.abs().mean(dim=(1, 2)).clamp(min=1e-6).detach()
            lmbda = self.alpha / denom
            actor_per_seed = -lmbda * q_pi.mean(dim=(1, 2)) + ((pi - actions) ** 2).mean(dim=(1, 2))

            self.actor_opt.zero_grad(set_to_none=True)
            actor_per_seed.sum().backward()
            nn.utils.clip_grad_norm_(self._actor_params, self.grad_clip)
            self.actor_opt.step()

            soft_update_module(self.q1_target, self.q1, self.tau)
            soft_update_module(self.q2_target, self.q2, self.tau)
            soft_update_module(self.actor_target, self.actor, self.tau)

            if compute_metrics:
                with torch.no_grad():
                    self._last_actor_loss = float(actor_per_seed.mean().item())
                    self._last_lmbda = float(lmbda.mean().item())
                    self._last_act_diff = float((pi - actions).abs().mean().item())
                    self._last_q_gap = float((q_pi - q1_pred.detach()).mean().item())

        if not compute_metrics:
            return {}
        if self.total_it % self.policy_freq != 0:
            with torch.no_grad():
                pi = torch.tanh(self.actor(obs))
                q_pi = self.q1(torch.cat([obs, pi], dim=-1))
                denom = q_pi.abs().mean(dim=(1, 2)).clamp(min=1e-6)
                self._last_lmbda = float((self.alpha / denom).mean().item())
                self._last_act_diff = float((pi - actions).abs().mean().item())
                self._last_q_gap = float((q_pi - q1_pred).mean().item())
        return {
            "critic_loss": float((q1_mse + q2_mse).mean().item()),
            "actor_loss": self._last_actor_loss,
            "q_mean": float(q1_pred.mean().item()),
            "q_max": float(q1_pred.max().item()),
            "lmbda": self._last_lmbda,
            "act_diff_l1": self._last_act_diff,
            "q_gap": self._last_q_gap,
        }

    @torch.no_grad()
    def act_torch_batch(self, raw_obs_batch: np.ndarray, *, seed_idx: int = 0, z_samples: np.ndarray | None = None) -> np.ndarray:
        del z_samples
        t_s = self._encode_raw_obs_torch(raw_obs_batch)
        t_exp = t_s.unsqueeze(0).expand(self.num_seeds, -1, -1)
        return torch.tanh(self.actor(t_exp))[int(seed_idx)].cpu().numpy().astype(np.float32)

    def export_numpy_policy(self, seed_idx: int = 0) -> DeltaRLNumpyPolicy:
        layers = self.actor.export_seed_layers(int(seed_idx))
        weights = {f"actor_{k}": v for k, v in layers.items()}
        return self._base_payload(weights)


# ===========================================================================
# 4. CQL (Conservative Q-Learning with Lagrange + 5k BC Warmup)
# ===========================================================================
class CQLDeltaTrainer(_BaseDeltaRLTrainer):
    algo_name = "CQL"

    def __init__(
        self,
        *,
        seeds: Sequence[int],
        buffer: DeltaReplayBuffer,
        policy_lr: float = 3e-5,
        qf_lr: float = 3e-4,
        weight_decay: float = 1e-4,
        gamma: float = 0.97,
        tau: float = 0.005,
        cql_alpha: float = 1.0,
        cql_lagrange: bool = True,
        cql_target_action_gap: float | None = None,
        cql_n_actions: int = 10,
        cql_temp: float = 1.0,
        target_entropy: float | None = None,
        bc_warmup_steps: int = 5_000,
        max_steps: int = 80_000,
    ):
        del max_steps
        super().__init__(obs_dim=buffer.obs_dim, act_dim=buffer.act_dim, seeds=seeds, buffer=buffer)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.cql_alpha = float(cql_alpha)
        self.cql_lagrange = bool(cql_lagrange)
        default_gap = 5.0 + float(self.act_dim - 1) * math.log(2.0)  # 5.6931 for 2D
        self.cql_target_action_gap = float(default_gap if cql_target_action_gap is None else cql_target_action_gap)
        self.cql_n_actions = int(cql_n_actions)
        self.cql_temp = float(cql_temp)
        self.target_entropy = float(-float(self.act_dim) if target_entropy is None else target_entropy)
        self.bc_warmup_steps = int(bc_warmup_steps)

        s_a = [s * 17 + 1 for s in self.seeds]
        s_q1 = [s * 17 + 2 for s in self.seeds]
        s_q2 = [s * 17 + 3 for s in self.seeds]

        self.actor = BatchedLayerNormMLP(self.num_seeds, self.obs_dim, 2 * self.act_dim, (256, 256), seeds=s_a).to(self.device)
        self.q1 = BatchedLayerNormMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q1).to(self.device)
        self.q2 = BatchedLayerNormMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q2).to(self.device)
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)

        self.log_alpha_ent = nn.Parameter(torch.zeros((self.num_seeds, 1, 1), dtype=torch.float32, device=self.device))
        self.log_alpha_prime = nn.Parameter(torch.zeros((self.num_seeds,), dtype=torch.float32, device=self.device))

        self._actor_params = list(self.actor.parameters())
        self._critic_params = list(self.q1.parameters()) + list(self.q2.parameters())
        self.actor_opt = make_adamw(self._actor_params, lr=policy_lr, weight_decay=weight_decay, device=self.device)
        self.critic_opt = make_adamw(self._critic_params, lr=qf_lr, weight_decay=weight_decay, device=self.device)
        self.alpha_opt = make_adamw([self.log_alpha_ent], lr=policy_lr, weight_decay=0.0, device=self.device)
        self.alpha_prime_opt = make_adamw([self.log_alpha_prime], lr=qf_lr, weight_decay=0.0, device=self.device)

    def _sample_policy(self, obs: torch.Tensor, n_samples: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.actor(obs)
        mu, log_std = torch.chunk(raw, 2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)

        if n_samples is not None:
            mu_s = mu.unsqueeze(2).expand(-1, -1, int(n_samples), -1)
            log_std_s = log_std.unsqueeze(2).expand(-1, -1, int(n_samples), -1)
            std_s = std.unsqueeze(2).expand(-1, -1, int(n_samples), -1)
        else:
            mu_s, log_std_s, std_s = mu, log_std, std

        u = mu_s + std_s * torch.randn_like(std_s)
        a = torch.tanh(u)
        log_p_u = -0.5 * (((u - mu_s) / std_s) ** 2 + 2.0 * log_std_s + math.log(2.0 * math.pi))
        log_det = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        log_pi = (log_p_u - log_det).sum(dim=-1, keepdim=True)
        return a, log_pi, mu, std

    def _log_prob_actions(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.actor(obs)
        mu, log_std = torch.chunk(raw, 2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)
        a_c = actions.clamp(-0.999, 0.999)
        u = 0.5 * torch.log((1.0 + a_c) / (1.0 - a_c))
        log_p_u = -0.5 * (((u - mu) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        log_pi = (log_p_u - log_det).sum(dim=-1, keepdim=True)
        return log_pi, mu, std

    def train_step(self, batch: dict[str, torch.Tensor], *, compute_metrics: bool = False) -> dict[str, float]:
        self.total_it += 1
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        not_done = batch["not_done"]
        bsz = obs.shape[1]
        n_act = self.cql_n_actions

        # 1. Policy update (CORL standard: BC NLL warmup for first `bc_warmup_steps`, then SAC)
        if self.total_it <= self.bc_warmup_steps:
            log_pi_data, mu, std = self._log_prob_actions(obs, actions)
            pi_a, log_pi, _, _ = self._sample_policy(obs, n_samples=None)
            alpha_ent = self.log_alpha_ent.exp().detach()
            actor_per_seed = (alpha_ent * log_pi - log_pi_data).mean(dim=(1, 2))
            self.actor_opt.zero_grad(set_to_none=True)
            actor_per_seed.sum().backward()
            nn.utils.clip_grad_norm_(self._actor_params, self.grad_clip)
            self.actor_opt.step()
        else:
            pi_a, log_pi, mu, std = self._sample_policy(obs, n_samples=None)
            alpha_loss_per_seed = -(self.log_alpha_ent * (log_pi + self.target_entropy).detach()).mean(dim=(1, 2))
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss_per_seed.sum().backward()
            self.alpha_opt.step()

            alpha_ent = self.log_alpha_ent.exp().detach()
            sa_pi = torch.cat([obs, pi_a], dim=-1)
            q_pi = torch.minimum(self.q1(sa_pi), self.q2(sa_pi))
            actor_per_seed = (alpha_ent * log_pi - q_pi).mean(dim=(1, 2))
            self.actor_opt.zero_grad(set_to_none=True)
            actor_per_seed.sum().backward()
            nn.utils.clip_grad_norm_(self._actor_params, self.grad_clip)
            self.actor_opt.step()

        # 2. Bellman backup + Conservative Q-Learning IS LogSumExp penalty
        with torch.no_grad():
            next_a, _, _, _ = self._sample_policy(next_obs, n_samples=None)
            sa_next = torch.cat([next_obs, next_a], dim=-1)
            target_q = torch.minimum(self.q1_target(sa_next), self.q2_target(sa_next))
            td_target = rewards + self.gamma * not_done * target_q

        sa_data = torch.cat([obs, actions], dim=-1)
        q1_data = self.q1(sa_data)
        q2_data = self.q2(sa_data)
        bellman_q1 = ((q1_data - td_target) ** 2).mean(dim=(1, 2))
        bellman_q2 = ((q2_data - td_target) ** 2).mean(dim=(1, 2))

        rand_a = torch.empty((self.num_seeds, bsz, n_act, self.act_dim), dtype=torch.float32, device=self.device).uniform_(-1.0, 1.0)
        cur_a, cur_log_pi, _, _ = self._sample_policy(obs, n_samples=n_act)
        nxt_a, nxt_log_pi, _, _ = self._sample_policy(next_obs, n_samples=n_act)

        obs_rep = obs.unsqueeze(2).expand(-1, -1, n_act, -1)
        sa_all = torch.cat(
            [
                torch.cat([obs_rep, rand_a], dim=-1),
                torch.cat([obs_rep, cur_a.detach()], dim=-1),
                torch.cat([obs_rep, nxt_a.detach()], dim=-1),
            ],
            dim=2,
        )
        rand_density = torch.full((self.num_seeds, bsz, n_act, 1), self.act_dim * math.log(0.5), dtype=torch.float32, device=self.device)
        log_dens_all = torch.cat([rand_density, cur_log_pi.detach(), nxt_log_pi.detach()], dim=2)
        q1_cat = self.q1(sa_all) - log_dens_all
        q2_cat = self.q2(sa_all) - log_dens_all

        cql_q1 = (torch.logsumexp(q1_cat / self.cql_temp, dim=2) * self.cql_temp - q1_data).mean(dim=(1, 2))
        cql_q2 = (torch.logsumexp(q2_cat / self.cql_temp, dim=2) * self.cql_temp - q2_data).mean(dim=(1, 2))

        if self.cql_lagrange:
            gap1 = (cql_q1 - self.cql_target_action_gap).detach()
            gap2 = (cql_q2 - self.cql_target_action_gap).detach()
            alpha_prime = self.log_alpha_prime.exp()
            alpha_prime_loss = -(alpha_prime * self.cql_alpha * 0.5 * (gap1 + gap2)).sum()
            self.alpha_prime_opt.zero_grad(set_to_none=True)
            alpha_prime_loss.backward()
            self.alpha_prime_opt.step()
            with torch.no_grad():
                self.log_alpha_prime.clamp_(-10.0, 10.0)
            eff_alpha = self.log_alpha_prime.exp().detach() * self.cql_alpha
        else:
            eff_alpha = torch.full((self.num_seeds,), self.cql_alpha, dtype=torch.float32, device=self.device)

        qf_per_seed = bellman_q1 + bellman_q2 + eff_alpha * (cql_q1 + cql_q2)
        self.critic_opt.zero_grad(set_to_none=True)
        qf_per_seed.sum().backward()
        nn.utils.clip_grad_norm_(self._critic_params, self.grad_clip)
        self.critic_opt.step()

        soft_update_module(self.q1_target, self.q1, self.tau)
        soft_update_module(self.q2_target, self.q2, self.tau)

        if not compute_metrics:
            return {}
        with torch.no_grad():
            pi_det = torch.tanh(mu.detach())
            q_pi_det = self.q1(torch.cat([obs, pi_det], dim=-1))
            q_gap = (q_pi_det - q1_data.detach()).mean().item()
            act_diff = (pi_det - actions).abs().mean().item()
        return {
            "critic_loss": float((bellman_q1 + bellman_q2).mean().item()),
            "cql_diff": float(cql_q1.mean().item()),
            "cql_alpha_eff": float(eff_alpha.mean().item()),
            "actor_loss": float(actor_per_seed.mean().item()),
            "q_mean": float(q1_data.mean().item()),
            "q_max": float(q1_data.max().item()),
            "pi_std": float(std.detach().mean().item()),
            "act_diff_l1": float(act_diff),
            "q_gap": float(q_gap),
        }

    @torch.no_grad()
    def act_torch_batch(self, raw_obs_batch: np.ndarray, *, seed_idx: int = 0, z_samples: np.ndarray | None = None) -> np.ndarray:
        del z_samples
        t_s = self._encode_raw_obs_torch(raw_obs_batch)
        t_exp = t_s.unsqueeze(0).expand(self.num_seeds, -1, -1)
        raw = self.actor(t_exp)
        mu = raw[..., : self.act_dim]
        return torch.tanh(mu)[int(seed_idx)].cpu().numpy().astype(np.float32)

    def export_numpy_policy(self, seed_idx: int = 0) -> DeltaRLNumpyPolicy:
        layers = self.actor.export_seed_layers(int(seed_idx))
        weights = {f"actor_{k}": v for k, v in layers.items()}
        return self._base_payload(weights)


# ===========================================================================
# 5. BCQ (Batch-Constrained Q-Learning: CVAE + Perturbation + 100-Cand Q1)
# ===========================================================================
class BCQDeltaTrainer(_BaseDeltaRLTrainer):
    algo_name = "BCQ"

    def __init__(
        self,
        *,
        seeds: Sequence[int],
        buffer: DeltaReplayBuffer,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        gamma: float = 0.97,
        tau: float = 0.005,
        latent_dim: int | None = None,
        kl_weight: float = 0.5,
        phi: float = 0.05,
        lmbda: float = 0.75,
        n_target_candidates: int = 10,
        n_eval_candidates: int = 100,
        max_steps: int = 80_000,
    ):
        del max_steps
        super().__init__(obs_dim=buffer.obs_dim, act_dim=buffer.act_dim, seeds=seeds, buffer=buffer)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.latent_dim = int(2 * self.act_dim if latent_dim is None else latent_dim)
        self.kl_weight = float(kl_weight)
        self.phi = float(phi)
        self.lmbda = float(lmbda)
        self.n_target_candidates = int(n_target_candidates)
        self.n_eval_candidates = int(n_eval_candidates)

        s_enc = [s * 29 + 1 for s in self.seeds]
        s_em = [s * 29 + 2 for s in self.seeds]
        s_es = [s * 29 + 3 for s in self.seeds]
        s_dec = [s * 29 + 4 for s in self.seeds]
        s_p = [s * 29 + 5 for s in self.seeds]
        s_q1 = [s * 29 + 6 for s in self.seeds]
        s_q2 = [s * 29 + 7 for s in self.seeds]

        self.vae_enc_trunk = BatchedLayerNormMLP(
            self.num_seeds, self.obs_dim + self.act_dim, 256, hidden_dims=(256,), seeds=s_enc, activate_final=True
        ).to(self.device)
        self.vae_enc_mean = BatchedLinear(self.num_seeds, 256, self.latent_dim, seeds=s_em).to(self.device)
        self.vae_enc_log_std = BatchedLinear(self.num_seeds, 256, self.latent_dim, seeds=s_es).to(self.device)
        self.vae_dec = BatchedLayerNormMLP(
            self.num_seeds, self.obs_dim + self.latent_dim, self.act_dim, hidden_dims=(256, 256), seeds=s_dec
        ).to(self.device)

        self.pert_net = BatchedLayerNormMLP(
            self.num_seeds, self.obs_dim + self.act_dim, self.act_dim, hidden_dims=(256, 256), seeds=s_p
        ).to(self.device)
        self.pert_target = copy.deepcopy(self.pert_net)

        self.q1 = BatchedLayerNormMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q1).to(self.device)
        self.q2 = BatchedLayerNormMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q2).to(self.device)
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)

        vae_params = (
            list(self.vae_enc_trunk.parameters())
            + list(self.vae_enc_mean.parameters())
            + list(self.vae_enc_log_std.parameters())
            + list(self.vae_dec.parameters())
        )
        self._vae_params = vae_params
        self._critic_params = list(self.q1.parameters()) + list(self.q2.parameters())
        self.vae_opt = make_adamw(vae_params, lr=lr, weight_decay=weight_decay, device=self.device)
        self.pert_opt = make_adamw(self.pert_net.parameters(), lr=lr, weight_decay=weight_decay, device=self.device)
        self.critic_opt = make_adamw(self._critic_params, lr=lr, weight_decay=weight_decay, device=self.device)

    def train_step(self, batch: dict[str, torch.Tensor], *, compute_metrics: bool = False) -> dict[str, float]:
        self.total_it += 1
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        not_done = batch["not_done"]
        bsz = obs.shape[1]

        # 1. Conditional VAE update
        h_enc = self.vae_enc_trunk(torch.cat([obs, actions], dim=-1))
        z_mean = self.vae_enc_mean(h_enc)
        z_log_std = self.vae_enc_log_std(h_enc).clamp(-4.0, 15.0)
        z_std = torch.exp(z_log_std)
        z = z_mean + z_std * torch.randn_like(z_std)
        recon = torch.tanh(self.vae_dec(torch.cat([obs, z], dim=-1)))

        recon_loss = ((recon - actions) ** 2).mean(dim=(1, 2))
        kl_loss = -0.5 * (1.0 + 2.0 * z_log_std - z_mean.pow(2) - z_std.pow(2)).mean(dim=(1, 2))
        vae_per_seed = recon_loss + self.kl_weight * kl_loss

        self.vae_opt.zero_grad(set_to_none=True)
        vae_per_seed.sum().backward()
        nn.utils.clip_grad_norm_(self._vae_params, self.grad_clip)
        self.vae_opt.step()

        # 2. Critic update over 10 target candidates
        with torch.no_grad():
            n_c = self.n_target_candidates
            s_next_rep = next_obs.unsqueeze(2).expand(-1, -1, n_c, -1)
            z_t = torch.randn((self.num_seeds, bsz, n_c, self.latent_dim), dtype=torch.float32, device=self.device).clamp(-0.5, 0.5)
            a_vae_t = torch.tanh(self.vae_dec(torch.cat([s_next_rep, z_t], dim=-1)))
            xi_t = self.phi * torch.tanh(self.pert_target(torch.cat([s_next_rep, a_vae_t], dim=-1)))
            a_next = (a_vae_t + xi_t).clamp(-1.0, 1.0)
            sa_next = torch.cat([s_next_rep, a_next], dim=-1)

            q1_t = self.q1_target(sa_next)
            q2_t = self.q2_target(sa_next)
            q_soft = self.lmbda * torch.minimum(q1_t, q2_t) + (1.0 - self.lmbda) * torch.maximum(q1_t, q2_t)
            q_max = q_soft.max(dim=2).values
            td_target = rewards + self.gamma * not_done * q_max

        sa = torch.cat([obs, actions], dim=-1)
        q1_pred = self.q1(sa)
        q2_pred = self.q2(sa)
        qf_per_seed = ((q1_pred - td_target) ** 2).mean(dim=(1, 2)) + ((q2_pred - td_target) ** 2).mean(dim=(1, 2))

        self.critic_opt.zero_grad(set_to_none=True)
        qf_per_seed.sum().backward()
        nn.utils.clip_grad_norm_(self._critic_params, self.grad_clip)
        self.critic_opt.step()

        # 3. Perturbation actor update
        with torch.no_grad():
            z_p = torch.randn((self.num_seeds, bsz, self.latent_dim), dtype=torch.float32, device=self.device).clamp(-0.5, 0.5)
            a_sampled = torch.tanh(self.vae_dec(torch.cat([obs, z_p], dim=-1)))
        xi_p = self.phi * torch.tanh(self.pert_net(torch.cat([obs, a_sampled], dim=-1)))
        a_pert = (a_sampled + xi_p).clamp(-1.0, 1.0)
        q_pert = self.q1(torch.cat([obs, a_pert], dim=-1))
        pert_per_seed = -q_pert.mean(dim=(1, 2))

        self.pert_opt.zero_grad(set_to_none=True)
        pert_per_seed.sum().backward()
        nn.utils.clip_grad_norm_(self.pert_net.parameters(), self.grad_clip)
        self.pert_opt.step()

        soft_update_module(self.q1_target, self.q1, self.tau)
        soft_update_module(self.q2_target, self.q2, self.tau)
        soft_update_module(self.pert_target, self.pert_net, self.tau)

        if not compute_metrics:
            return {}
        with torch.no_grad():
            cand_std = a_vae_t.std(dim=2).mean().item()
            act_diff = (a_pert - actions).abs().mean().item()
            q_gap = (q_pert - q1_pred).mean().item()
        return {
            "vae_recon": float(recon_loss.mean().item()),
            "vae_kl": float(kl_loss.mean().item()),
            "critic_loss": float(qf_per_seed.mean().item()),
            "actor_loss": float(pert_per_seed.mean().item()),
            "q_mean": float(q1_pred.mean().item()),
            "q_max": float(q1_pred.max().item()),
            "cand_std": float(cand_std),
            "act_diff_l1": float(act_diff),
            "q_gap": float(q_gap),
        }

    @torch.no_grad()
    def forward_bcq_candidates_torch(
        self,
        raw_obs_batch: np.ndarray,
        z_samples: np.ndarray,
        *,
        seed_idx: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_s = self._encode_raw_obs_torch(raw_obs_batch)
        bsz = t_s.shape[0]
        z_t = torch.as_tensor(np.clip(np.asarray(z_samples, dtype=np.float32), -0.5, 0.5), dtype=torch.float32, device=self.device)
        n_cand = z_t.shape[1]

        s_rep = t_s.unsqueeze(0).unsqueeze(2).expand(self.num_seeds, bsz, n_cand, self.obs_dim)
        z_rep = z_t.unsqueeze(0).expand(self.num_seeds, bsz, n_cand, self.latent_dim)
        a_vae = torch.tanh(self.vae_dec(torch.cat([s_rep, z_rep], dim=-1)))
        xi = self.phi * torch.tanh(self.pert_net(torch.cat([s_rep, a_vae], dim=-1)))
        a_cand = (a_vae + xi).clamp(-1.0, 1.0)
        q1_vals = self.q1(torch.cat([s_rep, a_cand], dim=-1))[..., 0]
        k = int(seed_idx)
        best_idx = q1_vals[k].argmax(dim=1)
        chosen = a_cand[k, torch.arange(bsz, device=self.device), best_idx, :]
        return (
            a_cand[k].cpu().numpy().astype(np.float32),
            q1_vals[k].cpu().numpy().astype(np.float32),
            chosen.cpu().numpy().astype(np.float32),
        )

    @torch.no_grad()
    def act_torch_batch(
        self,
        raw_obs_batch: np.ndarray,
        *,
        seed_idx: int = 0,
        z_samples: np.ndarray | None = None,
    ) -> np.ndarray:
        bsz = 1 if np.asarray(raw_obs_batch).ndim == 1 else int(np.asarray(raw_obs_batch).shape[0])
        if z_samples is None:
            z_np = np.random.default_rng(0).standard_normal((bsz, self.n_eval_candidates, self.latent_dim)).astype(np.float32)
        else:
            z_np = np.asarray(z_samples, dtype=np.float32)
        _, _, chosen = self.forward_bcq_candidates_torch(raw_obs_batch, z_np, seed_idx=seed_idx)
        return chosen

    def export_numpy_policy(self, seed_idx: int = 0) -> DeltaRLNumpyPolicy:
        k = int(seed_idx)
        weights: dict[str, np.ndarray] = {}
        for prefix, mod in [("vae_dec_", self.vae_dec), ("pert_", self.pert_net), ("q1_", self.q1)]:
            for mk, mv in mod.export_seed_layers(k).items():
                weights[f"{prefix}{mk}"] = mv
        return self._base_payload(
            weights,
            bcq_phi=self.phi,
            bcq_latent_dim=self.latent_dim,
            bcq_n_candidates=self.n_eval_candidates,
        )


def verify_trainer_numpy_parity(
    trainer: _BaseDeltaRLTrainer,
    raw_obs_sample: np.ndarray,
    *,
    seed_idx: int = 0,
    tol: float = 1e-4,
) -> float:
    """Mandatory exact PyTorch vs pure-NumPy forward parity assertion.

    For BCQ, asserts exact continuous parity on BOTH `(B, 100, 2)` candidate actions AND `(B, 100)`
    Q1 values (plus chosen Q1 value parity), avoiding false alarms from `1e-6` float32 argmax ties.
    """
    policy = trainer.export_numpy_policy(seed_idx=seed_idx)
    s_norm = policy.encode_state_batch(raw_obs_sample)

    if trainer.algo_name == "BCQ":
        assert isinstance(trainer, BCQDeltaTrainer)
        bsz = raw_obs_sample.shape[0]
        z_fixed = np.random.default_rng(12345).standard_normal(
            (bsz, policy.bcq_n_candidates, policy.bcq_latent_dim)
        ).astype(np.float32)
        ac_t, q_t, _ = trainer.forward_bcq_candidates_torch(raw_obs_sample, z_fixed, seed_idx=seed_idx)
        ac_n, q_n, _ = policy.forward_bcq_candidates_batch(s_norm, z_fixed)
        err_a = float(np.max(np.abs(ac_t - ac_n)))
        err_q = float(np.max(np.abs(q_t - q_n)))
        max_err = max(err_a, err_q)
        assert max_err < tol, f"[BCQ] Torch vs NumPy candidate/Q parity FAILED: err_a={err_a:.3e}, err_q={err_q:.3e}"
        return max_err

    a_torch = trainer.act_torch_batch(raw_obs_sample, seed_idx=seed_idx)
    a_np = policy.act_norm_from_state_batch(s_norm)
    max_err = float(np.max(np.abs(a_torch - a_np)))
    assert max_err < tol, f"[{trainer.algo_name}] Torch vs NumPy parity FAILED: max_abs={max_err:.3e} >= {tol}"
    return max_err


def build_delta_rl_trainer(
    algo: str,
    *,
    seeds: Sequence[int],
    buffer: DeltaReplayBuffer,
    max_steps: int = 80_000,
) -> _BaseDeltaRLTrainer:
    al = algo.upper()
    if al == "BC":
        return PureBCTrainer(seeds=seeds, buffer=buffer, max_steps=max_steps)
    if al in ("IQL", "IQL_RAW160_ABS"):
        return IQLDeltaTrainer(seeds=seeds, buffer=buffer, max_steps=max_steps, algo_name_override=al)
    if al == "TD3_BC":
        return TD3BCDeltaTrainer(seeds=seeds, buffer=buffer, max_steps=max_steps)
    if al == "CQL":
        return CQLDeltaTrainer(seeds=seeds, buffer=buffer, max_steps=max_steps)
    if al == "BCQ":
        return BCQDeltaTrainer(seeds=seeds, buffer=buffer, max_steps=max_steps)
    raise ValueError(f"Unknown baseline algo: {algo}")
