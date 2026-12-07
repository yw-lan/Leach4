"""Implicit Q-Learning (IQL) — aligned with CORL `iql.py` (Kostrikov et al. ICLR 2022).

Hyperparameters (V3.1 Section III.6):
    - Expectile `tau_iql = 0.7`, inverse temperature `beta = 3.0`, `exp_adv_max = 100.0`.
    - Gaussian policy with Tanh-bounded mean (`mean = tanh(MLP(s))`) + state-independent `log_std`.
    - CosineAnnealingLR on actor optimizer (`T_max = max_steps`).
"""
from __future__ import annotations

import copy
import math
from typing import Any, Sequence
import numpy as np
import torch
import torch.nn as nn

from corl_algorithms.common import BatchedMLP, make_adam, soft_update_module
from corl_algorithms.numpy_inference import NumpyOfflinePolicy
from offline_interface import StateNormalizer

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


class IQLTrainer:
    algo_name = "IQL"

    def __init__(
        self,
        obs_dim: int = 140,
        act_dim: int = 1,
        *,
        seeds: Sequence[int] = (0,),
        normalizer: StateNormalizer,
        device: str = "cuda",
        lr: float = 3e-4,
        gamma: float = 0.97,
        tau: float = 0.005,
        iql_tau: float = 0.7,
        beta: float = 3.0,
        exp_adv_max: float = 100.0,
        max_steps: int = 200_000,
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.seeds = tuple(int(s) for s in seeds)
        self.num_seeds = len(self.seeds)
        self.normalizer = normalizer
        self.device = torch.device(device)

        self.gamma = float(gamma)
        self.tau = float(tau)
        self.iql_tau = float(iql_tau)
        self.beta = float(beta)
        self.exp_adv_max = float(exp_adv_max)

        s_v = [s * 23 + 1 for s in self.seeds]
        s_q1 = [s * 23 + 2 for s in self.seeds]
        s_q2 = [s * 23 + 3 for s in self.seeds]
        s_pi = [s * 23 + 4 for s in self.seeds]

        self.vf = BatchedMLP(self.num_seeds, self.obs_dim, 1, (256, 256), seeds=s_v).to(self.device)
        self.q1 = BatchedMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q1).to(self.device)
        self.q2 = BatchedMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q2).to(self.device)
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)

        self.actor = BatchedMLP(self.num_seeds, self.obs_dim, self.act_dim, (256, 256), seeds=s_pi).to(self.device)
        self.actor_log_std = nn.Parameter(torch.zeros((self.num_seeds, 1, self.act_dim), dtype=torch.float32, device=self.device))

        self.vf_opt = make_adam(self.vf.parameters(), lr=lr, device=self.device)
        self.critic_opt = make_adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr, device=self.device)
        self.actor_opt = make_adam(list(self.actor.parameters()) + [self.actor_log_std], lr=lr, device=self.device)
        self.actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.actor_opt, T_max=max(1, int(max_steps)))
        self.total_it = 0

    def train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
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
        self.critic_opt.step()

        soft_update_module(self.q1_target, self.q1, self.tau)
        soft_update_module(self.q2_target, self.q2, self.tau)

        # 3. Advantage-Weighted Regression (AWR) policy extraction
        exp_adv = torch.exp(self.beta * adv.detach()).clamp(max=self.exp_adv_max)
        mean = torch.tanh(self.actor(obs))
        log_std = self.actor_log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)
        log_prob = -0.5 * (((actions - mean) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        actor_per_seed = -(exp_adv * log_prob).mean(dim=(1, 2))

        self.actor_opt.zero_grad(set_to_none=True)
        actor_per_seed.sum().backward()
        self.actor_opt.step()
        self.actor_sched.step()

        return {
            "vf_loss": float(vf_per_seed.mean().item()),
            "critic_loss": float(qf_per_seed.mean().item()),
            "actor_loss": float(actor_per_seed.mean().item()),
            "q_mean": float(q1_pred.mean().item()),
        }

    @torch.no_grad()
    def act_torch_batch(
        self,
        raw_obs_batch: np.ndarray,
        *,
        seed_idx: int = 0,
        z_samples: np.ndarray | None = None,
    ) -> np.ndarray:
        del z_samples
        s_norm = self.normalizer.transform(np.asarray(raw_obs_batch, dtype=np.float32))
        if s_norm.ndim == 1:
            s_norm = s_norm[None, :]
        t_s = torch.as_tensor(s_norm, dtype=torch.float32, device=self.device)
        t_exp = t_s.unsqueeze(0).expand(self.num_seeds, -1, -1)
        a_all = torch.tanh(self.actor(t_exp))
        return a_all[int(seed_idx)].cpu().numpy().astype(np.float32)

    def export_numpy_policy(self, seed_idx: int = 0) -> NumpyOfflinePolicy:
        layers = self.actor.export_seed_layers(int(seed_idx))
        weights = {f"actor_{k}": v for k, v in layers.items()}
        return NumpyOfflinePolicy(
            {
                "algo": self.algo_name,
                "obs_mean": self.normalizer.mean,
                "obs_std": self.normalizer.std,
                "weights": weights,
            }
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "algo": self.algo_name,
            "seeds": self.seeds,
            "total_it": self.total_it,
            "normalizer": self.normalizer.to_dict(),
            "vf": self.vf.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "q1_target": self.q1_target.state_dict(),
            "q2_target": self.q2_target.state_dict(),
            "actor": self.actor.state_dict(),
            "actor_log_std": self.actor_log_std.detach().cpu(),
            "vf_opt": self.vf_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "actor_sched": self.actor_sched.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.total_it = int(state["total_it"])
        self.normalizer = StateNormalizer.from_dict(state["normalizer"])
        self.vf.load_state_dict(state["vf"])
        self.q1.load_state_dict(state["q1"])
        self.q2.load_state_dict(state["q2"])
        self.q1_target.load_state_dict(state["q1_target"])
        self.q2_target.load_state_dict(state["q2_target"])
        self.actor.load_state_dict(state["actor"])
        with torch.no_grad():
            self.actor_log_std.copy_(state["actor_log_std"].to(self.device))
        self.vf_opt.load_state_dict(state["vf_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.actor_sched.load_state_dict(state["actor_sched"])

    def export_single_seed_state(self, seed_idx: int, step: int) -> dict[str, Any]:
        return {
            "algo": self.algo_name,
            "seed": self.seeds[int(seed_idx)],
            "step": int(step),
            "normalizer": self.normalizer.to_dict(),
            "numpy_weights": self.export_numpy_policy(int(seed_idx)).weights,
        }
