"""Linear-Actor TD3+BC (`LINEAR_TD3_BC`) — Formal End-to-End Linear Offline RL Baseline.

Uses the EXACT same Twin-MLP Critic (`2x256` ReLU) and TD3+BC training objective (`alpha = 2.5`)
as `TD3BCTrainer`, while restricting the Actor strictly to a single linear projection `140 -> 1 + tanh`.
Isolates how much of offline RL's closed-loop gain comes from long-horizon Critic value evaluation vs
nonlinear Actor representation (Plan r3 Section 6.3, zero post-hoc distillation leakage).
"""
from __future__ import annotations

import copy
from typing import Any, Sequence
import numpy as np
import torch

from corl_algorithms.common import BatchedMLP, make_adam, soft_update_module
from corl_algorithms.numpy_inference import NumpyOfflinePolicy
from offline_interface import StateNormalizer


class LinearTD3BCTrainer:
    algo_name = "LINEAR_TD3_BC"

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
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_freq: int = 2,
        alpha: float = 2.5,
        max_steps: int = 80_000,
    ):
        del max_steps
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.seeds = tuple(int(s) for s in seeds)
        self.num_seeds = len(self.seeds)
        self.normalizer = normalizer
        self.device = torch.device(device)

        self.gamma = float(gamma)
        self.tau = float(tau)
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.policy_freq = int(policy_freq)
        self.alpha = float(alpha)

        s_a = [s * 13 + 1 for s in self.seeds]
        s_q1 = [s * 13 + 2 for s in self.seeds]
        s_q2 = [s * 13 + 3 for s in self.seeds]

        # Single linear layer Actor (hidden_dims=()), full nonlinear Twin Critics (256, 256)
        self.actor = BatchedMLP(self.num_seeds, self.obs_dim, self.act_dim, hidden_dims=(), seeds=s_a).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        self.q1 = BatchedMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q1).to(self.device)
        self.q2 = BatchedMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q2).to(self.device)
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)

        self.actor_opt = make_adam(self.actor.parameters(), lr=lr, device=self.device)
        self.critic_opt = make_adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr, device=self.device)

        self.total_it = 0
        self._last_actor_loss = 0.0

    def train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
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
        critic_loss = (q1_mse + q2_mse).sum()

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        if self.total_it % self.policy_freq == 0:
            pi = torch.tanh(self.actor(obs))
            q_pi = self.q1(torch.cat([obs, pi], dim=-1))
            denom = q_pi.abs().mean(dim=(1, 2)).clamp(min=1e-6).detach()
            lmbda = self.alpha / denom
            actor_per_seed = -lmbda * q_pi.mean(dim=(1, 2)) + ((pi - actions) ** 2).mean(dim=(1, 2))
            actor_loss = actor_per_seed.sum()

            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_opt.step()

            soft_update_module(self.q1_target, self.q1, self.tau)
            soft_update_module(self.q2_target, self.q2, self.tau)
            soft_update_module(self.actor_target, self.actor, self.tau)
            self._last_actor_loss = float(actor_per_seed.mean().item())

        return {
            "critic_loss": float((q1_mse + q2_mse).mean().item()),
            "actor_loss": self._last_actor_loss,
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
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "q1_target": self.q1_target.state_dict(),
            "q2_target": self.q2_target.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.total_it = int(state["total_it"])
        self.normalizer = StateNormalizer.from_dict(state["normalizer"])
        self.actor.load_state_dict(state["actor"])
        self.actor_target.load_state_dict(state["actor_target"])
        self.q1.load_state_dict(state["q1"])
        self.q2.load_state_dict(state["q2"])
        self.q1_target.load_state_dict(state["q1_target"])
        self.q2_target.load_state_dict(state["q2_target"])
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])

    def export_single_seed_state(self, seed_idx: int, step: int) -> dict[str, Any]:
        return {
            "algo": self.algo_name,
            "seed": self.seeds[int(seed_idx)],
            "step": int(step),
            "normalizer": self.normalizer.to_dict(),
            "numpy_weights": self.export_numpy_policy(int(seed_idx)).weights,
        }
