"""Conservative Q-Learning (CQL) — aligned with CORL `cql.py` (Kumar et al. 2020).

V2 Upgrade (Plan r3 Section 7.3):
    - Enables CORL's native Lagrange adaptive conservative weight (`cql_lagrange = True`,
      `cql_target_action_gap = 5.0`) by default to prevent fixed-alpha Q-value collapse under
      bounded industrial rewards `R_k in [-3, 1]` (`Q in [-100, +33]`).
    - Note on `cql_target_action_gap = 5.0`: unnormalized IS `logsumexp` over `3 * 10 = 30` samples
      across `[-1, 1]` (measure 2) has an exact zero-overestimation baseline offset of `ln(60) = 4.094`,
      so `5.0` corresponds to a net action gap budget of `~0.91` Q-units (`~1` step reward).
    - Also supports `cql_lagrange = False` (`algo_name = "CQL_FIXED"`, fixed `cql_alpha = 1.0`) for
      single-seed ablation comparison.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from corl_algorithms.common import BatchedMLP, make_adam, soft_update_module
from corl_algorithms.numpy_inference import NumpyOfflinePolicy
from offline_interface import StateNormalizer

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


class CQLTrainer:
    def __init__(
        self,
        obs_dim: int = 140,
        act_dim: int = 1,
        *,
        seeds: Sequence[int] = (0,),
        normalizer: StateNormalizer,
        device: str = "cuda",
        policy_lr: float = 3e-5,
        qf_lr: float = 3e-4,
        gamma: float = 0.97,
        tau: float = 0.005,
        cql_alpha: float = 1.0,
        cql_lagrange: bool = True,
        cql_target_action_gap: float | None = None,
        cql_n_actions: int = 10,
        cql_temp: float = 1.0,
        target_entropy: float | None = None,
        algo_name_override: str | None = None,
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
        self.cql_alpha = float(cql_alpha)
        self.cql_lagrange = bool(cql_lagrange)
        # Preserve identical ~0.91 net Q-gap budget across action dimensions (measure 2^act_dim)
        default_gap = 5.0 + float(self.act_dim - 1) * math.log(2.0)
        self.cql_target_action_gap = float(default_gap if cql_target_action_gap is None else cql_target_action_gap)
        self.cql_n_actions = int(cql_n_actions)
        self.cql_temp = float(cql_temp)
        self.target_entropy = float(-float(self.act_dim) if target_entropy is None else target_entropy)
        self.algo_name = algo_name_override or ("CQL" if self.cql_lagrange else "CQL_FIXED")

        s_a = [s * 17 + 1 for s in self.seeds]
        s_q1 = [s * 17 + 2 for s in self.seeds]
        s_q2 = [s * 17 + 3 for s in self.seeds]

        self.actor = BatchedMLP(self.num_seeds, self.obs_dim, 2 * self.act_dim, (256, 256), seeds=s_a).to(self.device)
        self.q1 = BatchedMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q1).to(self.device)
        self.q2 = BatchedMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q2).to(self.device)
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)

        self.log_alpha_ent = nn.Parameter(torch.zeros((self.num_seeds, 1, 1), dtype=torch.float32, device=self.device))
        self.log_alpha_prime = nn.Parameter(torch.zeros((self.num_seeds,), dtype=torch.float32, device=self.device))

        self.actor_opt = make_adam(self.actor.parameters(), lr=policy_lr, device=self.device)
        self.critic_opt = make_adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=qf_lr, device=self.device)
        self.alpha_opt = make_adam([self.log_alpha_ent], lr=policy_lr, device=self.device)
        self.alpha_prime_opt = make_adam([self.log_alpha_prime], lr=qf_lr, device=self.device)
        self.total_it = 0

    def _sample_policy(self, obs: torch.Tensor, n_samples: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.actor(obs)
        mu, log_std = torch.chunk(raw, 2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)

        if n_samples is not None:
            mu = mu.unsqueeze(2).expand(-1, -1, int(n_samples), -1)
            log_std = log_std.unsqueeze(2).expand(-1, -1, int(n_samples), -1)
            std = std.unsqueeze(2).expand(-1, -1, int(n_samples), -1)

        u = mu + std * torch.randn_like(std)
        a = torch.tanh(u)

        log_p_u = -0.5 * (((u - mu) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        log_pi = (log_p_u - log_det).sum(dim=-1, keepdim=True)
        return a, log_pi

    def train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        self.total_it += 1
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        not_done = batch["not_done"]
        bsz = obs.shape[1]
        n_act = self.cql_n_actions

        # 1. Policy & entropy temperature update
        pi_a, log_pi = self._sample_policy(obs, n_samples=None)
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
        self.actor_opt.step()

        # 2. Bellman backup + Conservative Q-Learning IS LogSumExp penalty
        with torch.no_grad():
            next_a, _ = self._sample_policy(next_obs, n_samples=None)
            sa_next = torch.cat([next_obs, next_a], dim=-1)
            target_q = torch.minimum(self.q1_target(sa_next), self.q2_target(sa_next))
            td_target = rewards + self.gamma * not_done * target_q

        sa_data = torch.cat([obs, actions], dim=-1)
        q1_data = self.q1(sa_data)
        q2_data = self.q2(sa_data)
        bellman_q1 = ((q1_data - td_target) ** 2).mean(dim=(1, 2))
        bellman_q2 = ((q2_data - td_target) ** 2).mean(dim=(1, 2))

        rand_a = torch.empty((self.num_seeds, bsz, n_act, self.act_dim), dtype=torch.float32, device=self.device).uniform_(-1.0, 1.0)
        cur_a, cur_log_pi = self._sample_policy(obs, n_samples=n_act)
        nxt_a, nxt_log_pi = self._sample_policy(next_obs, n_samples=n_act)

        obs_rep = obs.unsqueeze(2).expand(-1, -1, n_act, -1)
        sa_rand = torch.cat([obs_rep, rand_a], dim=-1)
        sa_cur = torch.cat([obs_rep, cur_a.detach()], dim=-1)
        sa_nxt = torch.cat([obs_rep, nxt_a.detach()], dim=-1)

        rand_density = self.act_dim * math.log(0.5)
        q1_cat = torch.cat(
            [
                self.q1(sa_rand) - rand_density,
                self.q1(sa_cur) - cur_log_pi.detach(),
                self.q1(sa_nxt) - nxt_log_pi.detach(),
            ],
            dim=2,
        )
        q2_cat = torch.cat(
            [
                self.q2(sa_rand) - rand_density,
                self.q2(sa_cur) - cur_log_pi.detach(),
                self.q2(sa_nxt) - nxt_log_pi.detach(),
            ],
            dim=2,
        )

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
        self.critic_opt.step()

        soft_update_module(self.q1_target, self.q1, self.tau)
        soft_update_module(self.q2_target, self.q2, self.tau)

        return {
            "critic_loss": float(qf_per_seed.mean().item()),
            "cql_diff": float(cql_q1.mean().item()),
            "cql_alpha_eff": float(eff_alpha.mean().item()),
            "actor_loss": float(actor_per_seed.mean().item()),
            "q_mean": float(q1_data.mean().item()),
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
        mu, _ = torch.chunk(self.actor(t_exp), 2, dim=-1)
        a_all = torch.tanh(mu)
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
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "q1_target": self.q1_target.state_dict(),
            "q2_target": self.q2_target.state_dict(),
            "log_alpha_ent": self.log_alpha_ent.detach().cpu(),
            "log_alpha_prime": self.log_alpha_prime.detach().cpu(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
            "alpha_prime_opt": self.alpha_prime_opt.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.total_it = int(state["total_it"])
        self.normalizer = StateNormalizer.from_dict(state["normalizer"])
        self.actor.load_state_dict(state["actor"])
        self.q1.load_state_dict(state["q1"])
        self.q2.load_state_dict(state["q2"])
        self.q1_target.load_state_dict(state["q1_target"])
        self.q2_target.load_state_dict(state["q2_target"])
        with torch.no_grad():
            self.log_alpha_ent.copy_(state["log_alpha_ent"].to(self.device))
            if "log_alpha_prime" in state:
                self.log_alpha_prime.copy_(state["log_alpha_prime"].to(self.device))
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])
        self.alpha_opt.load_state_dict(state["alpha_opt"])
        if "alpha_prime_opt" in state:
            self.alpha_prime_opt.load_state_dict(state["alpha_prime_opt"])

    def export_single_seed_state(self, seed_idx: int, step: int) -> dict[str, Any]:
        return {
            "algo": self.algo_name,
            "seed": self.seeds[int(seed_idx)],
            "step": int(step),
            "normalizer": self.normalizer.to_dict(),
            "numpy_weights": self.export_numpy_policy(int(seed_idx)).weights,
        }
