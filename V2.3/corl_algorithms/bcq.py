"""Batch-Constrained deep Q-learning (BCQ) — aligned with Fujimoto et al. (ICML 2019 `sfujim/BCQ`).

Hyperparameters (V3.1 Section III.6):
    - Conditional VAE: `latent_dim = 2` (2 * act_dim), `kl_weight = 0.5`, latent clip `[-0.5, 0.5]`.
    - Perturbation actor: `phi = 0.05`.
    - Soft-minimum target Q (`lmbda = 0.75`) over `n_target_candidates = 10` samples.
    - Closed-loop inference over `n_eval_candidates = 100` samples maximizing `Q1(s, a)`.
"""
from __future__ import annotations

import copy
from typing import Any, Sequence
import numpy as np
import torch

from corl_algorithms.common import BatchedLinear, BatchedMLP, make_adam, soft_update_module
from corl_algorithms.numpy_inference import NumpyOfflinePolicy
from offline_interface import StateNormalizer


class BCQTrainer:
    algo_name = "BCQ"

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
        latent_dim: int | None = None,
        kl_weight: float = 0.5,
        phi: float = 0.05,
        lmbda: float = 0.75,
        n_target_candidates: int = 10,
        n_eval_candidates: int = 100,
        max_steps: int = 200_000,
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

        # Conditional VAE (2x256 ReLU trunk on both encoder and decoder)
        self.vae_enc_trunk = BatchedMLP(
            self.num_seeds, self.obs_dim + self.act_dim, 256, hidden_dims=(256,), seeds=s_enc, activate_final=True
        ).to(self.device)
        self.vae_enc_mean = BatchedLinear(self.num_seeds, 256, self.latent_dim, seeds=s_em).to(self.device)
        self.vae_enc_log_std = BatchedLinear(self.num_seeds, 256, self.latent_dim, seeds=s_es).to(self.device)
        self.vae_dec = BatchedMLP(
            self.num_seeds, self.obs_dim + self.latent_dim, self.act_dim, hidden_dims=(256, 256), seeds=s_dec
        ).to(self.device)

        # Perturbation network & Twin Critics
        self.pert_net = BatchedMLP(
            self.num_seeds, self.obs_dim + self.act_dim, self.act_dim, hidden_dims=(256, 256), seeds=s_p
        ).to(self.device)
        self.pert_target = copy.deepcopy(self.pert_net)

        self.q1 = BatchedMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q1).to(self.device)
        self.q2 = BatchedMLP(self.num_seeds, self.obs_dim + self.act_dim, 1, (256, 256), seeds=s_q2).to(self.device)
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)

        vae_params = (
            list(self.vae_enc_trunk.parameters())
            + list(self.vae_enc_mean.parameters())
            + list(self.vae_enc_log_std.parameters())
            + list(self.vae_dec.parameters())
        )
        self.vae_opt = make_adam(vae_params, lr=lr, device=self.device)
        self.pert_opt = make_adam(self.pert_net.parameters(), lr=lr, device=self.device)
        self.critic_opt = make_adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr, device=self.device)
        self.total_it = 0

    def train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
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
        self.vae_opt.step()

        # 2. Critic update with 10 VAE+target-perturbation candidates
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
        self.critic_opt.step()

        # 3. Perturbation actor update
        with torch.no_grad():
            z_p = torch.randn((self.num_seeds, bsz, self.latent_dim), dtype=torch.float32, device=self.device).clamp(-0.5, 0.5)
            a_vae_p = torch.tanh(self.vae_dec(torch.cat([obs, z_p], dim=-1)))
        xi_p = self.phi * torch.tanh(self.pert_net(torch.cat([obs, a_vae_p], dim=-1)))
        a_pert = (a_vae_p + xi_p).clamp(-1.0, 1.0)
        pert_per_seed = -self.q1(torch.cat([obs, a_pert], dim=-1)).mean(dim=(1, 2))

        self.pert_opt.zero_grad(set_to_none=True)
        pert_per_seed.sum().backward()
        self.pert_opt.step()

        soft_update_module(self.q1_target, self.q1, self.tau)
        soft_update_module(self.q2_target, self.q2, self.tau)
        soft_update_module(self.pert_target, self.pert_net, self.tau)

        return {
            "vae_loss": float(vae_per_seed.mean().item()),
            "critic_loss": float(qf_per_seed.mean().item()),
            "actor_loss": float(pert_per_seed.mean().item()),
            "q_mean": float(q1_pred.mean().item()),
        }

    @torch.no_grad()
    def forward_candidates_torch(
        self,
        raw_obs_batch: np.ndarray,
        *,
        seed_idx: int = 0,
        z_samples: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_norm = self.normalizer.transform(np.asarray(raw_obs_batch, dtype=np.float32))
        if s_norm.ndim == 1:
            s_norm = s_norm[None, :]
        bsz = s_norm.shape[0]
        t_s = torch.as_tensor(s_norm, dtype=torch.float32, device=self.device)
        t_z_single = torch.as_tensor(np.asarray(z_samples, dtype=np.float32), device=self.device).clamp(-0.5, 0.5)
        n_cand = t_z_single.shape[1]
        t_z = t_z_single.unsqueeze(0).expand(self.num_seeds, -1, -1, -1)

        s_rep = t_s.unsqueeze(0).unsqueeze(2).expand(self.num_seeds, bsz, n_cand, self.obs_dim)
        a_vae = torch.tanh(self.vae_dec(torch.cat([s_rep, t_z], dim=-1)))
        xi = self.phi * torch.tanh(self.pert_net(torch.cat([s_rep, a_vae], dim=-1)))
        a_cand = (a_vae + xi).clamp(-1.0, 1.0)
        q1_vals = self.q1(torch.cat([s_rep, a_cand], dim=-1))[..., 0]

        k = int(seed_idx)
        best_idx = torch.argmax(q1_vals[k], dim=1)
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
        s_norm = self.normalizer.transform(np.asarray(raw_obs_batch, dtype=np.float32))
        if s_norm.ndim == 1:
            s_norm = s_norm[None, :]
        bsz = s_norm.shape[0]
        t_s = torch.as_tensor(s_norm, dtype=torch.float32, device=self.device)

        if z_samples is not None:
            t_z_single = torch.as_tensor(np.asarray(z_samples, dtype=np.float32), device=self.device).clamp(-0.5, 0.5)
            n_cand = t_z_single.shape[1]
            t_z = t_z_single.unsqueeze(0).expand(self.num_seeds, -1, -1, -1)
        else:
            n_cand = self.n_eval_candidates
            t_z = torch.randn((self.num_seeds, bsz, n_cand, self.latent_dim), dtype=torch.float32, device=self.device).clamp(-0.5, 0.5)

        s_rep = t_s.unsqueeze(0).unsqueeze(2).expand(self.num_seeds, bsz, n_cand, self.obs_dim)
        a_vae = torch.tanh(self.vae_dec(torch.cat([s_rep, t_z], dim=-1)))
        xi = self.phi * torch.tanh(self.pert_net(torch.cat([s_rep, a_vae], dim=-1)))
        a_cand = (a_vae + xi).clamp(-1.0, 1.0)
        q1_vals = self.q1(torch.cat([s_rep, a_cand], dim=-1))[..., 0]

        k = int(seed_idx)
        best_idx = torch.argmax(q1_vals[k], dim=1)
        chosen = a_cand[k, torch.arange(bsz, device=self.device), best_idx, :]
        return chosen.cpu().numpy().astype(np.float32)

    def export_numpy_policy(self, seed_idx: int = 0) -> NumpyOfflinePolicy:
        k = int(seed_idx)
        weights: dict[str, np.ndarray] = {}
        for name, v in self.vae_dec.export_seed_layers(k).items():
            weights[f"vae_dec_{name}"] = v
        for name, v in self.pert_net.export_seed_layers(k).items():
            weights[f"pert_{name}"] = v
        for name, v in self.q1.export_seed_layers(k).items():
            weights[f"q1_{name}"] = v

        return NumpyOfflinePolicy(
            {
                "algo": self.algo_name,
                "obs_mean": self.normalizer.mean,
                "obs_std": self.normalizer.std,
                "bcq_phi": self.phi,
                "bcq_latent_dim": self.latent_dim,
                "bcq_n_candidates": self.n_eval_candidates,
                "weights": weights,
            }
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "algo": self.algo_name,
            "seeds": self.seeds,
            "total_it": self.total_it,
            "normalizer": self.normalizer.to_dict(),
            "vae_enc_trunk": self.vae_enc_trunk.state_dict(),
            "vae_enc_mean": self.vae_enc_mean.state_dict(),
            "vae_enc_log_std": self.vae_enc_log_std.state_dict(),
            "vae_dec": self.vae_dec.state_dict(),
            "pert_net": self.pert_net.state_dict(),
            "pert_target": self.pert_target.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "q1_target": self.q1_target.state_dict(),
            "q2_target": self.q2_target.state_dict(),
            "vae_opt": self.vae_opt.state_dict(),
            "pert_opt": self.pert_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.total_it = int(state["total_it"])
        self.normalizer = StateNormalizer.from_dict(state["normalizer"])
        self.vae_enc_trunk.load_state_dict(state["vae_enc_trunk"])
        self.vae_enc_mean.load_state_dict(state["vae_enc_mean"])
        self.vae_enc_log_std.load_state_dict(state["vae_enc_log_std"])
        self.vae_dec.load_state_dict(state["vae_dec"])
        self.pert_net.load_state_dict(state["pert_net"])
        self.pert_target.load_state_dict(state["pert_target"])
        self.q1.load_state_dict(state["q1"])
        self.q2.load_state_dict(state["q2"])
        self.q1_target.load_state_dict(state["q1_target"])
        self.q2_target.load_state_dict(state["q2_target"])
        self.vae_opt.load_state_dict(state["vae_opt"])
        self.pert_opt.load_state_dict(state["pert_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])

    def export_single_seed_state(self, seed_idx: int, step: int) -> dict[str, Any]:
        return {
            "algo": self.algo_name,
            "seed": self.seeds[int(seed_idx)],
            "step": int(step),
            "normalizer": self.normalizer.to_dict(),
            "numpy_weights": self.export_numpy_policy(int(seed_idx)).weights,
        }
