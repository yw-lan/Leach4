"""Behavioral Cloning (BC) — aligned with CORL `any_percent_bc.py` (constant lr = 3e-4, Tanh MLP)."""
from __future__ import annotations

from typing import Any, Sequence
import numpy as np
import torch

from corl_algorithms.common import BatchedMLP, make_adam
from corl_algorithms.numpy_inference import NumpyOfflinePolicy
from offline_interface import StateNormalizer


class BCTrainer:
    algo_name = "BC"

    def __init__(
        self,
        obs_dim: int = 140,
        act_dim: int = 1,
        *,
        seeds: Sequence[int] = (0,),
        normalizer: StateNormalizer,
        device: str = "cuda",
        lr: float = 3e-4,
        max_steps: int = 200_000,
    ):
        del max_steps
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.seeds = tuple(int(s) for s in seeds)
        self.num_seeds = len(self.seeds)
        self.normalizer = normalizer
        self.device = torch.device(device)

        self.actor = BatchedMLP(self.num_seeds, self.obs_dim, self.act_dim, hidden_dims=(256, 256), seeds=self.seeds).to(self.device)
        self.actor_opt = make_adam(self.actor.parameters(), lr=lr, device=self.device)
        self.total_it = 0

    def train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        self.total_it += 1
        obs = batch["obs"]
        actions = batch["actions"]

        pred = torch.tanh(self.actor(obs))
        per_seed_mse = ((pred - actions) ** 2).mean(dim=(1, 2))
        loss = per_seed_mse.sum()

        self.actor_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.actor_opt.step()

        return {"bc_mse": float(per_seed_mse.mean().item())}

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
            "actor_opt": self.actor_opt.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.total_it = int(state["total_it"])
        self.normalizer = StateNormalizer.from_dict(state["normalizer"])
        self.actor.load_state_dict(state["actor"])
        self.actor_opt.load_state_dict(state["actor_opt"])

    def export_single_seed_state(self, seed_idx: int, step: int) -> dict[str, Any]:
        return {
            "algo": self.algo_name,
            "seed": self.seeds[int(seed_idx)],
            "step": int(step),
            "normalizer": self.normalizer.to_dict(),
            "numpy_weights": self.export_numpy_policy(int(seed_idx)).weights,
        }
