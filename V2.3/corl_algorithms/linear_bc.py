"""Linear Behavioral Cloning (Linear-BC): single-layer `140 -> 1 + tanh` policy + L2 ridge penalty.

Serves as a formal independent linear data-driven baseline (Plan r3 Section 6.3):
    1. End-to-end mini-batch trainer (`LinearBCTrainer`) compatible with the 3-seed vectorized
       GPU pipeline and 16-checkpoint closed-loop evaluation curves.
    2. Exact closed-form ridge solver (`fit_closed_form_ridge_bc`) for fast Stage-3 diagnostics.
"""
from __future__ import annotations

from typing import Any, Sequence
import numpy as np
import torch

from corl_algorithms.common import BatchedMLP, make_adam
from corl_algorithms.numpy_inference import NumpyOfflinePolicy
from offline_interface import StateNormalizer


def fit_closed_form_ridge_bc(
    observations: np.ndarray,
    actions: np.ndarray,
    normalizer: StateNormalizer | None = None,
    *,
    l2_coef: float = 1e-3,
    ridge_lambda: float | None = None,
) -> NumpyOfflinePolicy:
    """Exact damped Gauss-Newton solver for `min_{w,b} E[(tanh(Z w + b) - a)^2] + l2 * ||w||^2`.

    Initializes from bounded action-space Ridge (avoiding `arctanh(+-1)` boundary blow-up) and refines
    in 6 Gauss-Newton steps directly on the squashed MSE objective.
    """
    norm = normalizer or StateNormalizer.fit(observations)
    z = norm.transform(observations).astype(np.float64)
    a_arr = np.asarray(actions, dtype=np.float64)
    if a_arr.ndim == 1:
        a_arr = a_arr[:, None]
    a_arr = np.clip(a_arr, -1.0, 1.0)
    n, d = z.shape
    act_d = a_arr.shape[1]
    reg = float(l2_coef) if ridge_lambda is None else float(ridge_lambda) / max(1.0, float(n))

    z_mean = np.mean(z, axis=0)
    zc = z - z_mean
    gram0 = (zc.T @ zc) / float(n) + reg * np.eye(d, dtype=np.float64)
    eye_d = np.eye(d, dtype=np.float64)

    w_cols = np.empty((d, act_d), dtype=np.float64)
    b_cols = np.empty((act_d,), dtype=np.float64)
    for j in range(act_d):
        a = a_arr[:, j]
        a_mean = float(np.mean(a))
        w = np.linalg.solve(gram0, (zc.T @ (a - a_mean)) / float(n))
        b = float(np.arctanh(np.clip(a_mean, -0.95, 0.95)) - z_mean @ w)
        for _ in range(6):
            u = np.clip(z @ w + b, -8.0, 8.0)
            pred = np.tanh(u)
            res = pred - a
            sech2 = 1.0 - pred * pred
            g_w = (z.T @ (res * sech2)) / float(n) + reg * w
            g_b = float(np.mean(res * sech2))
            w_diag = (sech2 * sech2) / float(n)
            h_ww = (z.T * w_diag) @ z + (reg + 1e-4) * eye_d
            h_wb = np.sum(z * w_diag[:, None], axis=0)
            h_bb = float(np.sum(w_diag)) + 1e-4
            h_full = np.empty((d + 1, d + 1), dtype=np.float64)
            h_full[:d, :d] = h_ww
            h_full[:d, d] = h_wb
            h_full[d, :d] = h_wb
            h_full[d, d] = h_bb
            step = np.linalg.solve(h_full, np.append(g_w, g_b))
            w -= 0.85 * step[:d]
            b -= 0.85 * float(step[d])
        w_cols[:, j] = w
        b_cols[j] = b

    return NumpyOfflinePolicy(
        {
            "algo": "LINEAR_BC",
            "obs_mean": norm.mean,
            "obs_std": norm.std,
            "weights": {
                "actor_w0": w_cols.astype(np.float32),
                "actor_b0": b_cols.astype(np.float32),
                "actor_n_layers": np.array(1, dtype=np.int32),
            },
        }
    )


class LinearBCTrainer:
    algo_name = "LINEAR_BC"

    def __init__(
        self,
        obs_dim: int = 140,
        act_dim: int = 1,
        *,
        seeds: Sequence[int] = (0,),
        normalizer: StateNormalizer,
        device: str = "cuda",
        lr: float = 3e-4,
        l2_coef: float = 1e-4,
        max_steps: int = 80_000,
    ):
        del max_steps
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.seeds = tuple(int(s) for s in seeds)
        self.num_seeds = len(self.seeds)
        self.normalizer = normalizer
        self.device = torch.device(device)
        self.l2_coef = float(l2_coef)

        # Single linear layer: hidden_dims=() -> 140 -> 1 (141 scalar parameters)
        self.actor = BatchedMLP(
            self.num_seeds, self.obs_dim, self.act_dim, hidden_dims=(), seeds=self.seeds
        ).to(self.device)
        self.actor_opt = make_adam(self.actor.parameters(), lr=lr, device=self.device)
        self.total_it = 0

    def train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        self.total_it += 1
        obs = batch["obs"]
        actions = batch["actions"]

        pred = torch.tanh(self.actor(obs))
        per_seed_mse = ((pred - actions) ** 2).mean(dim=(1, 2))
        w0 = self.actor.linears[0].weight
        per_seed_l2 = (w0 ** 2).mean(dim=(1, 2))
        loss = (per_seed_mse + self.l2_coef * per_seed_l2).sum()

        self.actor_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.actor_opt.step()

        return {
            "bc_mse": float(per_seed_mse.mean().item()),
            "w_rms": float(torch.sqrt(per_seed_l2.mean()).item()),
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
