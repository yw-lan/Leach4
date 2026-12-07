"""Pure-NumPy zero-PyTorch policy inference for closed-loop subprocess evaluation.

Supports all offline RL & linear data-driven algorithms:
    - BC, LINEAR_BC, TD3_BC, LINEAR_TD3_BC, IQL : Deterministic MLP/Linear forward (`tanh` in [-1, 1]).
    - CQL, CQL_FIXED                            : Tanh-Gaussian mean forward (`tanh(mu)` in [-1, 1]).
    - BCQ                                       : Conditional VAE decode (100 candidates) + perturbation
                                                  network (`phi * tanh(...)`) + `Q1` argmax selection.

HARDWARE GUARDRAIL:
    Never import `torch` in this file! Every subprocess worker loads lightweight `.npz` or `dict`
    float32 arrays (~300 KB) and executes pure BLAS matrix multiplications.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np


def _mlp_forward_np(x: np.ndarray, prefix_dict: dict[str, np.ndarray], prefix: str = "") -> np.ndarray:
    n_layers = int(prefix_dict[f"{prefix}n_layers"])
    h = np.asarray(x, dtype=np.float32)
    for i in range(n_layers):
        w = prefix_dict[f"{prefix}w{i}"]
        b = prefix_dict[f"{prefix}b{i}"]
        h = h @ w + b
        if i < n_layers - 1:
            h = np.maximum(h, np.float32(0.0))
    return h


class NumpyOfflinePolicy:
    """Standalone pure-NumPy inference policy with embedded Z-score StateNormalizer."""

    def __init__(self, payload: dict[str, Any]):
        self.algo: str = str(payload["algo"])
        self.obs_mean: np.ndarray = np.asarray(payload["obs_mean"], dtype=np.float32)
        self.obs_std: np.ndarray = np.asarray(payload["obs_std"], dtype=np.float32)
        self.weights: dict[str, np.ndarray] = {
            k: np.asarray(v) for k, v in payload["weights"].items()
        }
        self.bcq_phi: float = float(payload.get("bcq_phi", 0.05))
        self.bcq_latent_dim: int = int(payload.get("bcq_latent_dim", 2))
        self.bcq_n_candidates: int = int(payload.get("bcq_n_candidates", 100))
        self.rng = np.random.default_rng(0)

    def reset_rng(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))

    def save_npz(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        flat: dict[str, Any] = {
            "__algo": np.array(self.algo),
            "__obs_mean": self.obs_mean,
            "__obs_std": self.obs_std,
            "__bcq_phi": np.array(self.bcq_phi, dtype=np.float32),
            "__bcq_latent_dim": np.array(self.bcq_latent_dim, dtype=np.int32),
            "__bcq_n_candidates": np.array(self.bcq_n_candidates, dtype=np.int32),
        }
        for k, v in self.weights.items():
            flat[f"w__{k}"] = v
        tmp = p.with_name(p.stem + "_tmp.npz")
        np.savez(tmp, **flat)
        tmp.replace(p)
        return p

    @classmethod
    def load_npz(cls, path: str | Path) -> "NumpyOfflinePolicy":
        with np.load(path, allow_pickle=False) as z:
            weights = {k[3:]: z[k] for k in z.files if k.startswith("w__")}
            payload = {
                "algo": str(z["__algo"].item()),
                "obs_mean": z["__obs_mean"],
                "obs_std": z["__obs_std"],
                "bcq_phi": float(z["__bcq_phi"].item()),
                "bcq_latent_dim": int(z["__bcq_latent_dim"].item()),
                "bcq_n_candidates": int(z["__bcq_n_candidates"].item()),
                "weights": weights,
            }
        return cls(payload)

    def forward_bcq_candidates(self, raw_obs_batch: np.ndarray, z_samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_raw = np.asarray(raw_obs_batch, dtype=np.float32)
        if s_raw.ndim == 1:
            s_raw = s_raw[None, :]
        s_norm = ((s_raw - self.obs_mean) / self.obs_std).astype(np.float32)
        bsz = s_norm.shape[0]
        z = np.clip(np.asarray(z_samples, dtype=np.float32), np.float32(-0.5), np.float32(0.5))
        n_cand = z.shape[1]

        s_rep = np.broadcast_to(s_norm[:, None, :], (bsz, n_cand, s_norm.shape[1])).copy()
        dec_in = np.concatenate([s_rep, z], axis=-1)
        a_vae = np.tanh(_mlp_forward_np(dec_in, self.weights, prefix="vae_dec_"))

        pert_in = np.concatenate([s_rep, a_vae], axis=-1)
        xi = np.float32(self.bcq_phi) * np.tanh(_mlp_forward_np(pert_in, self.weights, prefix="pert_"))
        a_cand = np.clip(a_vae + xi, np.float32(-1.0), np.float32(1.0))

        q_in = np.concatenate([s_rep, a_cand], axis=-1)
        q1_vals = _mlp_forward_np(q_in, self.weights, prefix="q1_")[..., 0]
        best_idx = np.argmax(q1_vals, axis=1)
        chosen = a_cand[np.arange(bsz), best_idx, :].astype(np.float32)
        return a_cand.astype(np.float32), q1_vals.astype(np.float32), chosen

    def act_batch(self, raw_obs_batch: np.ndarray, *, z_samples: np.ndarray | None = None) -> np.ndarray:
        """Compute normalized actions in [-1, 1] for `raw_obs_batch` of shape (B, 140)."""
        s_raw = np.asarray(raw_obs_batch, dtype=np.float32)
        if s_raw.ndim == 1:
            s_raw = s_raw[None, :]
        s_norm = ((s_raw - self.obs_mean) / self.obs_std).astype(np.float32)
        bsz = s_norm.shape[0]

        if self.algo in ("BC", "LINEAR_BC", "TD3_BC", "LINEAR_TD3_BC", "IQL"):
            pre = _mlp_forward_np(s_norm, self.weights, prefix="actor_")
            return np.tanh(pre).astype(np.float32)

        if self.algo in ("CQL", "CQL_FIXED", "CQL_MILD", "OFFLINE_SAC"):
            out = _mlp_forward_np(s_norm, self.weights, prefix="actor_")
            act_d = max(1, out.shape[1] // 2)
            mu = out[:, :act_d]
            return np.tanh(mu).astype(np.float32)

        if self.algo == "BCQ":
            n_cand = self.bcq_n_candidates
            if z_samples is not None:
                z = np.clip(np.asarray(z_samples, dtype=np.float32), np.float32(-0.5), np.float32(0.5))
                n_cand = z.shape[1]
            else:
                z_raw = self.rng.standard_normal((bsz, n_cand, self.bcq_latent_dim), dtype=np.float32)
                z = np.clip(z_raw, np.float32(-0.5), np.float32(0.5))

            s_rep = np.broadcast_to(s_norm[:, None, :], (bsz, n_cand, s_norm.shape[1])).copy()
            dec_in = np.concatenate([s_rep, z], axis=-1)
            a_vae = np.tanh(_mlp_forward_np(dec_in, self.weights, prefix="vae_dec_"))

            pert_in = np.concatenate([s_rep, a_vae], axis=-1)
            xi = np.float32(self.bcq_phi) * np.tanh(_mlp_forward_np(pert_in, self.weights, prefix="pert_"))
            a_cand = np.clip(a_vae + xi, np.float32(-1.0), np.float32(1.0))

            q_in = np.concatenate([s_rep, a_cand], axis=-1)
            q1_vals = _mlp_forward_np(q_in, self.weights, prefix="q1_")[..., 0]
            best_idx = np.argmax(q1_vals, axis=1)
            return a_cand[np.arange(bsz), best_idx, :].astype(np.float32)

        raise ValueError(f"Unsupported algorithm in NumpyOfflinePolicy: {self.algo}")

    def act_single(self, raw_obs_flat: np.ndarray) -> float:
        out = self.act_batch(np.asarray(raw_obs_flat, dtype=np.float32)[None, :])
        return float(out[0, 0])

    def act_vec(self, raw_obs_flat: np.ndarray) -> np.ndarray:
        out = self.act_batch(np.asarray(raw_obs_flat, dtype=np.float32)[None, :])
        return out[0].astype(np.float32)
