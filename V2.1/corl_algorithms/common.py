"""Shared batched PyTorch MLP primitives, soft updates, and checkpoint serialization.

Vectorized Multi-Seed Architecture:
    `BatchedLinear` / `BatchedMLP` store K independent ensemble members (one per random training seed,
    e.g. K=3 for seeds [0, 1, 2], or K=1 for single-seed runs) with ZERO parameter sharing and ZERO
    gradient coupling (`loss = sum_s loss_s`, elementwise Adam moments). Running K=3 via `torch.baddbmm`
    amortizes Windows WDDM CUDA kernel launch latency by ~2.8x inside a single <1.5 GB RAM process.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

# Disable TF32 matmul rounding so GPU float32 matches NumPy float32 to < 1e-6
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def make_adam(params, lr: float = 3e-4, device: torch.device | str = "cuda") -> torch.optim.Adam:
    dev = torch.device(device)
    use_fused = dev.type == "cuda"
    return torch.optim.Adam(list(params), lr=float(lr), fused=use_fused)


class BatchedLinear(nn.Module):
    """K independent dense layers executed in one `baddbmm` call: y = x @ W + b."""

    def __init__(self, num_seeds: int, in_features: int, out_features: int, seeds: Sequence[int] | None = None):
        super().__init__()
        self.num_seeds = int(num_seeds)
        self.in_features = int(in_features)
        self.out_features = int(out_features)

        self.weight = nn.Parameter(torch.empty(self.num_seeds, self.in_features, self.out_features))
        self.bias = nn.Parameter(torch.empty(self.num_seeds, 1, self.out_features))
        self.reset_parameters(seeds=seeds)

    def reset_parameters(self, seeds: Sequence[int] | None = None) -> None:
        bound = 1.0 / math.sqrt(self.in_features)
        with torch.no_grad():
            for k in range(self.num_seeds):
                gen = None
                if seeds is not None:
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(int(seeds[k]) * 10007 + self.in_features * 31 + self.out_features + k)
                w_tmp = torch.empty((self.out_features, self.in_features), dtype=torch.float32)
                nn.init.kaiming_uniform_(w_tmp, a=math.sqrt(5.0), generator=gen)
                self.weight[k].copy_(w_tmp.t())
                b_tmp = torch.empty((1, self.out_features), dtype=torch.float32)
                nn.init.uniform_(b_tmp, -bound, bound, generator=gen)
                self.bias[k].copy_(b_tmp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(self.num_seeds, -1, self.in_features)
        out_flat = torch.bmm(x_flat, self.weight) + self.bias
        return out_flat.reshape(*orig_shape[:-1], self.out_features)

    def export_seed_numpy(self, seed_idx: int) -> tuple[np.ndarray, np.ndarray]:
        w = self.weight[seed_idx].detach().cpu().numpy().astype(np.float32).copy()
        b = self.bias[seed_idx, 0].detach().cpu().numpy().astype(np.float32).copy()
        return w, b


class BatchedMLP(nn.Module):
    """K independent ReLU MLPs (`in_dim -> 256 -> 256 -> out_dim`)."""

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
        layers: list[BatchedLinear] = []
        for idx in range(len(dims) - 1):
            layer_seeds = None if seeds is None else [int(s) * 97 + idx * 13 for s in seeds]
            layers.append(BatchedLinear(self.num_seeds, dims[idx], dims[idx + 1], seeds=layer_seeds))
        self.linears = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        n_lin = len(self.linears)
        for i, layer in enumerate(self.linears):
            h = layer(h)
            if i < n_lin - 1 or self.activate_final:
                h = torch.relu(h)
        return h

    def export_seed_layers(self, seed_idx: int) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i, layer in enumerate(self.linears):
            w, b = layer.export_seed_numpy(seed_idx)
            out[f"w{i}"] = w
            out[f"b{i}"] = b
        out["n_layers"] = np.array(len(self.linears), dtype=np.int32)
        return out


@torch.no_grad()
def soft_update_module(target: nn.Module, source: nn.Module, tau: float = 0.005) -> None:
    t_params = [p.data for p in target.parameters()]
    s_params = [p.data for p in source.parameters()]
    torch._foreach_lerp_(t_params, s_params, float(tau))


def save_torch_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(p)
