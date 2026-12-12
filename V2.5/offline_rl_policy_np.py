"""Zero-PyTorch pure-NumPy inference & parallel 120h closed-loop evaluator for V2.2-2D Offline RL baselines.

Supports all 5 unified `42D LayerNorm-MLP + Delta(±15 m3/h)` pure baselines plus the `raw160_abs` ablation:
    - BC, TD3_BC, IQL, IQL_RAW160_ABS : Deterministic `tanh(LayerNorm-MLP(s))`
    - CQL                             : Squashed-Gaussian deterministic mean `tanh(mu(s))`
    - BCQ                             : Conditional VAE decode (100 candidates) + perturbation (`phi * tanh`) + Q1 argmax

HARDWARE GUARDRAIL:
    NEVER import `torch` in this file! Windows `ProcessPoolExecutor` spawned CPU workers import this
    module and execute 120h closed-loop rollouts with ZERO CUDA context overhead.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from pathlib import Path
from typing import Any
import numpy as np

from baseline_controllers import OffLogLimsSimulatorV25
from bc_features import (
    FA1_BOUNDS,
    FA2_BOUNDS,
    FA2_ZERO_SEAT_M3H,
    compute_valve_texture_metrics,
    extract_causal_fa_base,
    extract_delay_physics_features,
    reconstruct_fa_cmd,
)
from config import make_v22_2d_config, make_v25_2d_config
from multi_rate_env import (
    MultiRateLeachEnv,
    action_to_fa2d_cmd,
    evaluate_5min_episode_metrics,
)

DELTA_RL_MAX_M3H: float = 15.0


def _silu_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, np.float32(-60.0), np.float32(60.0))
    return (x / (np.float32(1.0) + np.exp(-xc))).astype(np.float32)


def _layernorm_np(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True, dtype=np.float32)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True, dtype=np.float32)
    return (((x - mean) / np.sqrt(var + np.float32(eps))) * g + b).astype(np.float32)


def _ln_mlp_forward_np(x: np.ndarray, weights: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    """Exact NumPy equivalent of `BatchedLayerNormMLP` (`Linear -> LayerNorm -> SiLU` per hidden layer)."""
    n_layers = int(weights[f"{prefix}n_layers"])
    act_final = bool(int(weights.get(f"{prefix}activate_final", 0)))
    h = np.asarray(x, dtype=np.float32)
    for i in range(n_layers):
        w = weights[f"{prefix}w{i}"]
        b = weights[f"{prefix}b{i}"]
        h = (h @ w + b).astype(np.float32)
        if i < n_layers - 1 or act_final:
            g = weights[f"{prefix}ln_g{i}"]
            beta = weights[f"{prefix}ln_b{i}"]
            h = _silu_np(_layernorm_np(h, g, beta))
    return h


class DeltaRLNumpyPolicy:
    """Standalone pure-NumPy inference policy for `BC / IQL / TD3_BC / CQL / BCQ / IQL_RAW160_ABS`."""

    def __init__(self, payload: dict[str, Any]):
        self.algo: str = str(payload["algo"])
        self.feature_mode: str = str(payload["feature_mode"])  # "phys42_delta" | "raw160_delta" | "raw160_abs"
        self.state_mean: np.ndarray = np.asarray(payload["state_mean"], dtype=np.float32)
        self.state_std: np.ndarray = np.asarray(payload["state_std"], dtype=np.float32)
        self.delta_max_m3h: float = float(payload.get("delta_max_m3h", DELTA_RL_MAX_M3H))
        self.gamma_m: float = float(payload["gamma_m"])
        self.k_sup: float = float(payload["k_sup"])
        self.k_mix: float = float(payload["k_mix"])
        self.bcq_phi: float = float(payload.get("bcq_phi", 0.05))
        self.bcq_latent_dim: int = int(payload.get("bcq_latent_dim", 4))
        self.bcq_n_candidates: int = int(payload.get("bcq_n_candidates", 100))
        self.weights: dict[str, np.ndarray] = {
            k: np.asarray(v) for k, v in payload["weights"].items()
        }
        self.rng = np.random.default_rng(0)

    def reset_rng(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(int(seed))

    def save_npz(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        flat: dict[str, Any] = {
            "__algo": np.array(self.algo),
            "__feature_mode": np.array(self.feature_mode),
            "__state_mean": self.state_mean,
            "__state_std": self.state_std,
            "__delta_max_m3h": np.array(self.delta_max_m3h, dtype=np.float32),
            "__gamma_m": np.array(self.gamma_m, dtype=np.float64),
            "__k_sup": np.array(self.k_sup, dtype=np.float64),
            "__k_mix": np.array(self.k_mix, dtype=np.float64),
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
    def load_npz(cls, path: str | Path) -> "DeltaRLNumpyPolicy":
        with np.load(path, allow_pickle=False) as z:
            weights = {k[3:]: z[k] for k in z.files if k.startswith("w__")}
            payload = {
                "algo": str(z["__algo"].item()),
                "feature_mode": str(z["__feature_mode"].item()),
                "state_mean": z["__state_mean"],
                "state_std": z["__state_std"],
                "delta_max_m3h": float(z["__delta_max_m3h"].item()),
                "gamma_m": float(z["__gamma_m"].item()),
                "k_sup": float(z["__k_sup"].item()),
                "k_mix": float(z["__k_mix"].item()),
                "bcq_phi": float(z["__bcq_phi"].item()),
                "bcq_latent_dim": int(z["__bcq_latent_dim"].item()),
                "bcq_n_candidates": int(z["__bcq_n_candidates"].item()),
                "weights": weights,
            }
        return cls(payload)

    def encode_state_batch(
        self,
        obs_flat_batch: np.ndarray,
        *,
        ut_batch: np.ndarray | None = None,
    ) -> np.ndarray:
        arr = np.asarray(obs_flat_batch, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if self.feature_mode == "phys42_delta":
            win = arr[:, :160].reshape(arr.shape[0], 20, 8)
            s_raw = extract_delay_physics_features(
                win, gamma_m=self.gamma_m, k_sup=self.k_sup, k_mix=self.k_mix
            )
        elif self.feature_mode in ("raw160_abs", "raw160_delta"):
            s_raw = arr[:, :160]
        elif self.feature_mode == "raw160_mask_act_delta":
            win = arr[:, :160].reshape(arr.shape[0], 20, 8).copy()
            win[:, :19, 1:3] = np.float32(0.0)
            s_raw = win.reshape(arr.shape[0], 160)
        elif self.feature_mode == "raw160_plus_ut_delta":
            if ut_batch is not None:
                ut = np.asarray(ut_batch, dtype=np.float32)
                if ut.ndim == 1:
                    ut = ut[None, :]
                s_raw = np.concatenate([arr[:, :160], ut], axis=-1)
            else:
                s_raw = arr
        else:
            raise ValueError(f"Unknown feature_mode: {self.feature_mode}")
        return ((s_raw - self.state_mean) / self.state_std).astype(np.float32)

    def forward_bcq_candidates_batch(
        self,
        s_norm: np.ndarray,
        z_samples: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = np.asarray(s_norm, dtype=np.float32)
        if s.ndim == 1:
            s = s[None, :]
        bsz = s.shape[0]
        z = np.clip(np.asarray(z_samples, dtype=np.float32), np.float32(-0.5), np.float32(0.5))
        n_cand = z.shape[1]
        s_rep = np.broadcast_to(s[:, None, :], (bsz, n_cand, s.shape[1])).copy()
        a_vae = np.tanh(_ln_mlp_forward_np(np.concatenate([s_rep, z], axis=-1), self.weights, "vae_dec_"))
        xi = np.float32(self.bcq_phi) * np.tanh(
            _ln_mlp_forward_np(np.concatenate([s_rep, a_vae], axis=-1), self.weights, "pert_")
        )
        a_cand = np.clip(a_vae + xi, np.float32(-1.0), np.float32(1.0))
        q1_vals = _ln_mlp_forward_np(np.concatenate([s_rep, a_cand], axis=-1), self.weights, "q1_")[..., 0]
        best_idx = np.argmax(q1_vals, axis=1)
        chosen = a_cand[np.arange(bsz), best_idx, :].astype(np.float32)
        return a_cand.astype(np.float32), q1_vals.astype(np.float32), chosen

    def act_norm_from_state_batch(
        self,
        s_norm: np.ndarray,
        *,
        z_samples: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict bounded normalized actions in `[-1, 1]^2` from standardized states `(B, D)`."""
        s = np.asarray(s_norm, dtype=np.float32)
        if s.ndim == 1:
            s = s[None, :]
        bsz = s.shape[0]

        if self.algo in ("BC", "TD3_BC", "IQL", "IQL_RAW160_ABS"):
            return np.tanh(_ln_mlp_forward_np(s, self.weights, "actor_")).astype(np.float32)

        if self.algo == "CQL":
            raw = _ln_mlp_forward_np(s, self.weights, "actor_")
            act_d = raw.shape[-1] // 2
            return np.tanh(raw[..., :act_d]).astype(np.float32)

        if self.algo == "BCQ":
            if z_samples is None:
                z = self.rng.standard_normal((bsz, self.bcq_n_candidates, self.bcq_latent_dim)).astype(np.float32)
            else:
                z = np.asarray(z_samples, dtype=np.float32)
            _, _, chosen = self.forward_bcq_candidates_batch(s, z)
            return chosen

        raise ValueError(f"Unknown algo: {self.algo}")

    def act_fa_cmd_batch(
        self,
        obs_flat_batch: np.ndarray,
        *,
        ut_batch: np.ndarray | None = None,
        z_samples: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute physical `(Fa1_cmd, Fa2_cmd)` in m3/h from raw `160D` observations (plus optional `ut_batch`)."""
        arr = np.asarray(obs_flat_batch, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]

        s_norm = self.encode_state_batch(arr, ut_batch=ut_batch)
        a_norm = self.act_norm_from_state_batch(s_norm, z_samples=z_samples)

        if self.feature_mode in ("phys42_delta", "raw160_delta", "raw160_mask_act_delta", "raw160_plus_ut_delta"):
            fa_base = extract_causal_fa_base(arr[:, :160])
            cmd = reconstruct_fa_cmd(
                fa_base,
                a_norm * np.float32(self.delta_max_m3h),
                action_type="delta",
                delta_clip_m3h=self.delta_max_m3h,
                fa1_bounds=FA1_BOUNDS,
                fa2_bounds=FA2_BOUNDS,
                fa2_zero_seat_m3h=FA2_ZERO_SEAT_M3H,
            )
        elif self.feature_mode == "raw160_abs":
            cmd = action_to_fa2d_cmd(a_norm, FA1_BOUNDS, FA2_BOUNDS).astype(np.float32)
            cmd[:, 1] = np.where(cmd[:, 1] < np.float32(FA2_ZERO_SEAT_M3H), np.float32(0.0), cmd[:, 1])
        else:
            raise ValueError(f"Unknown feature_mode: {self.feature_mode}")

        return cmd[0] if single else cmd


def eval_delta_rl_episode_worker(
    payload: tuple[str, int, int, int, bool],
) -> dict[str, Any]:
    """Zero-PyTorch subprocess worker: evaluates one 120h closed-loop episode for `DeltaRLNumpyPolicy`."""
    import sys
    assert "torch" not in sys.modules, "Guardrail violation: closed-loop worker must NEVER import torch!"

    npz_path, eval_seed, train_seed, step_k, return_trace = payload
    policy = DeltaRLNumpyPolicy.load_npz(npz_path)
    policy.reset_rng(int(eval_seed) * 1009 + int(train_seed) * 131 + int(step_k) * 17 + 7)

    cfg = make_v22_2d_config()
    cfg.disturbance.scenario = "S3_multi_ou_drift"
    env = MultiRateLeachEnv(cfg)
    obs, _ = env.reset(seed=int(eval_seed))

    pc = cfg.plant
    cmd_deltas: list[float] = []
    fa1_seq: list[float] = []
    fa2_seq: list[float] = []
    obs_ret = 0.0

    while True:
        fa_cmd = policy.act_fa_cmd_batch(obs["flat"])
        fa1_seq.append(float(fa_cmd[0]))
        fa2_seq.append(float(fa_cmd[1]))
        obs, r_k, term, trunc, s_info = env.step(fa_cmd)
        obs_ret += float(r_k)
        cmd_deltas.append(float(s_info["cmd_delta_m3h"]))
        if term or trunc:
            break

    diag = env.get_diagnostics()
    metrics = evaluate_5min_episode_metrics(
        diag,
        obs_ret,
        cmd_deltas,
        fa_min_m3h=pc.fa_min_m3h,
        fa_max_m3h=pc.fa_max_m3h,
        fa1_bounds_m3h=pc.fa1_bounds_m3h,
        fa2_bounds_m3h=pc.fa2_bounds_m3h,
    )
    tex = compute_valve_texture_metrics(np.array(fa1_seq), np.array(fa2_seq))
    out: dict[str, Any] = {
        "algo": policy.algo,
        "train_seed": int(train_seed),
        "step": int(step_k),
        "scenario": "S3_multi_ou_drift",
        "seed": int(eval_seed),
        **metrics,
        **tex,
    }
    if return_trace:
        out["diagnostics"] = diag
    return out


def eval_v25_delta_rl_episode_worker(
    payload: tuple[str, int, int, int, float, bool],
) -> dict[str, Any]:
    """Zero-PyTorch subprocess worker for V2.5-2D closed-loop eval (supports raw160, mask_act, and +U_t)."""
    import sys
    assert "torch" not in sys.modules, "Guardrail violation: closed-loop worker must NEVER import torch!"

    npz_path, eval_seed, train_seed, step_k, latent_scale, return_trace = payload
    policy = DeltaRLNumpyPolicy.load_npz(npz_path)
    policy.reset_rng(int(eval_seed) * 1009 + int(train_seed) * 131 + int(step_k) * 17 + 7)

    cfg = make_v25_2d_config(latent_scale=float(latent_scale))
    cfg.disturbance.scenario = "S3_multi_ou_drift"
    env = MultiRateLeachEnv(cfg)
    obs, r_info = env.reset(seed=int(eval_seed))

    need_ut = policy.feature_mode == "raw160_plus_ut_delta"
    lims_sim = None
    ut_cur = None
    if need_ut:
        lims_sim = OffLogLimsSimulatorV25(cfg, seed=int(eval_seed))
        ut_cur = lims_sim.reset_from_env(env.base_env, r_info["obs_1min"], r_info["warmup_obs_1min_seq"])

    pc = cfg.plant
    cmd_deltas: list[float] = []
    fa1_seq: list[float] = []
    fa2_seq: list[float] = []
    obs_ret = 0.0

    while True:
        fa_cmd = policy.act_fa_cmd_batch(obs["flat"], ut_batch=ut_cur if need_ut else None)
        fa1_seq.append(float(fa_cmd[0]))
        fa2_seq.append(float(fa_cmd[1]))
        obs, r_k, term, trunc, s_info = env.step(fa_cmd)
        obs_ret += float(r_k)
        cmd_deltas.append(float(s_info["cmd_delta_m3h"]))
        if need_ut and lims_sim is not None:
            for om in s_info["obs_1min_seq"]:
                lims_sim.observe_minute(om, env.base_env)
            _, ut_cur = lims_sim.step_supervisory_smooth(dt_min=env.decision_minutes)
        if term or trunc:
            break

    diag = env.get_diagnostics()
    metrics = evaluate_5min_episode_metrics(
        diag,
        obs_ret,
        cmd_deltas,
        fa_min_m3h=pc.fa_min_m3h,
        fa_max_m3h=pc.fa_max_m3h,
        fa1_bounds_m3h=pc.fa1_bounds_m3h,
        fa2_bounds_m3h=pc.fa2_bounds_m3h,
    )
    f1_arr = np.asarray(fa1_seq, dtype=np.float64)
    f2_arr = np.asarray(fa2_seq, dtype=np.float64)
    tex = compute_valve_texture_metrics(f1_arr, f2_arr)
    dl1 = np.abs(np.diff(f1_arr)) + np.abs(np.diff(f2_arr))

    # V2.5 blind/steady/cluster breakdown
    gen = env.base_env.exo_gen
    c0 = cfg.multi_rate.cut_head_steps * 5
    c1 = c0 + cfg.multi_rate.episode_steps * 5
    msw_k = gen.mins_since_switch_traj[c0:c1]
    cid_k = gen.latent_cluster_id_traj[c0:c1]
    ph1m = np.array([d["pH3_true"] for d in diag], dtype=np.float64)
    oob1m = (ph1m < 3.0) | (ph1m > 3.5)
    blind_m = msw_k <= 90
    steady_m = msw_k >= 150
    c34_m = (cid_k == 3) | (cid_k == 4)
    c56_m = (cid_k == 5) | (cid_k == 6)

    out: dict[str, Any] = {
        "algo": policy.algo,
        "feature_mode": policy.feature_mode,
        "train_seed": int(train_seed),
        "step": int(step_k),
        "scenario": "S3_multi_ou_drift",
        "seed": int(eval_seed),
        **metrics,
        **tex,
        "Mean_L1_dFa_m3h": float(np.mean(dl1)),
        "Silence_L1_lt08_pct": float(100.0 * np.mean(dl1 < 0.8)),
        "Blind90_OOB_pct": float(100.0 * np.mean(oob1m[blind_m])) if np.any(blind_m) else float("nan"),
        "Steady_OOB_pct": float(100.0 * np.mean(oob1m[steady_m])) if np.any(steady_m) else float("nan"),
        "BoundaryC34_OOB_pct": float(100.0 * np.mean(oob1m[c34_m])) if np.any(c34_m) else float("nan"),
        "OrthoC56_OOB_pct": float(100.0 * np.mean(oob1m[c56_m])) if np.any(c56_m) else float("nan"),
    }
    if return_trace:
        out["diagnostics"] = diag
    return out
