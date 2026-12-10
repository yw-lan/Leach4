"""Offline RL dataset contract, zero-oracle-leakage auditor, Z-score normalizer, and GPU replay buffer.

IMPORTANT HARDWARE GUARDRAIL:
    This module intentionally avoids top-level `import torch` so that pure-NumPy dataset collection
    and closed-loop evaluation worker processes can import schema/normalizer utilities with ZERO
    PyTorch memory footprint. `torch` is imported lazily inside `TorchReplayBuffer`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np

OBS_DIM = 140
ACT_DIM = 1
OBS_DIM_2D = 160
ACT_DIM_2D = 2

REQUIRED_NPZ_FIELDS: dict[str, tuple[int, np.dtype]] = {
    "observations": (2, np.dtype("float32")),
    "actions": (2, np.dtype("float32")),
    "rewards": (1, np.dtype("float32")),
    "next_observations": (2, np.dtype("float32")),
    "terminals": (1, np.dtype("bool")),
    "timeouts": (1, np.dtype("bool")),
    "episode_id": (1, np.dtype("int32")),
    "step_in_episode": (1, np.dtype("int16")),
    "policy_id": (1, np.dtype("int8")),
    "scenario_id": (1, np.dtype("int8")),
    "collect_seed": (1, np.dtype("int32")),
}

FORBIDDEN_FIELD_SUBSTRINGS: tuple[str, ...] = (
    "true",
    "cf",
    "csup",
    "cmix",
    "beta_sol",
    "fe3",
    "zn",
    "temp",
    "alpha_",
    "s_zno",
)

BEHAVIOR_POLICY_NAMES: tuple[str, ...] = (
    "manual",
    "ff_conservative",
    "ff_medium",
    "ff_aggressive",
)

V2_BEHAVIOR_POLICY_NAMES: tuple[str, ...] = (
    "manual",
    "ind_pid",
    "ff_conservative",
    "ff_medium",
    "ff_aggressive",
)

V21_BEHAVIOR_POLICY_NAMES: tuple[str, ...] = (
    "manual_cons",
    "manual_aggr",
    "ind_pid_fast",
    "ind_pid_mid",
    "ind_pid_slow",
    "static_ff_pid",
)

V21_2D_BEHAVIOR_POLICY_NAMES: tuple[str, ...] = (
    "static_ff_acidic",
    "static_ff_balanced",
    "spatial_trim_ff",
    "manual_attentive",
    "manual_coarse",
    "ind_pid_fallback",
)

V22_2D_BEHAVIOR_POLICY_NAMES: tuple[str, ...] = (
    "poor_step_lag",
    "medium_static_ff",
    "good_spatial_ff",
)

SCENARIO_NAMES: tuple[str, ...] = (
    "S1_stationary_grade",
    "S2_acid_tank_switch",
    "S3_multi_ou_drift",
    "S4_compound_stress",
)


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def audit_offline_dataset(
    dataset_or_path: dict[str, np.ndarray] | str | Path,
    *,
    expected_episode_steps: int = 576,
    expected_num_episodes: int | None = None,
    obs_dim: int | None = None,
    act_dim: int | None = None,
) -> dict[str, Any]:
    """Strictly audit offline dataset dictionary or `.npz` file against V3.1 zero-leakage contract."""
    if isinstance(dataset_or_path, (str, Path)):
        with np.load(dataset_or_path, allow_pickle=False) as npz:
            data = {k: npz[k] for k in npz.files}
    else:
        data = dict(dataset_or_path)

    # 1. Intercept any forbidden privileged / ground-truth keys immediately
    for key in data.keys():
        low = key.lower()
        for bad in FORBIDDEN_FIELD_SUBSTRINGS:
            if bad in low:
                raise ValueError(f"Zero-leakage audit FAILED: forbidden token '{bad}' found in field '{key}'.")

    # 2. Verify all required fields exist with exact rank, dtype, and length N
    missing = [k for k in REQUIRED_NPZ_FIELDS if k not in data]
    if missing:
        raise ValueError(f"Offline dataset missing required fields: {missing}")

    n_total = int(data["observations"].shape[0])
    if n_total <= 0:
        raise ValueError("Offline dataset cannot be empty.")

    for key, (ndim_exp, dtype_exp) in REQUIRED_NPZ_FIELDS.items():
        arr = data[key]
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"Field '{key}' must be a numpy.ndarray, got {type(arr)}.")
        if arr.ndim != ndim_exp:
            raise ValueError(f"Field '{key}' expected ndim={ndim_exp}, got shape={arr.shape}.")
        if arr.dtype != dtype_exp:
            raise ValueError(f"Field '{key}' expected dtype={dtype_exp}, got dtype={arr.dtype}.")
        if arr.shape[0] != n_total:
            raise ValueError(f"Field '{key}' leading dimension {arr.shape[0]} != N={n_total}.")
        if np.issubdtype(arr.dtype, np.number) and not np.isfinite(arr).all():
            raise ValueError(f"Field '{key}' contains NaN or Inf values.")

    obs_d_actual = int(data["observations"].shape[1])
    act_d_actual = int(data["actions"].shape[1])
    eff_obs_dim = obs_d_actual if obs_dim is None else int(obs_dim)
    eff_act_dim = act_d_actual if act_dim is None else int(act_dim)

    valid_auto_dims = {k * 7 for k in range(1, 21)} | {k * 8 for k in range(1, 21)}
    if obs_dim is None and eff_obs_dim not in valid_auto_dims:
        raise ValueError(f"Observations dim must be k*7 or k*8 (1<=k<=20), got {obs_d_actual}.")
    if act_dim is None and eff_act_dim not in (ACT_DIM, ACT_DIM_2D):
        raise ValueError(f"Actions dim must be {ACT_DIM} (1D) or {ACT_DIM_2D} (2D), got {act_d_actual}.")
    if data["observations"].shape[1] != eff_obs_dim or data["next_observations"].shape[1] != eff_obs_dim:
        raise ValueError(f"Observations must have dim {eff_obs_dim}, got {data['observations'].shape}.")
    if data["actions"].shape[1] != eff_act_dim:
        raise ValueError(f"Actions must have dim {eff_act_dim}, got {data['actions'].shape}.")

    # 2b. Optional diagnostic-only `regime_id` field check (never loaded into TorchReplayBuffer)
    if "regime_id" in data:
        reg_arr = data["regime_id"]
        if not isinstance(reg_arr, np.ndarray) or reg_arr.ndim != 1 or reg_arr.shape[0] != n_total:
            raise ValueError(f"`regime_id` must be 1D ndarray of length {n_total}.")
        if not np.all(np.isin(reg_arr, [1, 2, 3, 4, 5])):
            raise ValueError("`regime_id` values must belong to {1, 2, 3, 4, 5}.")

    # 2c. Optional observable `costs` safety cost channel check (V2.3 safe offline RL interface)
    cost_summary: dict[str, float] = {}
    if "costs" in data:
        cost_arr = data["costs"]
        if not isinstance(cost_arr, np.ndarray) or cost_arr.ndim != 1 or cost_arr.shape[0] != n_total:
            raise ValueError(f"`costs` must be 1D ndarray of length {n_total}.")
        if cost_arr.dtype != np.dtype("float32"):
            raise ValueError(f"`costs` expected dtype=float32, got dtype={cost_arr.dtype}.")
        if not np.isfinite(cost_arr).all() or float(np.min(cost_arr)) < -1e-6:
            raise ValueError("`costs` must be finite and non-negative.")
        cost_summary = {
            "cost_mean": float(np.mean(cost_arr)),
            "cost_nonzero_pct": float(np.mean(cost_arr > 0.0) * 100.0),
        }

    # 3. Value bounds check
    acts = data["actions"]
    rews = data["rewards"]
    if float(np.min(acts)) < -1.0 - 1e-5 or float(np.max(acts)) > 1.0 + 1e-5:
        raise ValueError(f"Actions out of [-1, 1] range: [{np.min(acts):.6f}, {np.max(acts):.6f}].")
    if float(np.min(rews)) < -3.0 - 1e-5 or float(np.max(rews)) > 1.0 + 1e-5:
        raise ValueError(f"Rewards out of [-3, 1] range: [{np.min(rews):.6f}, {np.max(rews):.6f}].")

    # 4. Continuous non-shutdown terminals == False & timeout boundaries check
    if np.any(data["terminals"]):
        raise ValueError("Continuous non-shutdown leaching requires `terminals` to be all False.")

    timeouts = data["timeouts"]
    step_in_ep = data["step_in_episode"]
    ep_id = data["episode_id"]

    if n_total % expected_episode_steps != 0:
        raise ValueError(f"Total transitions N={n_total} is not divisible by episode_steps={expected_episode_steps}.")
    n_eps = n_total // expected_episode_steps
    if expected_num_episodes is not None and n_eps != expected_num_episodes:
        raise ValueError(f"Expected {expected_num_episodes} episodes, found {n_eps}.")

    expected_timeout_mask = step_in_ep == (expected_episode_steps - 1)
    if not np.array_equal(timeouts, expected_timeout_mask):
        raise ValueError("`timeouts` mask must be True if and only if `step_in_episode == episode_steps - 1`.")
    if int(np.sum(timeouts)) != n_eps:
        raise ValueError(f"Timeout count {int(np.sum(timeouts))} != episode count {n_eps}.")

    # 5. Intra-episode continuity: next_observations[t] == observations[t+1] whenever not timeout
    cont_mask = ~timeouts[:-1]
    if not np.array_equal(ep_id[:-1][cont_mask], ep_id[1:][cont_mask]):
        raise ValueError("Episode ID changed mid-episode without timeout=True.")
    if not np.array_equal(step_in_ep[:-1][cont_mask] + 1, step_in_ep[1:][cont_mask]):
        raise ValueError("`step_in_episode` failed monotonic +1 progression inside an episode.")
    if not np.allclose(data["next_observations"][:-1][cont_mask], data["observations"][1:][cont_mask], atol=0.0):
        raise ValueError("Intra-episode mismatch: `next_observations[t] != observations[t+1]`.")

    return {
        "num_transitions": n_total,
        "num_episodes": n_eps,
        "episode_steps": expected_episode_steps,
        "obs_dim": eff_obs_dim,
        "act_dim": eff_act_dim,
        "action_min": float(np.min(acts)),
        "action_max": float(np.max(acts)),
        "reward_mean": float(np.mean(rews)),
        "reward_min": float(np.min(rews)),
        "reward_max": float(np.max(rews)),
        **cost_summary,
    }


def save_offline_dataset_and_metadata(
    npz_path: str | Path,
    dataset: dict[str, np.ndarray],
    *,
    config_snapshot: dict[str, Any],
    extra_meta: dict[str, Any] | None = None,
    expected_episode_steps: int = 576,
    expected_num_episodes: int | None = None,
    obs_dim: int | None = None,
    act_dim: int | None = None,
) -> dict[str, Any]:
    """Audit, save compressed `.npz`, compute SHA-256, and write sidecar `.metadata.json`."""
    audit_info = audit_offline_dataset(
        dataset,
        expected_episode_steps=expected_episode_steps,
        expected_num_episodes=expected_num_episodes,
        obs_dim=obs_dim,
        act_dim=act_dim,
    )
    out_p = Path(npz_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **dataset)

    sha = compute_file_sha256(out_p)
    meta = {
        "dataset_file": out_p.name,
        "sha256": sha,
        "audit": audit_info,
        "behavior_policies": list(BEHAVIOR_POLICY_NAMES),
        "scenarios": list(SCENARIO_NAMES),
        "config_snapshot": config_snapshot,
    }
    if extra_meta:
        meta.update(extra_meta)

    meta_path = out_p.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def slice_dataset_episodes(
    dataset: dict[str, np.ndarray],
    *,
    max_episodes: int,
    expected_episode_steps: int = 1440,
) -> dict[str, np.ndarray]:
    """Slice nested prefix of first `max_episodes` campaigns (`max_episodes * expected_episode_steps` transitions)."""
    m_eps = int(max_episodes)
    ep_steps = int(expected_episode_steps)
    n_tot = int(dataset["observations"].shape[0])
    avail_eps = n_tot // ep_steps
    if not (1 <= m_eps <= avail_eps):
        raise ValueError(f"max_episodes must be in [1, {avail_eps}], got {m_eps}.")
    if m_eps == avail_eps:
        return dataset
    keep_n = m_eps * ep_steps
    out: dict[str, np.ndarray] = {}
    for k, v in dataset.items():
        if isinstance(v, np.ndarray) and v.shape[0] == n_tot:
            out[k] = np.ascontiguousarray(v[:keep_n])
        else:
            out[k] = v
    return out


def load_offline_dataset(
    npz_path: str | Path,
    *,
    expected_episode_steps: int = 576,
    expected_num_episodes: int | None = None,
    max_episodes: int | None = None,
    obs_dim: int | None = None,
    act_dim: int | None = None,
) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as npz:
        data = {k: npz[k] for k in npz.files}
    if max_episodes is not None:
        data = slice_dataset_episodes(
            data,
            max_episodes=int(max_episodes),
            expected_episode_steps=expected_episode_steps,
        )
        expected_num_episodes = int(max_episodes)
    audit_offline_dataset(
        data,
        expected_episode_steps=expected_episode_steps,
        expected_num_episodes=expected_num_episodes,
        obs_dim=obs_dim,
        act_dim=act_dim,
    )
    return data


def slice_dataset_obs_lags(
    dataset: dict[str, np.ndarray],
    *,
    obs_lags: int,
    full_window_len: int = 20,
) -> dict[str, np.ndarray]:
    """Causally slice stored `(N, full_window_len * C)` observations down to most recent `obs_lags` steps `(N, obs_lags * C)`.

    Preserves 100% identical underlying physical trajectories and rewards across any `L in [1..full_window_len]`.
    """
    lags = int(obs_lags)
    w_full = int(full_window_len)
    if not (1 <= lags <= w_full):
        raise ValueError(f"obs_lags must be in [1, {w_full}], got {lags}.")
    if lags == w_full:
        return dataset

    obs_raw = dataset["observations"]
    n_tot, d_full = obs_raw.shape
    if d_full % w_full != 0:
        raise ValueError(f"Stored obs_dim={d_full} is not divisible by full_window_len={w_full}.")
    n_ch = d_full // w_full
    keep_dim = lags * n_ch

    out = dict(dataset)
    out["observations"] = np.ascontiguousarray(obs_raw[:, -keep_dim:], dtype=np.float32)
    out["next_observations"] = np.ascontiguousarray(dataset["next_observations"][:, -keep_dim:], dtype=np.float32)
    return out


@dataclass
class StateNormalizer:
    """Full-dataset Z-score state normalizer (`std + 1e-3`) stored with checkpoints & NumPy weights."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, observations: np.ndarray, eps: float = 1e-3) -> "StateNormalizer":
        obs64 = np.asarray(observations, dtype=np.float64)
        mean = np.mean(obs64, axis=0).astype(np.float32)
        std = (np.std(obs64, axis=0) + float(eps)).astype(np.float32)
        return cls(mean=mean, std=std)

    def transform(self, obs: np.ndarray) -> np.ndarray:
        return ((np.asarray(obs, dtype=np.float32) - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict[str, np.ndarray]:
        return {"mean": self.mean.copy(), "std": self.std.copy()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StateNormalizer":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float32).copy(),
            std=np.asarray(d["std"], dtype=np.float32).copy(),
        )


class TorchReplayBuffer:
    """GPU-resident zero-copy replay buffer supporting single-seed and K-seed independent sampling."""

    def __init__(
        self,
        dataset: dict[str, np.ndarray],
        normalizer: StateNormalizer,
        device: str = "cuda",
    ):
        import torch

        self.device = torch.device(device)
        self.normalizer = normalizer
        self.size = int(dataset["observations"].shape[0])

        obs_n = normalizer.transform(dataset["observations"])
        next_obs_n = normalizer.transform(dataset["next_observations"])
        acts = np.asarray(dataset["actions"], dtype=np.float32)
        rews = np.asarray(dataset["rewards"], dtype=np.float32).reshape(-1, 1)
        not_done = (1.0 - np.asarray(dataset["terminals"], dtype=np.float32)).reshape(-1, 1)

        self.obs = torch.as_tensor(obs_n, dtype=torch.float32, device=self.device)
        self.actions = torch.as_tensor(acts, dtype=torch.float32, device=self.device)
        self.rewards = torch.as_tensor(rews, dtype=torch.float32, device=self.device)
        self.next_obs = torch.as_tensor(next_obs_n, dtype=torch.float32, device=self.device)
        self.not_done = torch.as_tensor(not_done, dtype=torch.float32, device=self.device)

    def sample_multi_seed(self, num_seeds: int, batch_size: int, generator=None) -> dict[str, Any]:
        """Draw K independent mini-batches -> tensors of shape (K, B, D)."""
        import torch

        idx = torch.randint(0, self.size, (int(num_seeds), int(batch_size)), device=self.device, generator=generator)
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "not_done": self.not_done[idx],
        }
