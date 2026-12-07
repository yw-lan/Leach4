r"""Replay archived BCQ branches. No fitting or writes to the benchmark.

Run from repository root:
    ..\.venv_leach\Scripts\python.exe docs/audits/2026-11-28/probe_bcq.py
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from closed_loop_eval import eval_numpy_policy_episode_worker
from config import make_v2_config
from corl_algorithms import numpy_inference as ni


def probe(base, donor, branch, rng_tag, tmp):
    cfg = make_v2_config("M5")
    paths = ROOT / "checkpoints" / "BCQ" / "seed2"
    pol = ni.NumpyOfflinePolicy.load_npz(paths / f"step_{base}_numpy.npz")
    if branch:
        other = ni.NumpyOfflinePolicy.load_npz(paths / f"step_{donor}_numpy.npz")
        assert np.array_equal(pol.obs_mean, other.obs_mean) and np.array_equal(pol.obs_std, other.obs_std)
        keys = [k for k in pol.weights if k.startswith(branch)]
        assert keys
        for k in keys:
            assert other.weights[k].shape == pol.weights[k].shape
            pol.weights[k] = other.weights[k]
    # Instrument NumPy forward at its existing outputs. Never feed diagnostics back.
    original = ni._mlp_forward_np
    xi = None
    delta = []

    def tap(x, weights, prefix=""):
        nonlocal xi
        out = original(x, weights, prefix)
        if prefix == "pert_":
            xi = pol.bcq_phi * np.tanh(out[0, :, 0])
        elif prefix == "q1_":
            span = (cfg.plant.fa_max_m3h - cfg.plant.fa_min_m3h) / 2.0
            delta.append(float(xi[np.argmax(out[0, :, 0])]) * span)
        return out

    with patch.object(ni, "_mlp_forward_np", tap):
        result = eval_numpy_policy_episode_worker(
            (str(pol.save_npz(tmp / "policy.npz")), cfg, "S3_multi_ou_drift", 2001, rng_tag, False)
        )
    # rng_tag only varies the worker's candidate RNG; archived training seed is always 2.
    d = np.asarray(delta)
    assert len(d) == 576
    return dict(base_step=base, donor_step=donor or "", branch=branch or "none",
                train_seed=2, env_seed=2001, scenario="S3_multi_ou_drift", candidate_rng_tag=rng_tag,
                OOB_pct=result["OOB_pct"], OAR_pct=result["OAR_below30_pct"], UAR_pct=result["UAR_above35_pct"],
                Obs_Return=result["Obs_Return"], mean_cmd=result["Mean_Fa_cmd_m3h"],
                mean_pert_m3h=float(d.mean()), pct_pert_near_positive_limit=float(100*(d >= 4.24).mean()),
                pct_pert_near_negative_limit=float(100*(d <= -4.24).mean()))


def fixed_state_probe():
    """Compare 5k/10k policies on the same 64 dataset windows and candidate draws."""
    with np.load(ROOT / "datasets" / "zhuye_v2_mixed.npz", allow_pickle=False) as data:
        obs = data["observations"]
        states = obs[np.random.default_rng(2026).choice(len(obs), 64, replace=False)]
    z1, z2 = np.random.default_rng(67).standard_normal((2, 64, 100, 2), dtype=np.float32)
    rows = []
    for seed in range(3):
        ck = ROOT / "checkpoints" / "BCQ" / f"seed{seed}"
        old = ni.NumpyOfflinePolicy.load_npz(ck / "step_5000_numpy.npz")
        new = ni.NumpyOfflinePolicy.load_npz(ck / "step_10000_numpy.npz")
        cand, _, act = new.forward_bcq_candidates(states, z1)
        alt = new.act_batch(states, z_samples=z2)
        prev = old.act_batch(states, z_samples=z1)
        rows.append(dict(train_seed=seed, mean_candidate_range_m3h=float(85*np.ptp(cand, axis=1).mean()),
                         mean_abs_rng_effect_m3h=float(85*np.abs(act-alt).mean()),
                         mean_abs_5k_to_10k_m3h=float(85*np.abs(act-prev).mean())))
    with (HERE / "bcq_fixed_states.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    fixed_state_probe()
    cases = [(s, None, None, 2) for s in (40000, 50000, 65000)]
    cases += [(50000, 65000, b, 2) for b in ("pert_", "q1_", "vae_dec_")]
    cases += [(65000, 50000, "pert_", 2), (50000, None, None, 0), (50000, None, None, 1)]
    with tempfile.TemporaryDirectory(prefix="bcq_branch_probe_") as t:
        rows = []
        for case in cases:
            row = probe(*case, Path(t))
            rows.append(row)
            print(case, f"OOB={row['OOB_pct']:.2f}%, mean perturbation={row['mean_pert_m3h']:.3f}", flush=True)
    out = HERE / "bcq_probe.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
