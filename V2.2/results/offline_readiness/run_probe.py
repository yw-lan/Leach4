"""Linear-BC diagnostics: train on prefix-30, validate on manifest val-4.

Run with Python from any working directory. The blind test is never evaluated.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import argparse
    import numpy as np
    from closed_loop_eval import eval_numpy_policy_episode_worker, summarize_episode_records
    from config import make_v22_2d_config
    from corl_algorithms.numpy_inference import NumpyOfflinePolicy
    from offline_interface import StateNormalizer, compute_file_sha256

    parser = argparse.ArgumentParser()
    parser.add_argument("--command-mse", action="store_true",
                        help="Fit squared error in normalized valve commands rather than inverse-tanh targets")
    cmd_mse = parser.parse_args().command_mse
    tag = "linear_bc_cmd_mse" if cmd_mse else "linear_bc"
    p = ROOT / "datasets/v2_2_2d_60ep/zhuye_v22_2d_60ep.npz"
    manifest = json.loads((ROOT / "seed_manifest.json").read_text())
    train = manifest["train_60_seeds"][:30]
    val = manifest["val_4_seeds"]
    with np.load(p) as d:
        mask = np.isin(d["collect_seed"], train)
        assert mask.sum() == 30 * 1440 and not set(train).intersection(val)
        obs, acts = d["observations"], d["actions"]
        # Pure NumPy single-layer policy; fixed ridge strength and saturation
        # convention chosen before evaluation, with an unpenalized intercept.
        norm = StateNormalizer.fit(obs[mask])
        z = norm.transform(obs[mask]).astype(np.float64)
        y = acts[mask].astype(np.float64)
        if not cmd_mse:
            y = np.arctanh(np.clip(y, -0.99, 0.99))
        zmean, ymean = z.mean(axis=0), y.mean(axis=0)
        z -= zmean
        w = np.linalg.solve(z.T @ z + len(z) * 1e-3 * np.eye(z.shape[1]),
                            z.T @ (y - ymean))
        if cmd_mse:
            # Six damped Gauss-Newton updates for per-valve tanh MSE plus
            # 1e-3 times squared slope norm, in centered standardized states.
            X = np.column_stack((z, np.ones(len(z))))
            regularizer = np.diag(np.r_[np.full(z.shape[1], 1e-3), 0.0])
            coeff = np.vstack((w, np.arctanh(np.clip(ymean, -.95, .95))))
            for _ in range(6):
                for j in range(2):
                    pred = np.tanh(X @ coeff[:, j])
                    J = X * (1 - pred**2)[:, None]
                    g = J.T @ (pred - y[:, j]) / len(z) + regularizer @ coeff[:, j]
                    H = J.T @ J / len(z) + regularizer + 1e-4 * np.eye(X.shape[1])
                    coeff[:, j] -= .85 * np.linalg.solve(H, g)
            w, ymean = coeff[:-1], coeff[-1]
        policy = NumpyOfflinePolicy(dict(algo="LINEAR_BC", obs_mean=norm.mean,
            obs_std=norm.std, weights=dict(actor_w0=w.astype("f"),
            actor_b0=(ymean-zmean @ w).astype("f"), actor_n_layers=np.array(1))))
        pred = policy.act_batch(obs[~mask])
        err_m3h = (pred - acts[~mask]) * np.array([77.5, 52.5])
        hold_err = np.abs(obs[~mask, -7:-5] - (acts[~mask] * [77.5, 52.5] + [97.5, 52.5]))
    path = policy.save_npz(HERE / (tag + "_prefix30.npz"))
    cfg = make_v22_2d_config()
    tasks = [(str(path), cfg, cfg.disturbance.scenario, seed, 0, False) for seed in val]
    print("Fit complete; rolling out 4 validation campaigns", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(eval_numpy_policy_episode_worker, tasks))
    summary = summarize_episode_records(rows)
    data = dict(dataset_sha256=compute_file_sha256(p), train_seeds=train,
                val_seeds=val, l2_coef=1e-3,
                policy="tanh linear; fit action MSE" if cmd_mse else "tanh of ridge fit to atanh(clip(a, -0.99, 0.99))",
                offline_mae_m3h_other_30=np.mean(abs(err_m3h), axis=0).tolist(),
                hold_last_measured_mae_m3h_other_30=hold_err.mean(axis=0).tolist(),
                validation={k: float(summary[k]) for k in (
                    "All_OOB_pct", "Worst_Week_OOB_pct", "Avg_Step_Return",
                    "R1_OOB_pct", "R2_OOB_pct", "R3_OOB_pct",
                    "R4a_OOB_pct", "R4b_OOB_pct", "Mean_step_dFa_cmd")},
                per_seed=[{k: r[k] for k in ("seed", "OOB_pct", "Avg_Step_Return")}
                          for r in rows])
    (HERE / (tag + "_val4.json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(data["validation"]), flush=True)


if __name__ == "__main__":
    main()
