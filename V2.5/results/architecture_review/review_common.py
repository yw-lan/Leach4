"""Read the V2.5 project without modifying inputs. Only write to this directory."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
MANIFEST = json.loads((ROOT / "seed_manifest.json").read_text(encoding="utf-8"))
VAL = MANIFEST["val_4_seeds"]
CAL = MANIFEST["calib_12_seeds"]
TRAIN = MANIFEST["train_60_seeds"][:30]
BLIND = set(MANIFEST["blind_test_14_seeds"])
assert len(set(TRAIN + CAL + VAL)) == 46 and not (set(TRAIN + CAL + VAL) & BLIND)


def dump_csv(filename, rows):
    rows = list(rows)
    with (OUT / filename).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dump_json(filename, data):
    (OUT / filename).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_pair(rho):
    tag = f"rho{rho}0"
    path = ROOT / "datasets" / f"v2_5_{tag}_30ep" / f"zhuye_v25_{tag}_30ep"
    meta = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    assert meta["rho"] == rho and meta["latent_scale"] == 0.45
    assert hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest() == meta["sha256"]
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        ds = dict(f)
    with np.load(str(path) + "_diagnostics.npz", allow_pickle=False) as f:
        dg = dict(f)
    assert np.array_equal(ds["collect_seed"], np.repeat(TRAIN, 1440))
    assert np.array_equal(ds["timeouts"], np.tile(np.arange(1440) == 1439, 30))
    assert not np.any(ds["terminals"])
    assert np.array_equal(ds["next_observations"][~ds["timeouts"]], ds["observations"][np.roll(~ds["timeouts"], 1)])
    return ds, dg


def reset(seed):
    from config import make_v25_2d_config
    from multi_rate_env import MultiRateLeachEnv
    assert seed in VAL + CAL + TRAIN
    cfg = make_v25_2d_config(latent_scale=0.45)
    cfg.disturbance.scenario = "S3_multi_ou_drift"
    env = MultiRateLeachEnv(cfg)
    obs, info = env.reset(seed=int(seed))
    assert env.decision_minutes == 5 and env.episode_steps == 1440 and cfg.multi_rate.gamma == 0.97
    return cfg, env, obs, info


def scores(env):
    ph = np.fromiter((d["pH3_true"] for d in env.get_diagnostics()), dtype=float)
    depth = np.maximum(3 - ph, 0) + np.maximum(ph - 3.5, 0)
    assert len(ph) == 7200
    cuts = np.flatnonzero(np.diff(np.r_[0, (depth > 0).astype(int), 0])).reshape(-1, 2)
    return dict(oob=100 * np.mean(depth > 0), low=100 * np.mean(ph < 3), high=100 * np.mean(ph > 3.5),
                severe=100 * np.mean(ph < 2.85), depth=float(depth.sum()), episodes=len(cuts),
                max_depth=max((float(depth[a:b].sum()) for a, b in cuts), default=0.0))
