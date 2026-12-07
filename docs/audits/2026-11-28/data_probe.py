"""Recompute schema, data provenance and simple action predictability; never train on oracle data."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from collect_dataset import build_v2_collection_schedule, _collect_single_episode
from config import make_v2_config
from offline_interface import audit_offline_dataset


def main():
    path = ROOT / "datasets/zhuye_v2_mixed.npz"
    cfg = make_v2_config("M5")
    meta = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf8"))
    with np.load(path, allow_pickle=False) as packed:
        d = dict(packed)
    out = {"schema": audit_offline_dataset(d, expected_num_episodes=200),
           "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
           "config_matches": json.loads(json.dumps(cfg.to_dict())) == meta["config_snapshot"]}
    assert out["sha256"] == meta["sha256"] and out["config_matches"]
    o, n = d["observations"], d["next_observations"]
    a = 145 + 85 * d["actions"][:, 0].astype(float)
    continued = ~d["timeouts"][:-1]
    assert np.array_equal(o[:, 7:], n[:, :-7]) and np.array_equal(n[:-1][continued], o[1:][continued])
    assert len(np.unique(d["episode_id"])) == 200 and not d["terminals"].any()
    out["scenario_counts_S1_to_S4"] = np.bincount(d["scenario_id"]).tolist()
    out["policy_counts"] = np.bincount(d["policy_id"]).tolist()
    out["action_lag1_corr"] = np.corrcoef(a[:-1][continued], a[1:][continued])[0, 1]
    out["action_quantiles_0_1_50_99_100"] = np.percentile(a, [0, 1, 50, 99, 100]).tolist()
    out["reward_floor_fraction"] = float(np.mean(d["rewards"] == -3))
    out["pcs_for_95pct_of_standardized_variance"] = int(np.searchsorted(
        np.cumsum(np.linalg.eigvalsh(np.corrcoef(o, rowvar=False))[::-1]), .95 * o.shape[1]) + 1)
    # Every fifth entire episode in each scenario block is held out. No cross-boundary window splitting.
    hold = d["episode_id"] % 5 == 0
    out["heldout_action_prediction"] = {}
    def stats(p):
        y = a[hold]
        return {"rmse_m3h": float(np.mean((p-y)**2)**.5), "r2": float(1-np.sum((p-y)**2)/np.sum((y-y.mean())**2))}
    out["heldout_action_prediction"]["prior_5min_measured_acid_sum"] = stats(o[hold, -6:-4].sum(axis=1))
    for label, x in (("last_7_OLS", o[:, -7:]), ("window_140_OLS", o)):
        x = np.column_stack((x, np.ones(len(x))))
        coef = np.linalg.lstsq(x[~hold], a[~hold], rcond=None)[0]
        out["heldout_action_prediction"][label] = stats(x[hold] @ coef)
    # Sidecar used only below for validation. Represents last minute of each 5-min interval.
    with np.load(ROOT / "datasets/zhuye_v2_mixed_diagnostics.npz") as g:
        for k in ["episode_id", "scenario_id", "policy_id"]:
            assert np.array_equal(g[k], d[k])
        out["cmd_vs_end_valve_mae_m3h"] = float(np.abs(a-g["fa_true_5m"]).mean())
        out["end_true_ph_range"] = [float(g["pH3_true_5m"].min()),float(g["pH3_true_5m"].max())]
        # Regenerate one complete episode from each scenario; compare public and sidecar arrays.
        episodes = []
        for task in (build_v2_collection_schedule()[i] for i in [0, 80, 140, 180]):
            k = task["episode_id"]
            sl = slice(k*576, (k+1)*576)
            r = _collect_single_episode((task,cfg))
            for name in ("observations","actions","next_observations","rewards","terminals","timeouts"):
                assert np.array_equal(r[name], d[name][sl]), (k, name)
            assert np.array_equal(r["policy_id_arr"], d["policy_id"][sl])
            for side, key in [("ph3_true_5m","pH3_true_5m"), ("fe3_true_5m","c_fe3_true_5m"),
                              ("cf_true_5m","cf_true_5m"),("fa_true_5m","fa_true_5m")]:
                assert np.array_equal(r["diag_arrays"][side],g[key][sl]), (k, key)
            episodes.append(task["collect_seed"])
        out["exact_48h_replay_seeds"] = episodes
    (HERE/"data_checks.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
