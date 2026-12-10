"""V2.2 baseline pilot: fixed training prefix, three training seeds, val-4 only.

Run with the project's .venv_leach interpreter. No simulated transition is used for training.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import json
import os
import sys
import time

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, sorted({k for row in rows for k in row}))
            writer.writeheader()
            writer.writerows(rows)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-iql", action="store_true",
                        help="Separate 24k IQL budget (new cosine schedule); use original paired baselines")
    long_iql = parser.parse_args().long_iql
    outdir = HERE / "long_iql" if long_iql else HERE
    outdir.mkdir(exist_ok=True)
    # The Windows host's WMI service sometimes stalls during torch's DLL
    # architecture probe. Use Python's native Windows-version fallback here.
    if sys.platform == "win32":
        import platform
        def no_wmi(*args):
            raise OSError("WMI unavailable for this run")
        if hasattr(platform, "_wmi_query"):
            platform._wmi_query = no_wmi
    import numpy as np
    import torch
    from closed_loop_eval import eval_baseline_worker, eval_numpy_policy_episode_worker
    from config import make_v22_2d_config
    from corl_algorithms import build_trainer
    from offline_interface import StateNormalizer, TorchReplayBuffer, compute_file_sha256, load_offline_dataset

    seeds = (0, 1, 2)
    checkpoints = (8000, 16000, 20000, 24000) if long_iql else (1000, 4000, 8000)
    algos = ("IQL",) if long_iql else ("BC", "IQL", "TD3_BC")
    cfg = make_v22_2d_config()
    mf = json.loads((ROOT / "seed_manifest.json").read_text(encoding="utf-8"))
    val = mf["val_4_seeds"]
    p = ROOT / "datasets/v2_2_2d_60ep/zhuye_v22_2d_60ep.npz"
    sha = compute_file_sha256(p)
    assert sha == json.loads(p.with_suffix(".metadata.json").read_text())["sha256"]
    d = load_offline_dataset(p, expected_episode_steps=1440, obs_dim=160, act_dim=2, max_episodes=30)
    assert np.all(d["collect_seed"].reshape(30, 1440) == np.array(mf["train_60_seeds"][:30])[:, None])
    assert set(val).isdisjoint(mf["train_60_seeds"]) and set(val).isdisjoint(mf["blind_test_14_seeds"])
    norm = StateNormalizer.fit(d["observations"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    rb = TorchReplayBuffer(d, norm, device=device)
    scen = cfg.disturbance.scenario
    meta = dict(dataset_sha256=sha, episodes=30, transitions=len(d["actions"]),
                train_campaigns=mf["train_60_seeds"][:30], val_campaigns=val, train_seeds=seeds,
                batch_size=256, checkpoints=checkpoints, algos=algos, gamma=cfg.multi_rate.gamma,
                device=device, torch_version=str(torch.__version__), obs_dim=160, act_dim=2)
    (outdir / "protocol.json").write_text(json.dumps(meta, indent=2))
    stats, rows, pending = [], [], []
    ref_names = ("Behavior_Pool","GoodSpatialFF_5m")
    if long_iql:
        with (HERE / "validation.csv").open() as f:
            for r in csv.DictReader(f):
                if r["policy"] in ref_names:
                    rows.append({k: (v if k=="policy" else int(v) if k in ("train_seed","val_seed","step")
                                     else float(v)) for k,v in r.items()})
        assert {(r["policy"],r["val_seed"]) for r in rows} == {(k,v) for k in ref_names for v in val}
    def collect(wait=False):
        for tag, seed, step, fut in list(pending):
            if wait or fut.done():
                r = fut.result()
                values = {k:float(r[k]) for k in ("OOB_pct", "Avg_Step_Return", "Sludge1_pct",
                          "Mean_step_dFa_cmd", "OAR_below285_pct", "Sat_pct")}
                assert all(np.isfinite(list(values.values())))
                rows.append(dict(policy=tag, train_seed=seed, step=step, val_seed=int(r["seed"]), **values))
                pending.remove((tag, seed, step, fut))
        write_csv(outdir / "validation.csv", rows)
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        for k in (() if long_iql else ref_names):
            for v in val:
                pending.append((k,-1,0,pool.submit(eval_baseline_worker,(cfg,k,scen,v,False))))
        for name in algos:
            torch.manual_seed(71)
            gen = torch.Generator(device=device).manual_seed(100294)
            train = build_trainer(name, obs_dim=160, act_dim=2, seeds=seeds,
                         normalizer=norm, device=device, gamma=cfg.multi_rate.gamma, max_steps=max(checkpoints))
            start = time.monotonic()
            buf = []
            for step in range(1,max(checkpoints)+1):
                m = train.train_step(rb.sample_multi_seed(len(seeds),256,generator=gen))
                if not all(np.isfinite(list(m.values()))):
                    raise ArithmeticError(f"Non-finite training metric: {name}, {step}, {m}")
                buf.append(m)
                if step % 250 == 0:
                    stats.append(dict(policy=name, end_step=step, **{k:sum(x[k] for x in buf)/len(buf) for k in m}))
                    buf.clear()
                if step in checkpoints:
                    for si, s in enumerate(seeds):
                        pi = train.export_numpy_policy(si)
                        assert np.isfinite(pi.act_batch(d["observations"][::1000])).all()
                        path = pi.save_npz(outdir / "actors" / f"{name}_{s}_{step}.npz")
                        for v in val:
                            pending.append((name,s,step,pool.submit(eval_numpy_policy_episode_worker,
                                                (str(path),cfg,scen,v,s,False))))
                    collect()
                    write_csv(outdir / "training.csv",stats)
                    print(f"{name} {step}: {stats[-1]}; {time.monotonic()-start:.1f}s; {len(rows)} val rows",flush=True)
        collect(wait=True)
    assert len(rows) == (len(algos)*len(checkpoints)*len(seeds)+2)*len(val)
    for k in ("Behavior_Pool","GoodSpatialFF_5m",*algos):
        for st in (checkpoints if k in algos else (0,)):
            sub=[r for r in rows if r["policy"]==k and r["step"]==st]
            print(k,st,"OOB",np.mean([r["OOB_pct"] for r in sub]),"reward",np.mean([r["Avg_Step_Return"] for r in sub]),flush=True)


if __name__ == "__main__":
    main()
