"""M5 mechanistic diagnostic: paired TD3+BC gamma=0 versus .97, not a benchmark.
Same dataset, network initialization, replay sequence and target-noise seed.
Fits no oracle data; evaluates on old validation seeds. Does not overwrite baseline artifacts.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k] = "1"
import csv
import hashlib
import json
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(ROOT))
from config import make_v2_config
from offline_interface import load_offline_dataset, StateNormalizer, SCENARIO_NAMES
from closed_loop_eval import eval_numpy_policy_episode_worker, summarize_episode_records


def main():
    import torch
    from offline_interface import TorchReplayBuffer
    from corl_algorithms.td3_bc import TD3BCTrainer
    torch.set_num_threads(4)
    cfg=make_v2_config("M5")
    path=ROOT/"datasets/zhuye_v2_mixed.npz"
    data=load_offline_dataset(path)
    norm=StateNormalizer.fit(data["observations"])
    replay=TorchReplayBuffer(data,norm,device="cuda")
    checkpoint_dir=HERE/"horizon_weights"
    checkpoint_dir.mkdir(exist_ok=True)
    params=dict(dataset_sha=hashlib.sha256(path.read_bytes()).hexdigest(),cfg=cfg.to_dict(),
                network_seed=0,replay_seed=100003,global_noise_seed=73501,gammas=[0,.97],
                checkpoints=[2000,5000,10000],batch=256,torch=torch.__version__,numpy=np.__version__)
    (HERE/"horizon_manifest.json").write_text(json.dumps(params,indent=2),encoding="utf8")
    rows,episodes,logs,jobs=[],[],[],[]
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context("spawn")) as pool:
        for gamma in params["gammas"]:
            torch.manual_seed(params["global_noise_seed"])
            torch.cuda.manual_seed_all(params["global_noise_seed"])
            tr=TD3BCTrainer(seeds=(0,),normalizer=norm,device="cuda",gamma=gamma)
            gen=torch.Generator(device="cuda").manual_seed(params["replay_seed"])
            for step in range(1,10001):
                metrics=tr.train_step(replay.sample_multi_seed(1,256,generator=gen))
                if step%500==0: logs.append(dict(gamma=gamma,step=step,**metrics))
                if step in params["checkpoints"]:
                    p=checkpoint_dir/f"gamma{gamma}_step{step}.npz"
                    tr.export_numpy_policy(0).save_npz(p)
                    futures=[pool.submit(eval_numpy_policy_episode_worker,(str(p),cfg,sc,seed,0,False))
                             for sc in SCENARIO_NAMES for seed in (2001,2002,2003)]
                    jobs.append((gamma,step,futures))
                    print("exported",gamma,step,flush=True)
            del tr
        for gamma,step,futures in jobs:
            recs=[f.result() for f in futures]
            episodes.extend([dict(gamma=gamma,step=step,**r) for r in recs])
            row=dict(gamma=gamma,step=step,**summarize_episode_records(recs))
            rows.append(row)
            print(gamma,step,row["Weighted4321_OOB_pct"],row["Obs_Return"],flush=True)
    for name,contents in [("horizon_results",rows),("horizon_episodes",episodes),("horizon_train",logs)]:
        with (HERE/(name+".csv")).open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=list(contents[0])); w.writeheader(); w.writerows(contents)

if __name__=="__main__":
    main()
