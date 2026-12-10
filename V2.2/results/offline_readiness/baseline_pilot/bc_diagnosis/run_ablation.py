"""Controlled 8k BC reruns: hide both measured-flow histories, or change demonstration subset."""
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

def main():
    if sys.platform == "win32":
        import platform
        def no_wmi(*args):
            raise OSError("Use the native Windows fallback")
        if hasattr(platform, "_wmi_query"):
            platform._wmi_query = no_wmi
    import numpy as np
    import torch
    from config import make_v22_2d_config
    from closed_loop_eval import eval_numpy_policy_episode_worker
    from offline_interface import load_offline_dataset, StateNormalizer, TorchReplayBuffer, compute_file_sha256
    from corl_algorithms import build_trainer
    from corl_algorithms.numpy_inference import _mlp_forward_np
    meta = json.loads((HERE.parent/"protocol.json").read_text())
    f=next((ROOT/"datasets").rglob("*60ep.npz"))
    assert compute_file_sha256(f)==meta["dataset_sha256"]
    data=load_offline_dataset(f, expected_episode_steps=1440,obs_dim=160,act_dim=2,max_episodes=30)
    assert np.all(data["collect_seed"].reshape(30,-1)==np.array(meta["train_campaigns"])[:,None])
    norm=StateNormalizer.fit(data["observations"])
    seeds=tuple(meta["train_seeds"]); cfg=make_v22_2d_config()
    role_good=data["policy_id"]==2
    rng=np.random.default_rng(20261207)
    matched=np.zeros_like(role_good)
    for e in np.unique(data["episode_id"]):
        ix=np.flatnonzero(data["episode_id"]==e)
        matched[rng.choice(ix,role_good[ix].sum(),replace=False)]=True
    pending=[]; rows=[]
    cols=np.isin(np.arange(160)%8,[1,2])
    with ProcessPoolExecutor(max_workers=8) as pool:
        for variant,mask in [("mixed_hide_flows",np.ones_like(role_good)),("good_only",role_good),
                             ("mixed_matched_n",matched)]:
            torch.manual_seed(71)
            gen=torch.Generator(device="cuda").manual_seed(100294)
            local={k:v[mask] for k,v in data.items()}
            rb=TorchReplayBuffer(local,norm,device="cuda")
            if variant=="mixed_hide_flows":
                rb.obs[:,cols.tolist()]=0
            train=build_trainer("BC",obs_dim=160,act_dim=2,seeds=seeds,normalizer=norm,device="cuda",max_steps=8000)
            for step in range(8000):
                metrics=train.train_step(rb.sample_multi_seed(3,256,generator=gen))
                assert np.isfinite(metrics["bc_mse"])
            for i,s in enumerate(seeds):
                pi=train.export_numpy_policy(i)
                if variant=="mixed_hide_flows":
                    test=norm.transform(data["observations"][:37])
                    test[:,cols]=0
                    expected=np.tanh(_mlp_forward_np(test,pi.weights,prefix="actor_"))
                    pi.weights["actor_w0"][cols,:]=0
                    assert np.allclose(expected,pi.act_batch(data["observations"][:37]),atol=1e-5)
                path=pi.save_npz(HERE/"actors"/f"{variant}_{s}.npz")
                for v in meta["val_campaigns"]:
                    payload=(str(path),cfg,cfg.disturbance.scenario,v,s,False)
                    pending.append((variant,int(mask.sum()),s,v,pool.submit(eval_numpy_policy_episode_worker,payload)))
            print(variant,int(mask.sum()),metrics,flush=True)
        for variant,n,s,v,job in pending:
            r=job.result()
            rows.append(dict(variant=variant, n=n,train_seed=s,val_seed=v,**{k:r[k] for k in
                            ("OOB_pct","Avg_Step_Return","Mean_step_dFa_cmd","Sludge1_pct")}))
    with (HERE/"ablation_val4.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    for var in sorted({r["variant"] for r in rows}):
        sub=[r for r in rows if r["variant"]==var]
        print(var,"val4 x 3",np.mean([r["OOB_pct"] for r in sub]),flush=True)

if __name__=="__main__":
    main()
