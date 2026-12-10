"""Distill the exact fixed validation teacher on the same seeds and strong-shift timestamps."""
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
OUT=HERE/"fixed_teacher"
sys.path.insert(0,str(ROOT))


def teacher(seed):
    import numpy as np
    from closed_loop_eval import _make_baseline_ctrl
    from config import make_v22_2d_config
    from multi_rate_env import MultiRateLeachEnv, fa2d_cmd_to_action
    cfg=make_v22_2d_config(); env=MultiRateLeachEnv(cfg)
    state,info=env.reset(seed=seed)
    pi=_make_baseline_ctrl("GoodSpatialFF_5m",cfg,episode_seed=seed)
    pi.reset(seed=seed*31+17)
    minute=info["obs_1min"]
    pi.bumpless_init(info["fa2d_cmd0"],minute,info["warmup_obs_1min_seq"],dt_min_ref=env.decision_minutes)
    ob=[]; ac=[]
    for _ in range(1440):
        ob.append(state["flat"].copy())
        state,_,term,end,info=env.step(pi.decide(minute,dt_min=5))
        ac.append(fa2d_cmd_to_action(info["fa2d_cmd_m3h"],cfg.plant.fa1_bounds_m3h,cfg.plant.fa2_bounds_m3h))
        for o in info["obs_1min_seq"]:
            pi.observe_minute(o)
        minute=info["obs_1min"]
    assert end and not term
    ph=np.array([r["pH3_true"] for r in env.get_diagnostics()])
    return seed, np.stack(ob),np.stack(ac),float(100*np.mean((ph<3)|(ph>3.5)))


def main():
    if sys.platform=="win32":
        import platform
        def fallback(*args):
            raise OSError("Use native Windows fallback")
        if hasattr(platform,"_wmi_query"):
            platform._wmi_query=fallback
    import numpy as np
    import torch
    from config import make_v22_2d_config
    from closed_loop_eval import eval_numpy_policy_episode_worker
    from offline_interface import StateNormalizer, compute_file_sha256
    from corl_algorithms import build_trainer
    from corl_algorithms.numpy_inference import NumpyOfflinePolicy
    meta=json.loads((HERE.parent/"protocol.json").read_text())
    tr,va,seeds=meta["train_campaigns"],meta["val_campaigns"],meta["train_seeds"]
    f=next((ROOT/"datasets").rglob("*60ep.npz"))
    assert compute_file_sha256(f)==meta["dataset_sha256"] and set(tr).isdisjoint(va)
    with np.load(f) as d:
        assert np.all(d["collect_seed"][:43200].reshape(30,-1)==np.array(tr)[:,None])
        keep=(d["policy_id"][:43200]==2).reshape(30,-1)
        norm=StateNormalizer.fit(d["observations"][:43200])
    OUT.mkdir(exist_ok=True)
    cfg=make_v22_2d_config()
    with ProcessPoolExecutor(max_workers=8) as pool:
        sims={k:(s,a,o) for k,s,a,o in pool.map(teacher,tr+va)}
        with (HERE.parent/"validation.csv").open() as fref:
            orig={int(r["val_seed"]):float(r["OOB_pct"]) for r in csv.DictReader(fref) if r["policy"]=="GoodSpatialFF_5m"}
        assert all(abs(sims[k][2]-orig[k])<.02 for k in va)
        S=np.concatenate([sims[k][0][m] for k,m in zip(tr,keep)])
        A=np.concatenate([sims[k][1][m] for k,m in zip(tr,keep)])
        assert len(S)==len(A)==10656
        print("Fixed teacher matched; training on",len(A),"steps",flush=True)
        device="cuda"
        z=torch.as_tensor(norm.transform(S),device=device); acts=torch.as_tensor(A,device=device)
        torch.manual_seed(71); gen=torch.Generator(device=device).manual_seed(100294)
        model=build_trainer("BC",obs_dim=160,act_dim=2,seeds=tuple(seeds),normalizer=norm,
                            device=device,max_steps=8000)
        for _ in range(8000):
            i=torch.randint(0,len(S),(len(seeds),256),device=device,generator=gen)
            metrics=model.train_step(dict(obs=z[i],actions=acts[i]))
            if not np.isfinite(metrics["bc_mse"]):
                raise ArithmeticError("BC training produced a non-finite loss.")
        jobs=[]; open_loop=[]
        for j in seeds:
            policy=model.export_numpy_policy(j)
            path=policy.save_npz(OUT/f"fixed_teacher_bc_{j}.npz")
            old=NumpyOfflinePolicy.load_npz(HERE/"actors"/f"good_only_{j}.npz")
            for v in va:
                jobs.append((j,v,pool.submit(eval_numpy_policy_episode_worker,(str(path),cfg,cfg.disturbance.scenario,v,j,False))))
                X,Y,_=sims[v]
                for name,p in (("strong_shift_BC",old),("fixed_teacher_BC",policy)):
                    err=np.abs(p.act_batch(X)-Y)*[77.5,52.5]
                    open_loop.append(dict(policy=name,train_seed=j,val_seed=v,mae_fa1=err[:,0].mean(),mae_fa2=err[:,1].mean()))
        rows=[]
        for s,v,j in jobs:
            r=j.result()
            rows.append(dict(train_seed=s,val_seed=v,**{k:r[k] for k in ("OOB_pct","Sludge1_pct","Mean_step_dFa_cmd")}))
    for fn,table in [("fixed_teacher_bc_val4.csv",rows),("one_step_on_teacher_val4.csv",open_loop)]:
        with (OUT/fn).open("w",newline="") as fw:
            w=csv.DictWriter(fw,list(table[0]));w.writeheader();w.writerows(table)
    print("Fixed-teacher BC OOB",np.mean([r["OOB_pct"] for r in rows]),flush=True)

if __name__=="__main__":
    main()
