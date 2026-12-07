"""Diagnostic only: replay frozen seed-0 actors on S3 with or without the FF-PID slew envelope.
Does not implement the PID feedback cut or an SIS. Uses validation seeds only.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from config import make_v2_config
from multi_rate_env import MultiRateLeachEnv, action_to_fa_cmd, evaluate_5min_episode_metrics
from corl_algorithms.numpy_inference import NumpyOfflinePolicy

def replay(job):
    algo, step, seed, envelope = job
    env = MultiRateLeachEnv(make_v2_config("M5"))  # default S3
    obs, info = env.reset(seed=seed)
    p = NumpyOfflinePolicy.load_npz(ROOT/f"checkpoints/{algo}/seed0/step_{step}_numpy.npz")
    prev = info["fa_cmd0"]
    up = env.cfg.controller.slew_up_m3h_per_min * 1.45 * env.decision_minutes
    down = env.cfg.controller.slew_down_m3h_per_min * 1.15 * env.decision_minutes
    ds, rsum, exceed = [], 0., 0
    for _ in range(env.episode_steps):
        req = action_to_fa_cmd(p.act_single(obs["flat"]))
        limited = np.clip(req, prev-down, prev+up)
        exceed += abs(req-limited) > 1e-6
        cmd = limited if envelope else req
        obs,r,_,_,info = env.step(cmd)
        rsum += r
        ds.append(info["cmd_delta_m3h"])
        prev = cmd
    v = evaluate_5min_episode_metrics(env.get_diagnostics(), rsum, ds)
    return dict(algo=algo,step=step,env_seed=seed,ff_slew_on=envelope,ff_slew_exceed_pct=100*exceed/len(ds),
                OOB_pct=v["OOB_pct"], Obs_Return=rsum, mean_abs_cmd_delta=v["Mean_step_dFa_cmd"])

if __name__ == "__main__":
    jobs = [(a,k,s,e) for a,k in [("TD3_BC",7500),("CQL",80000)] for s in (2001,2002,2003) for e in (False,True)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(replay,jobs))
    with (HERE/"authority_probe.csv").open("w",newline="",encoding="utf8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    for a,k in [("TD3_BC",7500),("CQL",80000)]:
        for e in [False,True]:
            sub=[r for r in rows if r["algo"]==a and r["ff_slew_on"]==e]
            print(a,k,e,{key:round(float(np.mean([r[key] for r in sub])),3) for key in ("OOB_pct","Obs_Return","ff_slew_exceed_pct")})
