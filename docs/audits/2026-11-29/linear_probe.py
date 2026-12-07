"""Post-hoc teacher distillation on complete collection episodes, evaluated in frozen M5.

This is a representation diagnostic, not a new independently trained offline RL baseline.
The teacher itself used the whole original dataset; only student fitting holds out episodes.
All selectors below are fixed before closed-loop evaluation and use observable history only.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from config import make_v2_config
from corl_algorithms.numpy_inference import NumpyOfflinePolicy
from offline_interface import StateNormalizer, SCENARIO_NAMES
from closed_loop_eval import eval_numpy_policy_episode_worker, summarize_episode_records


def feature_maps():
    full = np.eye(140)
    latest = full[:, -7:]
    # 7 current tags + pH 20/100-min means, 15-min slope, and 100-min load/acid means.
    statistics = np.zeros((140, 14), dtype=np.float64)
    statistics[:, :7] = latest
    statistics[np.arange(16,20)*7, 7] = .25
    statistics[np.arange(20)*7, 8] = .05
    statistics[19*7, 9], statistics[16*7, 9] = 1/15, -1/15
    for tag in (1, 2): statistics[np.arange(20)*7+tag, 10] = .05
    for tag in (3, 4): statistics[np.arange(20)*7+tag, 11] = .05
    statistics[np.arange(20)*7+5, 12] = .05
    statistics[np.arange(20)*7+6, 13] = .05
    return {"full_140": full, "latest_7": latest, "physical_stats_14": statistics}


def fit_tanh_ridge(features, target, l2=1e-4):
    # Same six damped Gauss-Newton refinement steps used by the repository.
    mu = features.mean(axis=0)
    sd = features.std(axis=0)+1e-3
    z = (features-mu)/sd
    a = target.reshape(-1)
    n,d = z.shape
    zm = z.mean(axis=0)
    zc = z-zm
    w = np.linalg.solve(zc.T@zc/n+l2*np.eye(d), zc.T@(a-a.mean())/n)
    b = float(np.arctanh(np.clip(a.mean(),-.95,.95))-zm@w)
    for _ in range(6):
        pred = np.tanh(np.clip(z@w+b,-8,8))
        residual = pred-a
        sech2 = 1-pred*pred
        diag = sech2*sech2/n
        h = np.empty((d+1,d+1))
        h[:d,:d] = (z.T*diag)@z+(l2+1e-4)*np.eye(d)
        h[:d,d] = h[d,:d] = np.sum(z*diag[:,None],axis=0)
        h[d,d] = diag.sum()+1e-4
        grad = np.append(z.T@(residual*sech2)/n+l2*w, np.mean(residual*sech2))
        step = np.linalg.solve(h,grad)
        w -= .85*step[:d]
        b -= .85*step[d]
    return w,b,mu,sd


def score(pred,target):
    error = np.asarray(pred).reshape(-1)-np.asarray(target).reshape(-1)
    return {"r2_teacher":float(1-np.sum(error**2)/np.sum((target-target.mean())**2)),
            "rmse_m3h":float(85*np.mean(error**2)**.5),
            "mae_m3h":float(85*np.mean(abs(error))),
            "p95_abs_error_m3h":float(85*np.percentile(abs(error),95))}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main():
    from collect_dataset import build_v2_collection_schedule, _collect_single_episode
    HERE.mkdir(parents=True,exist_ok=True)
    with np.load(ROOT/"datasets/zhuye_v2_mixed.npz",allow_pickle=False) as packed:
        d=dict(packed)
    cfg=make_v2_config("M5")
    task=build_v2_collection_schedule()[0]
    assert task["collect_seed"]==1000
    r=_collect_single_episode((task,cfg))
    for k in ("observations","next_observations","actions","rewards","terminals","timeouts"):
        assert np.array_equal(d[k][:576],r[k]), ("M5 replay differs",k)
    print("Fresh M5 seed1000 replay exactly equals archived 576 transitions.",flush=True)
    teacher_path=ROOT/"checkpoints/TD3_BC/seed0/best_obs_numpy.npz"
    teacher=NumpyOfflinePolicy.load_npz(teacher_path)
    x=d["observations"]
    target=np.concatenate([teacher.act_batch(x[i:i+4096]) for i in range(0,len(x),4096)])[:,0].astype(float)
    heldout=d["episode_id"]%5==0
    norm=StateNormalizer.fit(x[~heldout])
    offline_rows=[]
    summaries=[]
    episode_rows=[]
    with tempfile.TemporaryDirectory(prefix="zhuye_linear_diagnostic_") as tmp:
        models={"teacher_TD3_BC":teacher_path}
        for name,p in feature_maps().items():
            features=x@p
            w,b,mu,sd=fit_tanh_ridge(features[~heldout],target[~heldout])
            # Exactly embed a linear transform of raw history in a 140-input NumPy policy.
            raw_w=p@(w/sd)
            raw_b=b-(mu/sd)@w
            embedded_w=(norm.std*raw_w).astype(np.float32)
            embedded_b=np.float32(raw_b+norm.mean@raw_w)
            policy=NumpyOfflinePolicy({"algo":"LINEAR_BC", "obs_mean":norm.mean, "obs_std":norm.std,
                "weights":{"actor_w0":embedded_w[:,None], "actor_b0":np.array([embedded_b]),
                           "actor_n_layers":np.array(1,dtype=np.int32)}})
            direct=np.tanh((features[heldout]-mu)/sd@w+b)
            embedded=policy.act_batch(x[heldout])[:,0]
            assert np.max(abs(direct-embedded))<1e-5
            for split,mask in (("fit_160_episodes",~heldout),("heldout_40_episodes",heldout)):
                offline_rows.append({"student":name,"split":split,"num_rows":int(mask.sum()),
                                     **score(policy.act_batch(x[mask])[:,0],target[mask])})
            models[name]=policy.save_npz(Path(tmp)/(name+".npz"))
        jobs=[(name,(str(path),cfg,sc,seed,0,False)) for name,path in models.items()
              for sc in SCENARIO_NAMES for seed in (2001,2002,2003)]
        with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context("spawn")) as pool:
            results=list(pool.map(eval_numpy_policy_episode_worker,[job for _,job in jobs]))
        for (name,_),rec in zip(jobs,results):
            episode_rows.append({"model":name,**rec})
        for name in models:
            summary=summarize_episode_records([r for r in episode_rows if r["model"]==name])
            summaries.append({"model":name,**summary})
    write_csv(HERE/"linear_probe_offline.csv",offline_rows)
    write_csv(HERE/"linear_probe_episodes.csv",episode_rows)
    write_csv(HERE/"linear_probe_summary.csv",summaries)
    for row in offline_rows: print(row,flush=True)
    for row in summaries:
        print({k:row[k] for k in ("model","Weighted4321_OOB_pct","Obs_Return","Worst_Ep_OOB_pct","Mean_step_dFa_cmd")},flush=True)
    spec={"environment":"M5", "teacher":str(teacher_path.relative_to(ROOT)),
          "heldout_episode_rule":"episode_id % 5 == 0; 40 whole episodes; teacher was trained on all 200",
          "fit_objective":"MSE(tanh(linear(features)), teacher_action) + 1e-4 * squared_weight_norm",
          "solver":"six fixed damped Gauss-Newton steps; no closed-loop hyperparameter search",
          "eval_scenarios":list(SCENARIO_NAMES),"eval_seeds":[2001,2002,2003],
          "feature_maps":{k:v.tolist() for k,v in feature_maps().items()}}
    (HERE/"linear_probe_spec.json").write_text(json.dumps(spec,indent=2),encoding="utf8")

if __name__=="__main__":main()
