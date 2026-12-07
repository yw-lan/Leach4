"""Read-only cross-check of new difficulty diagnostics against episode data and original artifacts."""
import csv
import json
import hashlib
import ast
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from closed_loop_eval import summarize_episode_records
from config import make_v2_config
from offline_interface import StateNormalizer

def read(path):
    with path.open(encoding="utf8") as f:return list(csv.DictReader(f))

def main():
    notes={}
    for prefix,keys,suffix in [("linear_probe",["model"],"summary"),("horizon",["gamma","step"],"results")]:
        ep=read(HERE/(prefix+"_episodes.csv"))
        summary=read(HERE/(prefix+"_"+suffix+".csv"))
        for row in summary:
            sub=[r for r in ep if all(r[k]==row[k] for k in keys)]
            assert len(sub)==12
            cooked=[{k:(v if k in ("model","algo","scenario") else float(v)) for k,v in r.items()} for r in sub]
            ag=summarize_episode_records(cooked)
            for k in ("Weighted4321_OOB_pct","Obs_Return","Worst_Ep_OOB_pct"):
                assert np.isclose(ag[k],float(row[k]),atol=1e-9,rtol=0),(prefix,k)
        notes[prefix]={"episode_count":len(ep),"aggregate_count":len(summary)}
    for name,stage in [("zhuye_v2_mixed","M5"),("zhuye_m6_mixed","M6")]:
        path=ROOT/"datasets"/(name+".npz")
        meta=json.loads(path.with_suffix(".metadata.json").read_text())
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        assert sha==meta["sha256"]
        assert meta["config_snapshot"]["ablation_stage"]==stage
        d=dict(np.load(path))
        diag=dict(np.load(path.with_name(name+"_diagnostics.npz")))
        ph=diag["pH3_true_5m"]
        notes[stage]={"dataset_sha256":sha,"mean_reward":float(d["rewards"].mean()),
                      "reward_above_point8_fraction":float(np.mean(d["rewards"]>.8)),
                      "block_end_true_OOB_pct":float(100*np.mean((ph<3)|(ph>3.5)))}
        if stage=="M6":
            assert json.loads(json.dumps(make_v2_config("M6").to_dict()))==meta["config_snapshot"]
            norm=StateNormalizer.fit(d["observations"])
            pol=dict(np.load(ROOT/"m6_ablation_out/checkpoints/TD3_BC/seed0/final_numpy.npz"))
            assert np.array_equal(pol["__obs_mean"],norm.mean)
            assert np.array_equal(pol["__obs_std"],norm.std)
    roots=json.loads((HERE/"buffer_probe.json").read_text(encoding="utf8"))
    for row in roots:
        assert row["target_root_status"]=="certified_by_stationary_residual"
        assert row["max_scaled_stationary_residual"]<1e-7
        for label,target in (("350",3.5),("325",3.25),("300",3.)):
            assert abs(row["equilibrium_pH_"+label]-target)<1e-8
        assert np.isclose(row["equilibrium_width_m3h"],row["equilibrium_fa_300"]-row["equilibrium_fa_350"],atol=1e-10,rtol=0)
    notes["nominal_stationary_widths_m3h"]={r["kind"]:r["equilibrium_width_m3h"] for r in roots}
    boundary=json.loads((HERE/"fe_boundary_probe.json").read_text(encoding="utf8"))
    for stage,name in (("M5","zhuye_v2_mixed"),("M6","zhuye_m6_mixed")):
        path=ROOT/"datasets"/(name+"_diagnostics.npz")
        assert boundary[stage]["archive_sha256"]==hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as d:
            assert boundary[stage]["Fe3_zero_count"]==int((d["c_fe3_true_5m"]==0).sum())
        b=next(r for r in boundary[stage]["boundary_rates"] if r["pH"]==3.5)
        assert np.isclose(b["actual_source_Fe3_gl_min"],-b["Fe3_consumption_gl_min"],rtol=1e-10,atol=1e-30)
        if stage=="M5":assert b["created_total_Fe_gl_after_clipped_RK4"]==0
        else:assert b["created_total_Fe_gl_after_clipped_RK4"]>0
        notes[stage]["block_end_zero_Fe3_count"]=boundary[stage]["Fe3_zero_count"]
    notes["boundary_counterexample"]="actual reaction/RK4 methods create iron in an initially iron-free closed M6 tank; not a measure of full trajectory error"
    for p in HERE.glob("*.py"):ast.parse(p.read_text(encoding="utf-8-sig"))
    paths=[ROOT/f for f in ("config.py","leach_plant.py","disturbances.py","multi_rate_env.py","closed_loop_eval.py",
                           "corl_algorithms/td3_bc.py","offline_interface.py")]
    paths+=list(HERE.glob("*.py"))
    notes["source_hashes_at_verification"]={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (HERE/"difficulty_verification.json").write_text(json.dumps(notes,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in notes.items() if k!="source_hashes_at_verification"},indent=2))

if __name__=="__main__":main()
