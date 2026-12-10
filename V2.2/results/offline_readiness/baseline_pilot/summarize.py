"""Verify pilot completeness and aggregate by training seed on matched val campaigns."""
import csv
import itertools
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

pilot = Path(__file__).resolve().parent
here = pilot / "long_iql" if "--long-iql" in sys.argv else pilot
meta = json.loads((here / "protocol.json").read_text())
val = meta["val_campaigns"]
seeds, checkpoints = meta["train_seeds"], meta["checkpoints"]
refs = ["Behavior_Pool", "GoodSpatialFF_5m"]
with (here / "validation.csv").open() as f:
    rows = list(csv.DictReader(f))
mapping = {(r["policy"], int(r["train_seed"]), int(r["step"]), int(r["val_seed"])): r for r in rows}
required = set(itertools.product(meta["algos"], seeds, checkpoints, val))
required.update(itertools.product(refs, [-1], [0], val))
assert len(mapping) == len(rows) and set(mapping) == required
for r in rows:
    assert all(math.isfinite(float(r[k])) for k in ("OOB_pct", "Avg_Step_Return", "Sat_pct", "Mean_step_dFa_cmd"))
    assert 0 <= float(r["OOB_pct"]) <= 100 and -1 <= float(r["Avg_Step_Return"]) <= 1
g1 = json.loads((pilot.parents[2] / "gate1_env_audit.json").read_text(encoding="utf-8"))
for ref in refs:
    m = mean(float(mapping[ref,-1,0,v]["OOB_pct"]) for v in val)
    assert abs(m - g1["check6_val_baseline_ordering"]["val_4_summary"][ref]["All_OOB_pct"]) < .05

summary = []
for k in [*refs, *meta["algos"]]:
    for st in ([0] if k in refs else checkpoints):
        ids = [-1] if k in refs else seeds
        matched = [mapping[k, s, st, v] for s in ids for v in val]
        avgs = [mean(float(mapping[k,s,st,v]["OOB_pct"]) for v in val) for s in ids]
        out = dict(policy=k, step=st, oob_pct=mean(avgs), seed_sd=stdev(avgs) if len(ids)>1 else 0,
                   seed_min=min(avgs),seed_max=max(avgs), worst_rollout=max(float(r["OOB_pct"]) for r in matched),
                   mean_reward=mean(float(r["Avg_Step_Return"]) for r in matched),
                   mean_valve_travel=mean(float(r["Mean_step_dFa_cmd"]) for r in matched),
                   mean_sludge_pct=mean(float(r["Sludge1_pct"]) for r in matched))
        for ref in refs:
            out["paired_wins_vs_"+ref] = sum(float(r["OOB_pct"]) < float(mapping[ref,-1,0,int(r["val_seed"])]["OOB_pct"]) for r in matched)
        summary.append(out)
with (here / "summary.csv").open("w",newline="") as f:
    writer = csv.DictWriter(f, list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
for r in summary:
    print(r["policy"],r["step"],*(round(r[k],3) for k in ("oob_pct","seed_min","seed_max","mean_reward","mean_valve_travel","paired_wins_vs_Behavior_Pool")))
