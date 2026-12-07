"""Reproduce the archived V2 convergence statistics without training or simulator access.

Run python docs/audits/2026-11-28/curve_audit.py from any directory (Python 3.10+).
Writes only CSV files alongside this script. SD is across training seeds, ddof=0.
Uses the raw final episode records only to cross-check the selected models, never to select them.
"""
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import correlation, mean, pstdev

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parents[2] / "results"
STEPS = [0, 250, 500, 1000, 2000, 3500, 5000, 7500, 10000, 15000,
         20000, 30000, 40000, 50000, 65000, 80000]
OOB, RET = "Weighted4321_OOB_pct", "Obs_Return"
METRICS = [OOB, RET, "OAR_below30_pct", "UAR_above35_pct", "Mean_step_dFa_cmd", "Sat_pct"]


def read(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def export(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def weights(m):
    return sum(m[k] * w for k, w in zip(("S1", "S2", "S3", "S4"), (.2, .3, .4, .1)))


def corr(rows):
    return correlation([float(r[OOB]) for r in rows], [float(r[RET]) for r in rows])


def main():
    curves = read("corl_learning_curves.csv")
    finals = read("corl_final_seed_summaries.csv")
    episodes = read("corl_final_test_episodes.csv")
    summary = read("corl_benchmark_summary.csv")
    assert (len(curves), len(finals), len(episodes)) == (384, 48, 672)
    grid, by_run, final, by_run_episodes = defaultdict(list), defaultdict(list), {}, defaultdict(list)
    for row in curves:
        a, s, t = row["algo"], int(row["train_seed"]), int(row["step"])
        grid[a, t].append(row)
        by_run[a, s].append(row)
        assert isclose(weights({k: float(row[k + "_OOB_pct"]) for k in ["S1", "S2", "S3", "S4"]}),
                       float(row[OOB]), abs_tol=1e-11)
    for row in finals:
        key = row["algo"], int(row["train_seed"]), row["track"]
        assert key not in final
        final[key] = row
    for row in episodes:
        assert row["track"] == "best_obs"
        by_run_episodes[row["algo"], int(row["train_seed"])].append(row)
    assert len(grid) == 128 and len(by_run) == 24
    group_rows, bcq_rows, selection_rows = [], [], []
    for (a, t), group in sorted(grid.items()):
        assert sorted(int(r["train_seed"]) for r in group) == [0, 1, 2]
        out = {"algo": a, "step": t, "train_seeds": 3}
        for m in METRICS:
            v = [float(r[m]) for r in group]
            out[m + "_mean"] = mean(v)
            out[m + "_sd0"] = pstdev(v)
        group_rows.append(out)
        if a == "BCQ":
            for r in sorted(group, key=lambda x: int(x["train_seed"])):
                bcq_rows.append({k: r[k] for k in ("train_seed", "step", *METRICS)})
    for (a, s), group in sorted(by_run.items()):
        group = sorted(group, key=lambda r: int(r["step"]))
        assert [int(r["step"]) for r in group] == STEPS
        selected = max(group, key=lambda r: float(r[RET]))
        oob_best = min(group, key=lambda r: float(r[OOB]))  # diagnostic only
        best, last = final[a, s, "best_obs"], final[a, s, "final"]
        assert selected["step"] == best["selected_step"] and last["selected_step"] == "80000"
        eps = by_run_episodes[a, s]
        assert len(eps) == 28 and all(r["selected_step"] == selected["step"] for r in eps)
        sc = defaultdict(list)
        for r in eps:
            sc[r["scenario"][:2]].append(r)
        assert len(sc) == 4 and all(sorted(int(r["seed"]) for r in g) == list(range(2004, 2011))
                                     for g in sc.values())
        assert isclose(weights({k: mean(float(r["OOB_pct"]) for r in g) for k, g in sc.items()}),
                       float(best[OOB]), abs_tol=1e-11)
        assert isclose(mean(float(r[RET]) for r in eps), float(best[RET]), abs_tol=1e-10)
        selection_rows.append(dict(algo=a, train_seed=s, selected_step=selected["step"],
                                   validation_return=selected[RET], validation_w_oob=selected[OOB],
                                   min_validation_w_oob_step_diagnostic_only=oob_best["step"],
                                   min_validation_w_oob_diagnostic_only=oob_best[OOB],
                                   id_selected_w_oob=best[OOB], id_final_w_oob=last[OOB],
                                   id_selected_return=best[RET], id_final_return=last[RET],
                                   validation_corr_all_16=corr(group),
                                   validation_corr_10k_through_80k=corr(group[8:])))
    for r in summary:
        if r["track"] == "baseline":
            continue
        tag = {"final_80k": "final", "best_Obs_Return": "best_obs"}[r["track"]]
        vals = [float(final[r["method"], s, tag][OOB]) for s in (0, 1, 2)]
        assert isclose(mean(vals), float(r["Weighted4321_OOB_mean"]), abs_tol=.005000001)
        assert isclose(pstdev(vals), float(r["Weighted4321_OOB_std"]), abs_tol=.005000001)
    export("curve_summary.csv", group_rows)
    export("bcq_per_seed.csv", bcq_rows)
    export("selection_audit.csv", selection_rows)
    print(f"Verified {len(group_rows)} checkpoints, {len(bcq_rows)} BCQ seed-points, "
          f"{len(selection_rows)} choices, {len(episodes)} held-out ID episodes.")
    print(f"Pooled validation correlation = {corr(curves):.6f}. "
          f"Different return-max / OOB-min steps: "
          f"{sum(r['selected_step'] != r['min_validation_w_oob_step_diagnostic_only'] for r in selection_rows)}/24.")


if __name__ == "__main__":
    main()
