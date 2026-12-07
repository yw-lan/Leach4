"""Step 1.5 / Step 2: 5-minute baseline calibration gate prior to offline dataset collection.

Evaluates `5 min` Manual / IndustrialPID / FeedforwardPID(medium) alongside `1 min` native
Manual / IndustrialPID / FeedforwardPID(medium) on the EXACT same post-100-min warm-up timeline
over seeds `2001-2003 x S1-S4` (12 episodes per controller).

Three Mandatory Gates (V3.1 Section III.4):
    1. Ordering preserved (S2-S4 non-stationary OOB): Manual_5m > IndustrialPID_5m > FeedforwardPID_5m
    2. FeedforwardPID degradation bound: OOB(FFPID_5m) <= OOB(FFPID_1m) + 6.0 percentage points
    3. Manual realistic range: 35.0% <= OOB(Manual_5m) <= 45.0%

If any gate fails at `fb_5min_gain_scale = 1.0`, searches the single unified gain grid
`{1.0, 0.85, 0.7, 0.55}` (leaving Manual untouched) and writes `results/baseline_5min_calibration.csv`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import multiprocessing as mp
from pathlib import Path
import time
import pandas as pd

from closed_loop_eval import (
    CURVE_EVAL_SEEDS,
    eval_baseline_worker,
    summarize_episode_records,
)
from config import LeachBenchmarkConfig
from offline_interface import SCENARIO_NAMES

GAIN_GRID: tuple[float, ...] = (1.00, 0.85, 0.70, 0.55)


def evaluate_controller_set(
    cfg: LeachBenchmarkConfig,
    controllers: list[str],
    seeds: tuple[int, ...] = CURVE_EVAL_SEEDS,
    *,
    max_workers: int = 12,
) -> list[dict]:
    payloads = [
        (cfg, ctrl_kind, scen, seed, False)
        for ctrl_kind in controllers
        for scen in SCENARIO_NAMES
        for seed in seeds
    ]
    if max_workers <= 1:
        return [eval_baseline_worker(p) for p in payloads]
    with ProcessPoolExecutor(max_workers=int(max_workers), mp_context=mp.get_context("spawn")) as pool:
        return list(pool.map(eval_baseline_worker, payloads))


def check_three_gates(summary_by_ctrl: dict[str, dict[str, float]]) -> tuple[bool, dict[str, bool], str]:
    man5 = summary_by_ctrl["Manual_5m"]["NonStat_OOB_pct"]
    ind5 = summary_by_ctrl["IndustrialPID_5m"]["NonStat_OOB_pct"]
    ff5 = summary_by_ctrl["FeedforwardPID_5m"]["NonStat_OOB_pct"]
    ff1 = summary_by_ctrl["FeedforwardPID_1m"]["NonStat_OOB_pct"]

    # Check both S2-S4 non-stationary and all-scenario FF degradation
    ff5_all = summary_by_ctrl["FeedforwardPID_5m"]["All_OOB_pct"]
    ff1_all = summary_by_ctrl["FeedforwardPID_1m"]["All_OOB_pct"]

    gate1_order = (man5 > ind5) and (ind5 > ff5)
    gate2_ff_deg = (ff5 <= ff1 + 6.0) and (ff5_all <= ff1_all + 6.0)
    gate3_manual_band = 35.0 <= man5 <= 45.0

    passed = gate1_order and gate2_ff_deg and gate3_manual_band
    detail = (
        f"Gate1(Order {man5:.2f}% > {ind5:.2f}% > {ff5:.2f}%)={gate1_order} | "
        f"Gate2(FF5-FF1 NonStat={ff5 - ff1:+.2f}pp, All={ff5_all - ff1_all:+.2f}pp <= +6.0pp)={gate2_ff_deg} | "
        f"Gate3(Manual5 NonStat={man5:.2f}% in [35, 45]%)={gate3_manual_band}"
    )
    return passed, {"gate1_order": gate1_order, "gate2_ff_deg": gate2_ff_deg, "gate3_manual_band": gate3_manual_band}, detail


def run_calibration(max_workers: int = 12) -> tuple[float, pd.DataFrame, str]:
    t0 = time.perf_counter()
    base_cfg = LeachBenchmarkConfig()

    # 1. Run 1-min native baselines + 5-min Manual once (invariant to fb_5min_gain_scale)
    fixed_ctrls = ["Manual_1m", "IndustrialPID_1m", "FeedforwardPID_1m", "Manual_5m"]
    fixed_records = evaluate_controller_set(base_cfg, fixed_ctrls, CURVE_EVAL_SEEDS, max_workers=max_workers)

    selected_gain = 1.00
    all_grid_rows: list[dict] = []
    chosen_records: list[dict] = []
    report_lines: list[str] = [
        "======================================================================================",
        "  株冶湿法炼锌前三槽仿真器 — 第 1.5 步：5 min 基线标定门槛核验报告 (Seeds 2001-2003)",
        "======================================================================================",
    ]

    for g in GAIN_GRID:
        cfg_g = copy.deepcopy(base_cfg)
        cfg_g.controller.fb_5min_gain_scale = float(g)
        pid5_records = evaluate_controller_set(
            cfg_g, ["IndustrialPID_5m", "FeedforwardPID_5m"], CURVE_EVAL_SEEDS, max_workers=max_workers
        )
        comb = fixed_records + pid5_records
        sum_map = {
            c: summarize_episode_records([r for r in comb if r["controller"] == c])
            for c in [*fixed_ctrls, "IndustrialPID_5m", "FeedforwardPID_5m"]
        }
        ok, gates, msg = check_three_gates(sum_map)
        report_lines.append(f"[Grid fb_5min_gain_scale = {g:.2f}] PASS={ok} | {msg}")

        for ctrl_name, s_dict in sum_map.items():
            all_grid_rows.append(
                {
                    "fb_5min_gain_scale": g,
                    "controller": ctrl_name,
                    "passed_all_gates": ok,
                    **gates,
                    **s_dict,
                }
            )
        if ok:
            selected_gain = float(g)
            chosen_records = comb
            break
        if not chosen_records:
            chosen_records = comb

    # Also preview the 3 noisy FF styles at the selected gain to confirm clear pH/OOB separation
    cfg_sel = copy.deepcopy(base_cfg)
    cfg_sel.controller.fb_5min_gain_scale = selected_gain
    behav_ctrls = ["Behav_ff_conservative", "Behav_ff_medium", "Behav_ff_aggressive"]
    behav_records = evaluate_controller_set(cfg_sel, behav_ctrls, CURVE_EVAL_SEEDS, max_workers=max_workers)
    for b_ctrl in behav_ctrls:
        sub_b = [r for r in behav_records if r["controller"] == b_ctrl]
        s_b = summarize_episode_records(sub_b)
        mean_fa = float(pd.DataFrame(sub_b)["Mean_Fa_cmd_m3h"].mean())
        all_grid_rows.append(
            {
                "fb_5min_gain_scale": selected_gain,
                "controller": b_ctrl,
                "passed_all_gates": True,
                "gate1_order": True,
                "gate2_ff_deg": True,
                "gate3_manual_band": True,
                **s_b,
            }
        )
        report_lines.append(
            f"  [Behavior Preview @ gain={selected_gain:.2f}] {b_ctrl:22s} | "
            f"NonStat_OOB={s_b['NonStat_OOB_pct']:5.2f}% | All_OOB={s_b['All_OOB_pct']:5.2f}% | "
            f"OAR<3.0={s_b['OAR_below30_pct']:5.2f}% | UAR>3.5={s_b['UAR_above35_pct']:5.2f}% | "
            f"Mean_Fa_cmd={mean_fa:6.2f} m3/h"
        )

    df_summary = pd.DataFrame(all_grid_rows)
    elapsed = time.perf_counter() - t0

    report_lines.append("--------------------------------------------------------------------------------------")
    report_lines.append(f"Selected fb_5min_gain_scale = {selected_gain:.2f} (elapsed = {elapsed:.2f} s)")
    report_lines.append("")
    report_lines.append("Per-Controller Summary at Selected Gain (Seeds 2001-2003 x S1-S4, post-100m warmup):")
    sel_df = df_summary[
        (df_summary["fb_5min_gain_scale"] == selected_gain)
        & (~df_summary["controller"].str.startswith("Behav_"))
    ][
        [
            "controller",
            "S1_OOB_pct",
            "S2_OOB_pct",
            "S3_OOB_pct",
            "S4_OOB_pct",
            "NonStat_OOB_pct",
            "Weighted4321_OOB_pct",
            "All_OOB_pct",
            "RMSE_325",
            "Mean_step_dFa_cmd",
            "P95_Fe3_gl",
            "Mean_ZnEff_pct",
            "Obs_Return",
        ]
    ].round(2)
    report_lines.append(sel_df.to_string(index=False))
    report_text = "\n".join(report_lines) + "\n"
    return selected_gain, df_summary, report_text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    selected_gain, df_sum, report_text = run_calibration(max_workers=args.workers)
    csv_path = res_dir / "baseline_5min_calibration.csv"
    txt_path = res_dir / "baseline_5min_calibration_report.txt"
    df_sum.to_csv(csv_path, index=False)
    txt_path.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"Saved calibration table -> {csv_path}")


if __name__ == "__main__":
    main()
