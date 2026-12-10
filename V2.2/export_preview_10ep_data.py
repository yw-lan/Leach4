"""Export full 5-min & 1-min time-series data for all 10 representative 120h V2.2-2D preview campaigns.

Reuses `select_10_representative_weeks` and `_simulate_week_pair` from `preview_v22_120h_10ep.py`
to guarantee bit-for-bit identity with the 10 preview PNG figures in `V2.2/figs/v2_2_2d_60ep/campaigns_120h/`.

Outputs saved under `V2.2/figs/v2_2_2d_60ep/campaigns_120h/data/`:
  - `v22_campaign_01..10_<archetype>_seed<SEED>_5min.csv`  (1,440 rows, formal 4..124h 5-min decision steps)
  - `v22_campaign_01..10_<archetype>_seed<SEED>_1min.csv`  (7,200 rows, formal 4..124h 1-min plant/DCS steps)
  - `v22_preview_10campaigns_5min.xlsx`                    (11-sheet Excel workbook: Summary + 10 weeks)
  - `v22_preview_10campaigns_all.npz`                      (compact NumPy archive of all 10 weeks)
  - `summary_10campaigns.csv`                              (KPI & regime summary table)
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import openpyxl

ROOT_V22 = Path(__file__).resolve().parent
if str(ROOT_V22) not in sys.path:
    sys.path.insert(0, str(ROOT_V22))

from disturbances import REGIME_ID_TO_NAME
from preview_v22_120h_10ep import _simulate_week_pair, select_10_representative_weeks

COLS_5M = [
    "step_5m", "time_hr", "regime_id", "regime_name", "role_name",
    "pH3_meas", "pH3_true",
    "Fa1_cmd", "Fa2_cmd", "Fa_tot_cmd",
    "Fa1_meas", "Fa2_meas", "Fa_tot_meas",
    "Fsup_meas", "Fmix_meas",
    "M1_meas", "M2_meas", "M3_meas", "M_tot_meas",
    "Fsup_true", "Fmix_true",
    "M1_true", "M2_true", "M3_true", "M_tot_true",
    "Cf_true_gl", "beta_sol_true", "s_zno_1_gl", "reward_5m",
    "TrueLatent_pH3_true", "Oracle_pH3_true", "Oracle_Fa1_cmd", "Oracle_Fa2_cmd",
]

COLS_1M = [
    "minute_idx", "time_hr", "regime_id", "regime_name", "role_name",
    "pH3_meas", "pH3_true",
    "Fa1_cmd", "Fa2_cmd", "Fa_tot_cmd",
    "Fa1_meas", "Fa2_meas", "Fa_tot_meas",
    "Fsup_meas", "Fmix_meas",
    "M1_meas", "M2_meas", "M3_meas", "M_tot_meas",
    "Fsup_true", "Fmix_true",
    "M1_true", "M2_true", "M3_true", "M_tot_true",
    "Cf_true_gl", "beta_sol_true", "s_zno_1_gl",
    "TrueLatent_pH3_true", "Oracle_pH3_true", "Oracle_Fa1_cmd", "Oracle_Fa2_cmd",
]


def _extract_1m_rows(sim: dict[str, Any]) -> list[list[Any]]:
    db = sim["diag_b_kept"]
    dtl = sim["diag_tl_kept"]
    do = sim["diag_o_kept"]
    roles_5m = sim["step_roles"]
    rows: list[list[Any]] = []
    for m_idx, (d, dl, dov) in enumerate(zip(db, dtl, do)):
        rid = int(d["regime_id"])
        rn = REGIME_ID_TO_NAME[rid]
        role = str(roles_5m[min(len(roles_5m) - 1, m_idx // 5)])
        fa1_c, fa2_c = float(d["fa1_cmd_m3h"]), float(d["fa2_cmd_m3h"])
        fa1_m, fa2_m = float(d["fa1_meas_m3h"]), float(d["fa2_meas_m3h"])
        m1_m, m2_m, m3_m = float(d["m1_meas_th"]), float(d["m2_meas_th"]), float(d["m3_meas_th"])
        m1_t, m2_t, m3_t = float(d["m1_true_th"]), float(d["m2_true_th"]), float(d["m3_true_th"])
        rows.append([
            m_idx + 1,
            round(4.0 + (m_idx + 1) / 60.0, 5),
            rid, rn, role,
            round(float(d["pH3_meas"]), 5), round(float(d["pH3_true"]), 5),
            round(fa1_c, 4), round(fa2_c, 4), round(fa1_c + fa2_c, 4),
            round(fa1_m, 4), round(fa2_m, 4), round(fa1_m + fa2_m, 4),
            round(float(d["fsup_meas_m3h"]), 4), round(float(d["fmix_meas_m3h"]), 4),
            round(m1_m, 4), round(m2_m, 4), round(m3_m, 4), round(m1_m + m2_m + m3_m, 4),
            round(float(d["fsup_true_m3h"]), 4), round(float(d["fmix_true_m3h"]), 4),
            round(m1_t, 4), round(m2_t, 4), round(m3_t, 4), round(m1_t + m2_t + m3_t, 4),
            round(float(d["cf_true_gl"]), 4), round(float(d["beta_sol_true"]), 5),
            round(float(d["s_zno_1_gl"]), 4),
            round(float(dl["pH3_true"]), 5), round(float(dov["pH3_true"]), 5),
            round(float(dov["fa1_cmd_m3h"]), 4), round(float(dov["fa2_cmd_m3h"]), 4),
        ])
    return rows


def _extract_5m_rows(sim: dict[str, Any]) -> list[list[Any]]:
    db = sim["diag_b_kept"]
    dtl = sim["diag_tl_kept"]
    do = sim["diag_o_kept"]
    roles_5m = sim["step_roles"]
    fa1_5 = sim["step_fa1"]
    fa2_5 = sim["step_fa2"]
    rews_5 = sim["step_rews"]
    n_steps = len(roles_5m)
    rows: list[list[Any]] = []
    for k in range(n_steps):
        # End-of-5min-step frame (exact sample observed at decision step completion)
        m_end = (k + 1) * 5 - 1
        d, dl, dov = db[m_end], dtl[m_end], do[m_end]
        rid = int(d["regime_id"])
        rn = REGIME_ID_TO_NAME[rid]
        fa1_c, fa2_c = float(fa1_5[k]), float(fa2_5[k])
        fa1_m, fa2_m = float(d["fa1_meas_m3h"]), float(d["fa2_meas_m3h"])
        m1_m, m2_m, m3_m = float(d["m1_meas_th"]), float(d["m2_meas_th"]), float(d["m3_meas_th"])
        m1_t, m2_t, m3_t = float(d["m1_true_th"]), float(d["m2_true_th"]), float(d["m3_true_th"])
        rows.append([
            k + 1,
            round(4.0 + (k + 1) * 5.0 / 60.0, 4),
            rid, rn, str(roles_5m[k]),
            round(float(d["pH3_meas"]), 5), round(float(d["pH3_true"]), 5),
            round(fa1_c, 4), round(fa2_c, 4), round(fa1_c + fa2_c, 4),
            round(fa1_m, 4), round(fa2_m, 4), round(fa1_m + fa2_m, 4),
            round(float(d["fsup_meas_m3h"]), 4), round(float(d["fmix_meas_m3h"]), 4),
            round(m1_m, 4), round(m2_m, 4), round(m3_m, 4), round(m1_m + m2_m + m3_m, 4),
            round(float(d["fsup_true_m3h"]), 4), round(float(d["fmix_true_m3h"]), 4),
            round(m1_t, 4), round(m2_t, 4), round(m3_t, 4), round(m1_t + m2_t + m3_t, 4),
            round(float(d["cf_true_gl"]), 4), round(float(d["beta_sol_true"]), 5),
            round(float(d["s_zno_1_gl"]), 4), round(float(rews_5[k]), 5),
            round(float(dl["pH3_true"]), 5), round(float(dov["pH3_true"]), 5),
            round(float(dov["fa1_cmd_m3h"]), 4), round(float(dov["fa2_cmd_m3h"]), 4),
        ])
    return rows


def main() -> None:
    t0 = time.perf_counter()
    selected = select_10_representative_weeks()
    out_dir = ROOT_V22 / "figs/v2_2_2d_60ep/campaigns_120h/data"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Simulating & exporting 10 representative 120h campaigns -> {out_dir}...", flush=True)
    with ProcessPoolExecutor(max_workers=10, mp_context=mp.get_context("spawn")) as pool:
        sims = list(pool.map(_simulate_week_pair, selected))

    wb = openpyxl.Workbook(write_only=True)
    ws_sum = wb.create_sheet(title="Summary")
    sum_header = [
        "idx", "seed", "archetype", "category_zh", "present_regimes",
        "behav_oob_pct", "behav_oar_pct", "behav_uar_pct", "behav_rmse_325", "behav_step_ret",
        "true_latent_oob_pct", "oracle_oob_pct", "fa1_share_pct", "fa2_zero_pct", "mean_dFa_cmd",
        "csv_5min", "csv_1min",
    ]
    ws_sum.append(sum_header)

    summary_rows: list[list[Any]] = []
    npz_payload: dict[str, Any] = {}

    # Numeric column indices (all except regime_name=3 and role_name=4)
    num_cols_5m = [i for i in range(len(COLS_5M)) if i not in (3, 4)]
    num_cols_1m = [i for i in range(len(COLS_1M)) if i not in (3, 4)]
    npz_payload["cols_5m_numeric"] = np.array([COLS_5M[i] for i in num_cols_5m])
    npz_payload["cols_1m_numeric"] = np.array([COLS_1M[i] for i in num_cols_1m])

    # Pre-extract all rows so Summary sheet can be written cleanly first
    extracted: list[tuple[int, dict[str, Any], list[list[Any]], list[list[Any]], str, str]] = []
    for idx, sim in enumerate(sims, start=1):
        meta = sim["meta"]
        seed = int(sim["seed"])
        arch = str(meta["archetype"])
        stem = f"v22_campaign_{idx:02d}_{arch}_seed{seed}"
        f5 = out_dir / f"{stem}_5min.csv"
        f1 = out_dir / f"{stem}_1min.csv"

        rows_5m = _extract_5m_rows(sim)
        rows_1m = _extract_1m_rows(sim)

        with f5.open("w", newline="", encoding="utf-8-sig") as fp:
            w = csv.writer(fp)
            w.writerow(COLS_5M)
            w.writerows(rows_5m)

        with f1.open("w", newline="", encoding="utf-8-sig") as fp:
            w = csv.writer(fp)
            w.writerow(COLS_1M)
            w.writerows(rows_1m)

        kb, ktl, ko = sim["kpis_b"], sim["kpis_tl"], sim["kpis_o"]
        s_row = [
            idx, seed, arch, meta["category_zh"], "+".join(meta["present_regimes"]),
            round(kb["OOB_pct"], 2), round(kb["OAR_below30_pct"], 2), round(kb["UAR_above35_pct"], 2),
            round(kb["RMSE_325"], 4), round(kb["Avg_Step_Return"], 4),
            round(ktl["OOB_pct"], 2), round(ko["OOB_pct"], 2),
            round(100.0 * kb["Fa1_Share_mean"], 2), round(kb["Fa2_Zero_pct"], 2),
            round(kb["Mean_step_dFa_cmd"], 3),
            f5.name, f1.name,
        ]
        summary_rows.append(s_row)
        ws_sum.append(s_row)

        arr5 = np.array([[r[i] for i in num_cols_5m] for r in rows_5m], dtype=np.float32)
        arr1 = np.array([[r[i] for i in num_cols_1m] for r in rows_1m], dtype=np.float32)
        npz_payload[f"ep{idx:02d}_seed{seed}_5min"] = arr5
        npz_payload[f"ep{idx:02d}_seed{seed}_1min"] = arr1
        npz_payload[f"ep{idx:02d}_seed{seed}_roles_5m"] = np.array(sim["step_roles"])
        extracted.append((idx, sim, rows_5m, rows_1m, f5.name, f1.name))
        print(f"  [#{idx:02d} Seed {seed}] wrote {f5.name} ({len(rows_5m)} rows) & {f1.name} ({len(rows_1m)} rows)", flush=True)

    # Add 10 individual 5-min sheets into Excel workbook
    for idx, sim, rows_5m, _, _, _ in extracted:
        seed = int(sim["seed"])
        ws = wb.create_sheet(title=f"{idx:02d}_seed{seed}")
        ws.append(COLS_5M)
        for r in rows_5m:
            ws.append(r)

    xlsx_path = out_dir / "v22_preview_10campaigns_5min.xlsx"
    wb.save(xlsx_path)

    sum_csv_path = out_dir / "summary_10campaigns.csv"
    with sum_csv_path.open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(sum_header)
        w.writerows(summary_rows)

    npz_path = out_dir / "v22_preview_10campaigns_all.npz"
    np.savez_compressed(npz_path, **npz_payload)

    print(
        f"\nDone in {time.perf_counter() - t0:.1f}s!\n"
        f"  Excel (11 sheets): {xlsx_path}\n"
        f"  NPZ archive      : {npz_path}\n"
        f"  Summary CSV      : {sum_csv_path}\n"
        f"  Individual CSVs  : 10 x 5min + 10 x 1min in {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
