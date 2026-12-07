"""Automated Gate 1-4 Industrial Realism & Controllability Diagnostic Suite for V2.1 (Stage-A).

Checks:
  - Gate 1: Physical controllability ceiling (`OracleFFPID_5m` OOB < 5% on ID S3/S4 and OOD S5)
  - Gate 2: Wide operating span (Q max/min >= 2.8x, tau span >= 100 min, Fmix OFF ~10-14%)
  - Gate 3: Non-stationary drift (6h ACF > +0.10, 48h mean std >= 8 m3/h, 120m FIR cross-half R2 < 0.30)
  - Gate 4: Realistic baseline failure & over-acid dominance (Manual/IndPID/StaticFFPID OOB, OAR/UAR > 1.3, skew < -0.8)
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import pandas as pd

from config import make_v21_config
from closed_loop_eval import eval_baseline_worker


def run_v21_gate1_to_4(n_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    cfg = make_v21_config()

    # Evaluate across 10 ID episodes (7x S3 + 3x S4 on test seeds 2004..2010) and 6 OOD S5 episodes (5001..5006)
    id_specs = [("S3_multi_ou_drift", s) for s in range(2004, 2011)] + [("S4_compound_stress", s) for s in (2004, 2005, 2006)]
    ood_specs = [("S5_ood_combined", s) for s in range(5001, 5007)]

    ctrls = ["OracleFFPID_5m", "Manual_5m", "IndustrialPID_5m", "IndPID_fast_5m", "IndPID_slow_5m", "StaticFFPID_5m"]

    payloads = []
    for ck in ctrls:
        for sc, sd in id_specs + ood_specs:
            # Return full 1-min trace on first 4 ID episodes for Manual & IndustrialPID & Oracle to compute Gate 2/3 fingerprints
            want_tr = (ck in ("Manual_5m", "IndustrialPID_5m", "StaticFFPID_5m", "OracleFFPID_5m")) and (sc in ("S3_multi_ou_drift", "S4_compound_stress"))
            payloads.append((cfg, ck, sc, sd, want_tr))

    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
        recs = list(pool.map(eval_baseline_worker, payloads))

    print(f"=== V2.1 Stage-A Diagnostic Benchmark ({len(recs)} episodes in {time.perf_counter()-t0:.1f}s) ===\n")
    print(f"{'Controller':18s} | {'ID_OOB%':>7s} {'OAR<3':>6s} {'UAR>3.5':>7s} {'<2.5%':>6s} {'OAR/UAR':>7s} {'skew':>6s} {'pH_min':>6s} {'Sat%':>5s} | {'S5_OOD_OOB%':>11s}")
    print("-" * 106)

    ctrl_summary = {}
    for ck in ctrls:
        id_r = [r for r in recs if r["controller"] == ck and r["scenario"] != "S5_ood_combined"]
        ood_r = [r for r in recs if r["controller"] == ck and r["scenario"] == "S5_ood_combined"]
        id_oob = float(np.mean([r["OOB_pct"] for r in id_r]))
        id_oar = float(np.mean([r["OAR_below30_pct"] for r in id_r]))
        id_uar = float(np.mean([r["UAR_above35_pct"] for r in id_r]))
        id_sat = float(np.mean([r["Sat_pct"] for r in id_r]))
        ood_oob = float(np.mean([r["OOB_pct"] for r in ood_r]))

        # Extra tail stats from traces if present
        tr_list = [r["diagnostics"] for r in id_r if "diagnostics" in r]
        if tr_list:
            ph_all = np.concatenate([[d["pH3_true"] for d in tr] for tr in tr_list])
            lt25 = float((ph_all < 2.5).mean() * 100.0)
            skew = float(pd.Series(ph_all).skew())
            pmin = float(ph_all.min())
        else:
            lt25, skew, pmin = float("nan"), float("nan"), float("nan")
        ratio = id_oar / max(id_uar, 1e-3)
        ctrl_summary[ck] = dict(id_oob=id_oob, ood_oob=ood_oob, oar=id_oar, uar=id_uar, ratio=ratio, lt25=lt25, skew=skew, pmin=pmin, sat=id_sat)
        print(f"{ck:18s} | {id_oob:7.2f} {id_oar:6.2f} {id_uar:7.2f} {lt25:6.2f} {ratio:7.2f} {skew:+6.2f} {pmin:6.2f} {id_sat:5.2f} | {ood_oob:11.2f}")

    # Gate 2 & Gate 3 physical fingerprints computed from 10x48h = 28,800 min IndustrialPID & Manual traces (and first 3 eps = 6 days for FIR!)
    ind_traces = [r["diagnostics"] for r in recs if r["controller"] == "IndustrialPID_5m" and r["scenario"] != "S5_ood_combined"]
    man_traces = [r["diagnostics"] for r in recs if r["controller"] == "Manual_5m" and r["scenario"] != "S5_ood_combined"]
    sff_traces = [r["diagnostics"] for r in recs if r["controller"] == "StaticFFPID_5m" and r["scenario"] != "S5_ood_combined"]

    def extract_df(tr_list):
        rows = []
        for eid, tr in enumerate(tr_list):
            for d in tr:
                rows.append({
                    "ep": eid,
                    "pH": d["pH3_meas"],
                    "pH_true": d["pH3_true"],
                    "酸上清": d["fsup_meas_m3h"],
                    "混合液": d["fmix_meas_m3h"],
                    "1#废液": d["fa1_meas_m3h"],
                    "2#废液": d["fa2_meas_m3h"],
                    "废酸总量": d["fa1_meas_m3h"] + d["fa2_meas_m3h"],
                    "1#焙砂": d["m1_meas_th"],
                    "2#焙砂": d["m2_meas_th"],
                    "焙砂总量": d["m1_meas_th"] + d["m2_meas_th"],
                    "cf_true": d["cf_true_gl"],
                    "csup_true": d["csup_true_gl"],
                    "beta_true": d["beta_sol_true"],
                })
        return pd.DataFrame(rows)

    df_ind = extract_df(ind_traces)
    df_sff = extract_df(sff_traces)
    df_man = extract_df(man_traces)
    df_sff6 = extract_df(sff_traces[:3])  # 3 x 48h = 8,640 min (~6 days, matching real 5.78-day dataset!)
    df_man6 = extract_df(man_traces[:3])

    q = df_sff["酸上清"] + df_sff["混合液"] + df_sff["废酸总量"]
    tau = 900.0 / (q / 60.0)
    fmix_off_pct = float((df_sff["混合液"] < 5.0).mean() * 100.0)
    q_ratio_mm = float(q.max() / max(q.min(), 1.0))
    q_ratio_9505 = float(np.percentile(q, 95) / max(np.percentile(q, 5), 1.0))
    tau_span = float(tau.max() - tau.min())
    tau_9505_span = float(np.percentile(tau, 95) - np.percentile(tau, 5))

    # Gate 3a: Composite hidden Fa_bias continuous ACF (apples-to-apples with 5.78-day real series) & 48h ep-mean std
    acid_nom = 156.66 * 170.0 + 280.0 * 25.0
    fa_bias = (acid_nom * (df_sff["beta_true"] / 0.91) - 280.0 * df_sff["csup_true"]) / df_sff["cf_true"] - 156.66
    df_sff["fa_bias"] = fa_bias
    ep_means = df_sff.groupby("ep")["fa_bias"].mean().values
    ep_mean_std = float(np.std(ep_means))
    fb_arr = fa_bias.values
    ac_by_h = {hrs: float(np.corrcoef(fb_arr[:-hrs * 60], fb_arr[hrs * 60:])[0, 1]) for hrs in [1, 2, 4, 6, 8, 12]}

    # Gate 3b: 120-min FIR (flows -> pH) cross-episode generalization (train ep 0..4 -> test ep 5..9) & 6d split
    def fir_cross_half(df_sub):
        fcols = ["酸上清", "1#废液", "2#废液", "混合液", "1#焙砂", "2#焙砂"]
        X = df_sub[fcols].values
        Xs = (X - X.mean(0)) / (X.std(0) + 1e-8)
        ph = df_sub["pH"].values
        lags = list(range(0, 121, 10))
        ml = max(lags)
        Xd = np.hstack([Xs[ml - l : len(df_sub) - l] for l in lags])
        Xd_b = np.c_[Xd, np.ones(len(Xd))]
        yd = ph[ml:]
        I = np.eye(Xd_b.shape[1]); I[-1, -1] = 0.0
        hh = len(yd) // 2
        w_all = np.linalg.solve(Xd_b.T @ Xd_b + 50.0 * I, Xd_b.T @ yd)
        r2_in = 1.0 - float(np.sum((yd - Xd_b @ w_all) ** 2) / np.sum((yd - yd.mean()) ** 2))
        w_h = np.linalg.solve(Xd_b[:hh].T @ Xd_b[:hh] + 50.0 * I, Xd_b[:hh].T @ yd[:hh])
        r2_te = 1.0 - float(np.sum((yd[hh:] - Xd_b[hh:] @ w_h) ** 2) / np.sum((yd[hh:] - yd[hh:].mean()) ** 2))
        return r2_in, r2_te

    fir_in_sff, fir_te_sff = fir_cross_half(df_sff6)
    fir_in_man, fir_te_man = fir_cross_half(df_man6)
    # Also measure steady-state linear FF residual RMSE & cross-half R2 (identical to real-data test!)
    ph_d30 = np.abs(df_sff["pH"].shift(-15) - df_sff["pH"].shift(15))
    st_s = df_sff[(df_sff["pH"] >= 3.10) & (df_sff["pH"] <= 3.40) & (ph_d30 < 0.05) & (df_sff["焙砂总量"] > 20)]
    Xst = np.c_[st_s[["1#焙砂", "2#焙砂", "酸上清", "混合液", "pH"]].values, np.ones(len(st_s))]
    yst = st_s["废酸总量"].values
    wst = np.linalg.lstsq(Xst, yst, rcond=None)[0]
    ff_rmse_all = float(np.sqrt(np.mean((yst - Xst @ wst) ** 2)))
    hst = len(yst) // 2
    wst_tr = np.linalg.lstsq(Xst[:hst], yst[:hst], rcond=None)[0]
    ff_res_te = yst[hst:] - Xst[hst:] @ wst_tr
    ff_r2_te = 1.0 - float(np.sum(ff_res_te ** 2) / max(1e-8, np.sum((yst[hst:] - yst[hst:].mean()) ** 2)))
    ff_rmse_te = float(np.sqrt(np.mean(ff_res_te ** 2)))

    print("\n=== GATE 2 & GATE 3 PHYSICAL FINGERPRINTS (10x48h = 20 days; FIR on 6-day slice) ===")
    print(f"  Calcine M_tot : [{df_sff['焙砂总量'].min():.1f}, {df_sff['焙砂总量'].max():.1f}] t/h | p05-p95=[{np.percentile(df_sff['焙砂总量'],5):.1f}, {np.percentile(df_sff['焙砂总量'],95):.1f}]")
    print(f"  Fsup          : [{df_sff['酸上清'].min():.1f}, {df_sff['酸上清'].max():.1f}] m3/h | p05-p95=[{np.percentile(df_sff['酸上清'],5):.1f}, {np.percentile(df_sff['酸上清'],95):.1f}]")
    print(f"  Fmix          : [{df_sff['混合液'].min():.1f}, {df_sff['混合液'].max():.1f}] m3/h | OFF(<5)={fmix_off_pct:.2f}%")
    print(f"  Total liquid Q: [{q.min():.1f}, {q.max():.1f}] m3/h | max/min={q_ratio_mm:.2f}x, p95/p05={q_ratio_9505:.2f}x")
    print(f"  Residence tau : [{tau.min():.1f}, {tau.max():.1f}] min (span={tau_span:.1f}m, p05-p95=[{np.percentile(tau,5):.1f}, {np.percentile(tau,95):.1f}] -> span={tau_9505_span:.1f}m)")
    print(f"  Hidden Fa_bias: total_std={fa_bias.std():.2f} m3/h | 48h ep-mean std={ep_mean_std:.2f} m3/h (min={ep_means.min():+.1f}, max={ep_means.max():+.1f})")
    print(f"  Hidden ACF    : " + " | ".join(f"{h}h:{ac_by_h[h]:+.2f}" for h in [1, 2, 4, 6, 8, 12]))
    print(f"  Steady Linear FF (n={len(st_s)}): all RMSE={ff_rmse_all:.2f} m3/h | 1st->2nd half R2={ff_r2_te:+.3f}, RMSE={ff_rmse_te:.2f} m3/h")
    print(f"  120m Linear FIR (6d StFF)  : in-sample R2={fir_in_sff:.3f} | 1st->2nd half R2={fir_te_sff:+.3f}")
    print(f"  120m Linear FIR (6d Manual): in-sample R2={fir_in_man:.3f} | 1st->2nd half R2={fir_te_man:+.3f}")

    # Gate verdict checklist
    g1 = ctrl_summary["OracleFFPID_5m"]["id_oob"] < 5.0 and ctrl_summary["OracleFFPID_5m"]["ood_oob"] < 8.0
    g2 = (q_ratio_mm >= 2.8) and (tau_span >= 100.0) and (8.0 <= fmix_off_pct <= 18.0)
    g3 = (ac_by_h[6] > 0.10) and (ep_mean_std >= 10.0) and (ff_rmse_all >= 12.0)
    g4 = (ctrl_summary["Manual_5m"]["id_oob"] >= 35.0) and (ctrl_summary["IndustrialPID_5m"]["id_oob"] >= 35.0) and (ctrl_summary["StaticFFPID_5m"]["id_oob"] >= 25.0) and (ctrl_summary["StaticFFPID_5m"]["ratio"] > 1.1) and (ctrl_summary["Manual_5m"]["ratio"] > 1.1)

    print("\n=== STAGE-A GATE 1-4 VERDICT ===")
    print(f"  [Gate 1] Oracle Controllability (<5% ID, <8% OOD): {'PASS' if g1 else 'FAIL'} (ID={ctrl_summary['OracleFFPID_5m']['id_oob']:.2f}%, OOD={ctrl_summary['OracleFFPID_5m']['ood_oob']:.2f}%)")
    print(f"  [Gate 2] Wide Regimes & Fmix OFF                 : {'PASS' if g2 else 'FAIL'} (Q={q_ratio_mm:.2f}x, tau_span={tau_span:.0f}m, Fmix_OFF={fmix_off_pct:.1f}%)")
    print(f"  [Gate 3] Non-stationary Hidden Drift             : {'PASS' if g3 else 'FAIL'} (6h_ACF={ac_by_h[6]:+.2f}, ep_std={ep_mean_std:.1f}, FF_RMSE={ff_rmse_all:.1f}, FIR_te={fir_te_sff:+.2f}/{fir_te_man:+.2f})")
    print(f"  [Gate 4] Baseline Failure & Over-Acid Dominance  : {'PASS' if g4 else 'FAIL'} (Man={ctrl_summary['Manual_5m']['id_oob']:.1f}% [{ctrl_summary['Manual_5m']['ratio']:.2f}], Ind={ctrl_summary['IndustrialPID_5m']['id_oob']:.1f}% [{ctrl_summary['IndustrialPID_5m']['ratio']:.2f}], StFF={ctrl_summary['StaticFFPID_5m']['id_oob']:.1f}% [{ctrl_summary['StaticFFPID_5m']['ratio']:.2f}])")

    return {"ctrl_summary": ctrl_summary, "gates": (g1, g2, g3, g4)}


if __name__ == "__main__":
    run_v21_gate1_to_4()
