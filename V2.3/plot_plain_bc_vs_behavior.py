"""Plot 3 separate 120h closed-loop comparison figures: Behavior Policy vs Plain BC (10ep / 30ep / 60ep).

Uses exact pure-NumPy closed-loop rollouts on official held-out Val-4 Seed 20152
(same representative episode as `fig_ra2_val4_seed20152_overlay.png`), with
identical y-axis scales across all 3 figures for direct visual comparison.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_V22 = Path(__file__).resolve().parent
if str(ROOT_V22) not in sys.path:
    sys.path.insert(0, str(ROOT_V22))

from bc_features import eval_bc_numpy_episode_worker
from closed_loop_eval import eval_baseline_worker
from config import make_v22_2d_config

OUT_DIR = ROOT_V22 / "results" / "bc_route_a"
POLICY_DIR = OUT_DIR / "policies"
REPORT_JSON = OUT_DIR / "bc_route_a_full_report.json"

SEED = 20152


def plot_single_comparison(
    *,
    beh_rec: dict[str, Any],
    beh_diag: list[dict[str, Any]],
    bc_rec: dict[str, Any],
    bc_diag: list[dict[str, Any]],
    val4_beh: dict[str, float],
    val4_bc: dict[str, float],
    scale_label_cn: str,
    model_id: str,
    bc_color: str,
    out_path: Path,
) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    t_h = np.arange(len(beh_diag), dtype=np.float64) / 60.0
    m1 = np.array([r["m1_true_th"] for r in beh_diag])
    m2 = np.array([r["m2_true_th"] for r in beh_diag])
    m3 = np.array([r["m3_true_th"] for r in beh_diag])
    fmix = np.array([r["fmix_true_m3h"] for r in beh_diag])
    reg_id = np.array([r.get("regime_id", 1) for r in beh_diag])

    beh_ph = np.array([r["pH3_true"] for r in beh_diag])
    beh_fa1 = np.array([r["fa1_cmd_m3h"] for r in beh_diag])
    beh_fa2 = np.array([r["fa2_cmd_m3h"] for r in beh_diag])

    bc_ph = np.array([r["pH3_true"] for r in bc_diag])
    bc_fa1 = np.array([r["fa1_cmd_m3h"] for r in bc_diag])
    bc_fa2 = np.array([r["fa2_cmd_m3h"] for r in bc_diag])

    beh_oob = float(beh_rec["OOB_pct"])
    bc_oob = float(bc_rec["OOB_pct"])
    beh_rmse = float(beh_rec["RMSE_325"])
    bc_rmse = float(bc_rec["RMSE_325"])
    beh_ret = float(beh_rec["Avg_Step_Return"])
    bc_ret = float(bc_rec["Avg_Step_Return"])
    beh_dfa = float(beh_rec["Mean_step_dFa_cmd"])
    bc_dfa = float(bc_rec["Mean_step_dFa_cmd"])

    fig, axs = plt.subplots(
        4,
        1,
        figsize=(15.5, 11.0),
        sharex=True,
        dpi=160,
        gridspec_kw={"height_ratios": [1.45, 1.0, 1.0, 0.95]},
    )

    # Regime shading (identical color map to Route-A report)
    reg_colors = {2: "#cce5ff", 3: "#ffe5cc", 4: "#f3d6ff", 5: "#ffd6d6"}
    for rid, rc in reg_colors.items():
        in_r = (reg_id == rid).astype(int)
        diff_r = np.diff(np.concatenate([[0], in_r, [0]]))
        for st, en in zip(np.where(diff_r == 1)[0], np.where(diff_r == -1)[0]):
            for a_i in axs:
                a_i.axvspan(
                    t_h[st],
                    t_h[min(en, len(t_h) - 1)],
                    color=rc,
                    alpha=0.22,
                    linewidth=0,
                )

    # Panel 1: Tank 3# pH3_true
    axs[0].axhspan(3.0, 3.5, color="#d9f2d9", alpha=0.40, label="目标达标带 [3.0, 3.5]")
    axs[0].axhline(3.25, color="#2ca02c", linestyle=":", linewidth=1.1, alpha=0.75)
    axs[0].plot(
        t_h,
        beh_ph,
        color="#555555",
        linestyle="--",
        linewidth=1.55,
        alpha=0.88,
        label=f"行为策略 Behavior_Pool（本周 OOB {beh_oob:.2f}% | Val-4均值 {val4_beh['All_OOB_pct']:.2f}%）",
    )
    axs[0].plot(
        t_h,
        bc_ph,
        color=bc_color,
        linestyle="-",
        linewidth=2.0,
        alpha=0.96,
        label=f"{scale_label_cn} ({model_id})（本周 OOB {bc_oob:.2f}% | Val-4均值 {val4_bc['All_OOB_pct']:.2f}%）",
    )
    axs[0].set_ylabel("3# 槽真实 pH3", fontsize=10.5)
    axs[0].set_ylim(2.4, 4.1)
    axs[0].grid(alpha=0.28)
    axs[0].legend(loc="upper right", ncol=1, fontsize=9.2, framealpha=0.92)

    # Concise quantitative comparison box at top-left of Panel 1
    info_text = (
        f"Seed {SEED} (120h) 对比\n"
        f"行为策略: OOB {beh_oob:.2f}% | RMSE {beh_rmse:.3f} | 步回报 {beh_ret:+.3f} | dFa {beh_dfa:.2f}\n"
        f"普通 BC : OOB {bc_oob:.2f}% | RMSE {bc_rmse:.3f} | 步回报 {bc_ret:+.3f} | dFa {bc_dfa:.2f}\n"
        f"Val-4(4周均值): 行为策略 {val4_beh['All_OOB_pct']:.2f}% ({val4_beh['Avg_Step_Return']:+.3f}) "
        f"vs 普通 BC {val4_bc['All_OOB_pct']:.2f}% ({val4_bc['Avg_Step_Return']:+.3f})"
    )
    axs[0].text(
        0.012,
        0.96,
        info_text,
        transform=axs[0].transAxes,
        va="top",
        ha="left",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.90},
    )

    # Panel 2: Fa1_cmd
    axs[1].plot(t_h, beh_fa1, color="#555555", linestyle="--", linewidth=1.45, alpha=0.85, label="行为策略 Behavior_Pool")
    axs[1].plot(t_h, bc_fa1, color=bc_color, linestyle="-", linewidth=1.9, alpha=0.96, label=f"{scale_label_cn} ({model_id})")
    axs[1].set_ylabel("1# 阀指令 Fa1 (m³/h)", fontsize=10.5)
    axs[1].set_ylim(55, 122)
    axs[1].grid(alpha=0.28)
    axs[1].legend(loc="upper right", ncol=2, fontsize=8.8, framealpha=0.88)

    # Panel 3: Fa2_cmd
    axs[2].plot(t_h, beh_fa2, color="#555555", linestyle="--", linewidth=1.45, alpha=0.85, label="行为策略 Behavior_Pool")
    axs[2].plot(t_h, bc_fa2, color=bc_color, linestyle="-", linewidth=1.9, alpha=0.96, label=f"{scale_label_cn} ({model_id})")
    axs[2].set_ylabel("2# 阀指令 Fa2 (m³/h)", fontsize=10.5)
    axs[2].set_ylim(-3, 76)
    axs[2].grid(alpha=0.28)
    axs[2].legend(loc="upper right", ncol=2, fontsize=8.8, framealpha=0.88)

    # Panel 4: Feed Disturbances
    axs[3].plot(t_h, m1, label="M1 (t/h)", color="#1f77b4", linewidth=1.25)
    axs[3].plot(t_h, m2, label="M2 (t/h)", color="#ff7f0e", linewidth=1.25)
    axs[3].plot(t_h, m3, label="M3 (t/h)", color="#9467bd", linewidth=1.45)
    ax3r = axs[3].twinx()
    ax3r.plot(t_h, fmix, label="Fmix (m³/h)", color="#d62728", linestyle="--", linewidth=1.05, alpha=0.68)
    axs[3].set_ylabel("焙砂进料 M1/M2/M3 (t/h)", fontsize=10.0)
    ax3r.set_ylabel("混液流量 Fmix (m³/h)", color="#d62728", fontsize=10.0)
    axs[3].set_xlabel(
        "时间 (小时)  |  工况底色：蓝 = R2 (低负荷长滞后) ，橙 = R3 (高负荷) ，紫 = R4a (跨槽转移) ，红 = R4b (停泵扰动)",
        fontsize=10.0,
    )
    axs[3].set_xlim(0, 120)
    axs[3].grid(alpha=0.28)
    h1, l1 = axs[3].get_legend_handles_labels()
    h2, l2 = ax3r.get_legend_handles_labels()
    axs[3].legend(h1 + h2, l1 + l2, loc="upper right", ncol=4, fontsize=8.8, framealpha=0.88)

    fig.suptitle(
        f"行为策略 vs {scale_label_cn} ({model_id}) — 120h 闭环轨迹对比（未见验证周 Val-4 Seed {SEED}）",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"[Saved] {out_path}")


def main() -> None:
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    val4_beh = report["ref_val4_baselines"]["Behavior_Pool"]

    base_cfg = make_v22_2d_config()
    print(f"Rolling out Behavior_Pool on Val-4 Seed {SEED}...")
    beh_rec = eval_baseline_worker((base_cfg, "Behavior_Pool", "S3_multi_ou_drift", SEED, True))
    beh_diag = beh_rec.pop("diagnostics")

    specs = [
        (
            "A1",
            "10周普通BC",
            POLICY_DIR / "A1_10ep_bc_mse_reg.npz",
            "#1f77b4",
            OUT_DIR / f"fig_plain_bc_10ep_vs_behavior_seed{SEED}.png",
        ),
        (
            "S30_BC",
            "30周普通BC",
            POLICY_DIR / "S30_30ep_bc_mse_reg.npz",
            "#e67e22",
            OUT_DIR / f"fig_plain_bc_30ep_vs_behavior_seed{SEED}.png",
        ),
        (
            "S60_BC",
            "60周普通BC",
            POLICY_DIR / "S60_60ep_bc_mse_reg.npz",
            "#d62728",
            OUT_DIR / f"fig_plain_bc_60ep_vs_behavior_seed{SEED}.png",
        ),
    ]

    for eid, scale_cn, npz_path, color, out_png in specs:
        print(f"Rolling out {eid} ({npz_path.name}) on Val-4 Seed {SEED}...")
        bc_rec = eval_bc_numpy_episode_worker((str(npz_path), SEED, True))
        bc_diag = bc_rec.pop("diagnostics")
        val4_bc = report["experiments"][eid]["val4_summary"]
        plot_single_comparison(
            beh_rec=beh_rec,
            beh_diag=beh_diag,
            bc_rec=bc_rec,
            bc_diag=bc_diag,
            val4_beh=val4_beh,
            val4_bc=val4_bc,
            scale_label_cn=scale_cn,
            model_id=eid,
            bc_color=color,
            out_path=out_png,
        )


if __name__ == "__main__":
    main()
