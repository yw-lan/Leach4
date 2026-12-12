"""Deterministic candidate-pool stratified week selector for V2.2-2D (`seed_manifest.json`).

Implements Section III of the V2.2-2D benchmark specification:
  1. Calls ONLY `preview_schedule(seed)` (exogenous regime dwell minutes & block counts) —
     NEVER executes any ODE integration or controller and NEVER inspects any OOB / reward metric.
  2. Candidate pools (disjoint):
       - Train pool      : seeds 10001..10400 -> 60 nested weeks (prefixes 10, 20, 30, 60 verified)
       - Validation pool : seeds 20001..20200 -> 4 weeks
       - Blind test pool : seeds 30001..30400 -> 14 weeks
       - Calibration pool: seeds 40001..40100 -> 12 stratified calibration weeks + full pool list
  3. Constraints:
       - Max regime share deviation <= 3.0 percentage points from (0.55, 0.15, 0.15, 0.08, 0.07)
       - Distinct contiguous blocks per regime: Val >= 2, Blind Test >= 5, Train prefixes (10/20/30/60) >= 5
       - Preserves natural week-archetype mix (`calm`, `partial`, `all_regime`) from the stochastic process.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np

from config import make_v22_2d_config
from disturbances import REGIME_ID_TO_NAME, preview_schedule

TARGET_SHARES: dict[int, float] = {
    1: 0.55,  # R1 nominal dual-tank
    2: 0.15,  # R2 low-load long-delay
    3: 0.15,  # R3 high-load 3-tank full-open
    4: 0.08,  # R4a iso-total cross-tank shift
    5: 0.07,  # R4b mixed-liquor pump-off
}

ARCHETYPES: tuple[str, ...] = ("calm", "partial", "all_regime")

TRAIN_POOL_SEEDS: tuple[int, ...] = tuple(range(10001, 10401))
VAL_POOL_SEEDS: tuple[int, ...] = tuple(range(20001, 20201))
TEST_POOL_SEEDS: tuple[int, ...] = tuple(range(30001, 30401))
CALIB_POOL_SEEDS: tuple[int, ...] = tuple(range(40001, 40101))

DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent / "seed_manifest.json"


def summarize_seed_group(previews: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize cumulative regime shares, block counts, and week archetypes for a list of previews."""
    n = len(previews)
    if n == 0:
        raise ValueError("Cannot summarize empty seed group.")
    tot_min = sum(int(p["kept_minutes"]) for p in previews)
    mins = {rid: sum(int(p["minutes_by_id"][rid]) for p in previews) for rid in (1, 2, 3, 4, 5)}
    shares = {REGIME_ID_TO_NAME[rid]: mins[rid] / float(tot_min) for rid in (1, 2, 3, 4, 5)}
    abs_err_pp = {
        REGIME_ID_TO_NAME[rid]: 100.0 * abs(mins[rid] / float(tot_min) - TARGET_SHARES[rid])
        for rid in (1, 2, 3, 4, 5)
    }
    blocks = {REGIME_ID_TO_NAME[rid]: sum(int(p["blocks_by_id"][rid]) for p in previews) for rid in (1, 2, 3, 4, 5)}
    arch_counts = {a: sum(1 for p in previews if p["archetype"] == a) for a in ARCHETYPES}
    arch_shares = {a: arch_counts[a] / float(n) for a in ARCHETYPES}
    nreg_counts = {k: sum(1 for p in previews if int(p["n_distinct_regimes"]) == k) for k in (1, 2, 3, 4, 5)}
    nreg_shares = {k: nreg_counts[k] / float(n) for k in (1, 2, 3, 4, 5)}
    return {
        "n_weeks": n,
        "total_minutes": tot_min,
        "total_hours": tot_min / 60.0,
        "shares": shares,
        "max_abs_err_pp": float(max(abs_err_pp.values())),
        "abs_err_pp": abs_err_pp,
        "blocks": blocks,
        "min_blocks": int(min(blocks.values())),
        "archetype_counts": arch_counts,
        "archetype_shares": arch_shares,
        "n_distinct_regimes_counts": nreg_counts,
        "n_distinct_regimes_shares": nreg_shares,
    }


def _select_fixed_subset(
    pool_previews: list[dict[str, Any]],
    k_select: int,
    *,
    min_blocks_per_regime: int,
    natural_arch_shares: dict[str, float],
    max_tol_pp: float = 3.0,
) -> list[dict[str, Any]]:
    """Deterministic greedy stratified selection of `k_select` weeks from `pool_previews`."""
    chosen: list[dict[str, Any]] = []
    used_idx: set[int] = set()
    cum_min = np.zeros(5, dtype=np.float64)
    cum_blk = np.zeros(5, dtype=np.int64)
    cum_arch = {a: 0 for a in ARCHETYPES}
    tgt_vec = np.array([TARGET_SHARES[rid] for rid in (1, 2, 3, 4, 5)], dtype=np.float64)

    for step in range(1, k_select + 1):
        rem_steps = k_select - step
        best_idx = -1
        best_loss = float("inf")
        for idx, p in enumerate(pool_previews):
            if idx in used_idx:
                continue
            p_min = np.array([p["minutes_by_id"][rid] for rid in (1, 2, 3, 4, 5)], dtype=np.float64)
            p_blk = np.array([p["blocks_by_id"][rid] for rid in (1, 2, 3, 4, 5)], dtype=np.int64)
            nxt_min = cum_min + p_min
            nxt_shares = nxt_min / float(np.sum(nxt_min))
            nxt_blk = cum_blk + p_blk

            share_diff = nxt_shares - tgt_vec
            max_pp = 100.0 * float(np.max(np.abs(share_diff)))
            loss = float(np.sum((share_diff / np.maximum(0.06, tgt_vec)) ** 2)) + 0.5 * float(np.max(share_diff ** 2))

            # Enforce block-count progress so final step is guaranteed >= min_blocks_per_regime
            deficits = np.maximum(0, min_blocks_per_regime - nxt_blk)
            if rem_steps == 0 and np.any(deficits > 0):
                loss += 1e6 * float(np.sum(deficits))
            elif rem_steps > 0:
                # Urgent boost if deficit exceeds remaining steps * 1.0
                urgent = np.maximum(0.0, deficits.astype(np.float64) - 0.65 * rem_steps)
                loss += 2.5 * float(np.sum(urgent ** 2)) + 0.08 * float(np.sum(deficits))

            if rem_steps == 0 and max_pp > max_tol_pp:
                loss += 1e5 * (max_pp - max_tol_pp)

            # Stronger natural week-archetype preservation so calm/partial/all weeks match natural process
            arch_loss = 0.0
            for a in ARCHETYPES:
                a_cnt = cum_arch[a] + (1 if p["archetype"] == a else 0)
                arch_loss += ((a_cnt / float(step)) - natural_arch_shares[a]) ** 2
            loss += 1.25 * arch_loss

            if loss < best_loss:
                best_loss = loss
                best_idx = idx

        assert best_idx >= 0
        pick = pool_previews[best_idx]
        used_idx.add(best_idx)
        chosen.append(pick)
        cum_min += np.array([pick["minutes_by_id"][rid] for rid in (1, 2, 3, 4, 5)], dtype=np.float64)
        cum_blk += np.array([pick["blocks_by_id"][rid] for rid in (1, 2, 3, 4, 5)], dtype=np.int64)
        cum_arch[str(pick["archetype"])] += 1

    summary = summarize_seed_group(chosen)
    if summary["max_abs_err_pp"] > max_tol_pp or summary["min_blocks"] < min_blocks_per_regime:
        raise RuntimeError(
            f"Subset selection failed constraints: max_err={summary['max_abs_err_pp']:.2f}pp, "
            f"min_blocks={summary['min_blocks']} (target <={max_tol_pp}pp, >={min_blocks_per_regime})."
        )
    return chosen


def _select_nested_training_60(
    pool_previews: list[dict[str, Any]],
    *,
    checkpoints: tuple[int, ...] = (10, 20, 30, 60),
    min_blocks_per_regime: int = 5,
    natural_arch_shares: dict[str, float],
    natural_nreg_shares: dict[int, float],
    max_tol_pp: float = 3.0,
) -> list[dict[str, Any]]:
    """Build 60 nested training weeks so prefixes 10, 20, 30, 60 all obey <=3pp & >=5 blocks & natural complexity mix."""
    chosen: list[dict[str, Any]] = []
    used_idx: set[int] = set()
    cum_min = np.zeros(5, dtype=np.float64)
    cum_blk = np.zeros(5, dtype=np.int64)
    cum_arch = {a: 0 for a in ARCHETYPES}
    cum_nreg = {k: 0 for k in (1, 2, 3, 4, 5)}
    tgt_vec = np.array([TARGET_SHARES[rid] for rid in (1, 2, 3, 4, 5)], dtype=np.float64)

    prev_cp = 0
    for cp in checkpoints:
        for step in range(prev_cp + 1, cp + 1):
            rem_to_cp = cp - step
            best_idx = -1
            best_loss = float("inf")
            for idx, p in enumerate(pool_previews):
                if idx in used_idx:
                    continue
                p_min = np.array([p["minutes_by_id"][rid] for rid in (1, 2, 3, 4, 5)], dtype=np.float64)
                p_blk = np.array([p["blocks_by_id"][rid] for rid in (1, 2, 3, 4, 5)], dtype=np.int64)
                nxt_min = cum_min + p_min
                nxt_shares = nxt_min / float(np.sum(nxt_min))
                nxt_blk = cum_blk + p_blk

                share_diff = nxt_shares - tgt_vec
                max_pp = 100.0 * float(np.max(np.abs(share_diff)))
                loss = float(np.sum((share_diff / np.maximum(0.06, tgt_vec)) ** 2)) + 0.5 * float(np.max(share_diff ** 2))

                deficits = np.maximum(0, min_blocks_per_regime - nxt_blk)
                if rem_to_cp == 0 and np.any(deficits > 0):
                    loss += 1e6 * float(np.sum(deficits))
                elif np.any(deficits > 0):
                    urgent = np.maximum(0.0, deficits.astype(np.float64) - 0.65 * rem_to_cp)
                    loss += 2.5 * float(np.sum(urgent ** 2)) + 0.10 * float(np.sum(deficits))

                if rem_to_cp == 0 and max_pp > max_tol_pp:
                    loss += 1e5 * (max_pp - max_tol_pp)

                # Preserve natural week-archetype AND natural n_distinct_regimes {1..5} distribution!
                arch_loss = 0.0
                for a in ARCHETYPES:
                    a_cnt = cum_arch[a] + (1 if p["archetype"] == a else 0)
                    arch_loss += ((a_cnt / float(step)) - natural_arch_shares[a]) ** 2
                nreg_loss = 0.0
                p_nr = int(p["n_distinct_regimes"])
                for k_nr in (1, 2, 3, 4, 5):
                    nr_cnt = cum_nreg[k_nr] + (1 if p_nr == k_nr else 0)
                    nreg_loss += ((nr_cnt / float(step)) - natural_nreg_shares[k_nr]) ** 2
                loss += 1.60 * arch_loss + 2.40 * nreg_loss

                if loss < best_loss:
                    best_loss = loss
                    best_idx = idx

            assert best_idx >= 0
            pick = pool_previews[best_idx]
            used_idx.add(best_idx)
            chosen.append(pick)
            cum_min += np.array([pick["minutes_by_id"][rid] for rid in (1, 2, 3, 4, 5)], dtype=np.float64)
            cum_blk += np.array([pick["blocks_by_id"][rid] for rid in (1, 2, 3, 4, 5)], dtype=np.int64)
            cum_arch[str(pick["archetype"])] += 1
            cum_nreg[int(pick["n_distinct_regimes"])] += 1

        cp_sum = summarize_seed_group(chosen)
        if cp_sum["max_abs_err_pp"] > max_tol_pp or cp_sum["min_blocks"] < min_blocks_per_regime:
            raise RuntimeError(
                f"Nested prefix {cp} failed constraints: max_err={cp_sum['max_abs_err_pp']:.2f}pp, "
                f"min_blocks={cp_sum['min_blocks']}."
            )
        prev_cp = cp

    return chosen


def generate_seed_manifest(output_path: Path | str = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Generate, validate, and write `seed_manifest.json`."""
    cfg = make_v22_2d_config(enable_secondary_disturbances=True)
    pc, dc = cfg.plant, cfg.disturbance
    cut_m = int(dc.v21_cut_head_minutes)
    kept_m = int(cfg.multi_rate.episode_steps * cfg.multi_rate.decision_minutes)

    train_pool = [preview_schedule(s, plant_cfg=pc, dist_cfg=dc, cut_head_minutes=cut_m, kept_minutes=kept_m) for s in TRAIN_POOL_SEEDS]
    val_pool = [preview_schedule(s, plant_cfg=pc, dist_cfg=dc, cut_head_minutes=cut_m, kept_minutes=kept_m) for s in VAL_POOL_SEEDS]
    test_pool = [preview_schedule(s, plant_cfg=pc, dist_cfg=dc, cut_head_minutes=cut_m, kept_minutes=kept_m) for s in TEST_POOL_SEEDS]
    calib_pool = [preview_schedule(s, plant_cfg=pc, dist_cfg=dc, cut_head_minutes=cut_m, kept_minutes=kept_m) for s in CALIB_POOL_SEEDS]

    all_natural = train_pool + val_pool + test_pool + calib_pool
    natural_summary = summarize_seed_group(all_natural)
    nat_arch = natural_summary["archetype_shares"]
    nat_nreg = natural_summary["n_distinct_regimes_shares"]

    train_60 = _select_nested_training_60(train_pool, natural_arch_shares=nat_arch, natural_nreg_shares=nat_nreg)
    val_4 = _select_fixed_subset(val_pool, 4, min_blocks_per_regime=2, natural_arch_shares=nat_arch)
    test_14 = _select_fixed_subset(test_pool, 14, min_blocks_per_regime=5, natural_arch_shares=nat_arch)
    calib_12 = _select_fixed_subset(calib_pool, 12, min_blocks_per_regime=4, natural_arch_shares=nat_arch)

    def _compact_week_entry(p: dict[str, Any]) -> dict[str, Any]:
        return {
            "seed": int(p["seed"]),
            "archetype": str(p["archetype"]),
            "present_regimes": list(p["present_regimes"]),
            "shares": {REGIME_ID_TO_NAME[r]: round(float(p["shares_by_id"][r]), 4) for r in (1, 2, 3, 4, 5)},
            "blocks": {REGIME_ID_TO_NAME[r]: int(p["blocks_by_id"][r]) for r in (1, 2, 3, 4, 5)},
        }

    manifest: dict[str, Any] = {
        "benchmark": "V2_2_2D",
        "target_regime_shares": {REGIME_ID_TO_NAME[r]: v for r, v in TARGET_SHARES.items()},
        "tolerance_pp": 3.0,
        "natural_candidate_pool_summary_1100_weeks": natural_summary,
        "train_60_seeds": [int(p["seed"]) for p in train_60],
        "train_prefixes": {
            f"prefix_{cp}": {
                "seeds": [int(p["seed"]) for p in train_60[:cp]],
                "summary": summarize_seed_group(train_60[:cp]),
            }
            for cp in (10, 20, 30, 60)
        },
        "val_4_seeds": [int(p["seed"]) for p in val_4],
        "val_4_summary": summarize_seed_group(val_4),
        "blind_test_14_seeds": [int(p["seed"]) for p in test_14],
        "blind_test_14_summary": summarize_seed_group(test_14),
        "calib_12_seeds": [int(p["seed"]) for p in calib_12],
        "calib_12_summary": summarize_seed_group(calib_12),
        "calib_pool_range": [int(CALIB_POOL_SEEDS[0]), int(CALIB_POOL_SEEDS[-1])],
        "week_details": {
            "train_60": [_compact_week_entry(p) for p in train_60],
            "val_4": [_compact_week_entry(p) for p in val_4],
            "blind_test_14": [_compact_week_entry(p) for p in test_14],
            "calib_12": [_compact_week_entry(p) for p in calib_12],
        },
    }

    out_p = Path(output_path)
    out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_seed_manifest(path: Path | str = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return generate_seed_manifest(p)
    return json.loads(p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    m = generate_seed_manifest()
    nat = m["natural_candidate_pool_summary_1100_weeks"]
    print("=== Natural Candidate Pool (1,100 independent weeks, BEFORE stratification) ===")
    print("  Shares :", {k: f"{100*v:.2f}%" for k, v in nat["shares"].items()})
    print("  Archetypes:", {k: f"{100*v:.1f}% ({nat['archetype_counts'][k]})" for k, v in nat["archetype_shares"].items()})
    for name, summ in [
        ("Train-10", m["train_prefixes"]["prefix_10"]["summary"]),
        ("Train-20", m["train_prefixes"]["prefix_20"]["summary"]),
        ("Train-30", m["train_prefixes"]["prefix_30"]["summary"]),
        ("Train-60", m["train_prefixes"]["prefix_60"]["summary"]),
        ("Val-4", m["val_4_summary"]),
        ("BlindTest-14", m["blind_test_14_summary"]),
        ("Calib-12", m["calib_12_summary"]),
    ]:
        sh_str = ", ".join(f"{k}={100*v:.1f}%" for k, v in summ["shares"].items())
        ar_str = "/".join(f"{k}:{summ['archetype_counts'][k]}" for k in ARCHETYPES)
        print(
            f"[{name:12s}] max_err={summ['max_abs_err_pp']:.2f}pp | min_blk={summ['min_blocks']:2d} | "
            f"{sh_str} | arch({ar_str})"
        )
