"""V2.5 Stage-1 Step-1 A0 Information Floor Probe (`probe_v25_a0_floor.py`).

Calibrates the latent cluster amplitude multiplier `latent_scale` (kappa) on `Val-4` BEFORE locking
the V2.5 environment and collecting datasets.

Evaluates 4 causal/privileged reference controllers across `latent_scale in {0.65, 0.80, 1.00, 1.15}`:
  1. `Oracle_2D`              : Instantaneous full-state white-box reaction-invariant upper bound.
  2. `Oracle_Delay60`         : Delayed hidden-composition oracle (knows true Cf/beta/Csup after 60m).
  3. `Oracle_Delay90`         : Delayed hidden-composition oracle (knows true Cf/beta/Csup after 90m).
  4. `Causal160DSmithIMC`     : Pure online 8-channel DCS Internal-Model-Control / Smith disturbance
                                observer (ZERO hidden-state access) — tight 160D information floor.
  5. `GoodSpatialFF_5m`       : V2.2 classical spatial FF+PI benchmark for direct reference.

Also reports guardrail trigger rate (<1.0% target), cluster shares, dFa* spread, and an initial
no-leakage blind-window (0-90m) vs steady-state Ridge R^2 check on `Causal160DSmithIMC` rollouts.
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
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT_V25 = Path(__file__).resolve().parent
if str(ROOT_V25) not in sys.path:
    sys.path.insert(0, str(ROOT_V25))

from baseline_controllers import (
    DualValveSplitter,
    GoodSpatialFF2DController,
    _nominal_ff_coefficients,
)
from bc_features import VAL_4_OFFICIAL_SEEDS, compute_valve_texture_metrics
from closed_loop_eval import run_oracle_2d_episode_loop, summarize_episode_records
from config import LeachBenchmarkConfig, make_v25_2d_config
from leach_plant import PlantStepInputs, ZhuyeThreeTankPlant
from multi_rate_env import MultiRateLeachEnv, evaluate_5min_episode_metrics


def _project_safe_dual(
    fa1: float,
    fa2: float,
    m1_th: float,
    cfg: LeachBenchmarkConfig,
) -> tuple[float, float]:
    """Enforce physical valve bounds, Tank-1# anti-sludge guard, and Tank-2# comfort split."""
    pc = cfg.plant
    mc = cfg.multi_rate
    lo1, hi1 = pc.fa1_bounds_m3h
    lo2, hi2 = pc.fa2_bounds_m3h
    tot = float(np.clip(fa1 + fa2, lo1 + lo2, hi1 + hi2))

    f1_min = max(lo1, (mc.fa1_min_acid_ore_ratio + 0.04) * max(10.0, m1_th))
    f2_max_split = mc.fa2_split_comfort_max * tot
    f1_c = float(np.clip(fa1, f1_min, hi1))
    f2_c = float(np.clip(tot - f1_c, lo2, min(hi2, f2_max_split)))
    # Re-balance if f2 hit cap
    if (f1_c + f2_c) < tot - 1e-6:
        f1_c = float(np.clip(tot - f2_c, f1_min, hi1))
    if f2_c < cfg.instrument.fa2_zero_seat_m3h:
        f2_c = 0.0
    return f1_c, f2_c


class Causal160DSmithIMCController:
    """Pure online 8-channel DCS Smith-Predictor Disturbance Observer (ZERO hidden-state access).

    Runs an internal nominal-chemistry 3-tank plant driven STRICTLY by observable DCS measurements
    (M1..M3_meas, Fsup_meas, Fmix_meas) and bias-corrected valve flows `(Fa_meas - dfa_hat)`.
    Because the innovation `e_innov(t) = pH3_meas(t) - pH3_ref(t)` equals `G_lag(d_true - d_hat)`,
    updating `d_hat(t)` against its own lagged buffer `d_hat(t - L_smith)` eliminates double-counting
    and windup across the 60-min 3-tank lag — giving a tight causal 160D information floor.
    """

    def __init__(
        self,
        cfg: LeachBenchmarkConfig,
        *,
        smith_lag_min: int = 55,
        k_dob_m3h_per_ph: float = 24.0,
        dob_ema_alpha: float = 0.22,
        k_ph_p: float = 24.0,
        k_ph_d: float = 125.0,
        k_fast_trim: float = 24.0,
        k_m3_bias: float = -3.0,
        crew_bias_m3h: float = 52.0,
    ):
        self.cfg = copy.deepcopy(cfg)
        self.gamma_m, self.k_sup, self.k_mix = _nominal_ff_coefficients(self.cfg)
        self.smith_lag_steps = max(2, int(round(smith_lag_min / 5.0)))
        self.k_dob = float(k_dob_m3h_per_ph)
        self.dob_ema_alpha = float(dob_ema_alpha)
        self.k_ph_p = float(k_ph_p)
        self.k_ph_d = float(k_ph_d)
        self.k_fast_trim = float(k_fast_trim)
        self.splitter = DualValveSplitter(
            self.cfg,
            crew_bias_m3h=crew_bias_m3h,
            k_m3_bias=k_m3_bias,
            fast_route_fa2=0.72,
            tau_relax_min=36.0,
            slow_drift_sigma_m3h=0.0,
        )
        self.ref_plant = ZhuyeThreeTankPlant(self.cfg.plant)
        self._dfa_hat = 0.0
        self._dfa_hist: list[float] = [0.0] * (self.smith_lag_steps + 2)
        self._e_innov_ema = 0.0
        self._prev_ph3 = 3.25
        self._dph_ema = 0.0
        self._ph_model_delay_buf: list[float] = []
        self._ph_delay = max(1, int(self.cfg.instrument.ph_delay_min) + 2)
        self._m1_f = 22.5
        self._m2_f = 18.5
        self._m3_f = 0.0
        self._fsup_f = 285.0
        self._fmix_f = 135.0

    def _nominal_inputs_from_row(self, row: np.ndarray, dfa_sub: float) -> PlantStepInputs:
        pc = self.cfg.plant
        fa1_m = float(row[1])
        fa2_m = float(row[2])
        tot_m = max(1.0, fa1_m + fa2_m)
        s1 = fa1_m / tot_m
        s2 = fa2_m / tot_m
        fa1_eff = float(np.clip(fa1_m - s1 * dfa_sub, 8.0, 220.0))
        fa2_eff = float(np.clip(fa2_m - s2 * dfa_sub, 0.0, 140.0))
        m1 = float(row[3])
        m2 = float(row[4])
        m3 = float(row[5]) if row.shape[0] >= 8 else 0.0
        fsup = float(row[6] if row.shape[0] >= 8 else row[5])
        fmix = float(row[7] if row.shape[0] >= 8 else row[6])
        return PlantStepInputs(
            fa1_m3h=fa1_eff,
            fa2_m3h=fa2_eff,
            fsup_m3h=fsup,
            fmix_m3h=fmix,
            m1_th=m1,
            m2_th=m2,
            m3_th=m3,
            cf_gl=pc.cf_nom_gl,
            csup_gl=pc.csup_nom_gl,
            cmix_gl=pc.cmix_nom_gl,
            beta_sol=pc.beta_sol_nom,
            temp_c=pc.temp_nom_c,
        )

    def _step_ref_plant(self, obs_1min: dict[str, np.ndarray]) -> float:
        row = np.asarray(obs_1min["history"][-1], dtype=np.float64)
        snap = self.ref_plant.step_one_minute(self._nominal_inputs_from_row(row, self._dfa_hat))
        ph_m = float(snap["pH3_true"])
        self._ph_model_delay_buf.append(ph_m)
        if len(self._ph_model_delay_buf) > self._ph_delay + 4:
            self._ph_model_delay_buf.pop(0)
        a_f = 0.25
        self._m1_f += a_f * (float(row[3]) - self._m1_f)
        self._m2_f += a_f * (float(row[4]) - self._m2_f)
        self._m3_f += a_f * (float(row[5]) - self._m3_f)
        self._fsup_f += a_f * (float(row[6]) - self._fsup_f)
        self._fmix_f += a_f * (float(row[7]) - self._fmix_f)
        return ph_m

    def bumpless_init(
        self,
        fa2d_init: np.ndarray,
        obs_1min: dict[str, np.ndarray],
        warmup_obs_1min_seq: list[dict[str, np.ndarray]] | None = None,
    ) -> None:
        self.splitter.reset(seed=0)
        rng0 = np.random.default_rng(0)
        seq = list(warmup_obs_1min_seq) if warmup_obs_1min_seq else [obs_1min]
        row0 = np.asarray(seq[0]["history"][-1], dtype=np.float64)
        self._m1_f, self._m2_f, self._m3_f = float(row0[3]), float(row0[4]), float(row0[5])
        self._fsup_f, self._fmix_f = float(row0[6]), float(row0[7])
        fa_ff0 = (
            self.gamma_m * (self._m1_f + self._m2_f + 0.86 * self._m3_f)
            - self.k_sup * self._fsup_f
            - self.k_mix * self._fmix_f
        )
        self._dfa_hat = float(np.clip(float(fa2d_init[0] + fa2d_init[1]) - fa_ff0, -55.0, 65.0))
        self._dfa_hist = [self._dfa_hat] * (self.smith_lag_steps + 2)
        snap0 = self.ref_plant.reset_to_inputs(
            self._nominal_inputs_from_row(row0, self._dfa_hat), rng0, jitter_std=0.0, cache_key=None
        )
        self._ph_model_delay_buf = [float(snap0["pH3_true"])] * (self._ph_delay + 1)
        for o in seq[1:]:
            self._step_ref_plant(o)
        row_now = np.asarray(obs_1min["history"][-1], dtype=np.float64)
        fa_ff_now = (
            self.gamma_m * (self._m1_f + self._m2_f + 0.86 * self._m3_f)
            - self.k_sup * self._fsup_f
            - self.k_mix * self._fmix_f
        )
        self._dfa_hat = float(np.clip(float(fa2d_init[0] + fa2d_init[1]) - fa_ff_now, -55.0, 65.0))
        self._dfa_hist = [self._dfa_hat] * (self.smith_lag_steps + 2)
        self._prev_ph3 = float(row_now[0])
        self._dph_ema = 0.0
        self._e_innov_ema = 0.0
        self.splitter.bumpless_init(float(fa2d_init[0]), float(fa2d_init[1]), obs_1min)

    def observe_minute(self, obs_1min: dict[str, np.ndarray]) -> None:
        self._step_ref_plant(obs_1min)
        self.splitter.observe_minute(obs_1min)

    def decide(self, obs_1min: dict[str, np.ndarray], dt_min: int = 5) -> np.ndarray:
        row = np.asarray(obs_1min["history"][-1], dtype=np.float64)
        ph3 = float(row[0])
        ph_mod_del = (
            float(self._ph_model_delay_buf[-self._ph_delay])
            if len(self._ph_model_delay_buf) >= self._ph_delay
            else float(self._ph_model_delay_buf[0])
        )

        # Smith innovation e_innov(t) = pH3_meas(t) - pH3_ref(t) ~ -0.048 * (d_hat(t-L) - d_true(t-L))
        e_innov = float(np.clip(ph3 - ph_mod_del, -0.80, 0.80))
        self._e_innov_ema += 0.45 * (e_innov - self._e_innov_ema)

        err_sp = ph3 - self.cfg.controller.target_ph
        dph = (ph3 - self._prev_ph3) / float(max(1, dt_min))
        self._prev_ph3 = ph3
        self._dph_ema += 0.35 * (dph - self._dph_ema)

        # Lag-compensated Smith DOB update: target d_hat = d_hat(t - L) + k_dob * e_innov
        d_lagged = float(self._dfa_hist[-self.smith_lag_steps])
        d_target = float(np.clip(d_lagged + self.k_dob * self._e_innov_ema, -65.0, 75.0))
        self._dfa_hat = float(
            np.clip(
                self._dfa_hat + self.dob_ema_alpha * (d_target - self._dfa_hat) + 0.12 * err_sp * float(dt_min),
                -65.0,
                75.0,
            )
        )
        self._dfa_hist.append(self._dfa_hat)
        if len(self._dfa_hist) > self.smith_lag_steps + 6:
            self._dfa_hist.pop(0)

        fa_ff = (
            self.gamma_m * (self._m1_f + self._m2_f + 0.86 * self._m3_f)
            - self.k_sup * self._fsup_f
            - self.k_mix * self._fmix_f
        )
        fa_tot = fa_ff + self._dfa_hat + self.k_ph_p * err_sp + self.k_ph_d * self._dph_ema
        fa_tot = float(np.clip(fa_tot, self.cfg.plant.fa_min_m3h, self.cfg.plant.fa_max_m3h))

        b_ext = float(np.clip(-self.k_fast_trim * (err_sp + 4.0 * self._dph_ema), -24.0, 24.0))
        f1, f2 = self.splitter.split(fa_tot, dt_min=dt_min, b_ext=b_ext)
        f1, f2 = _project_safe_dual(f1, f2, self._m1_f, self.cfg)
        return np.array([f1, f2], dtype=np.float64)


def run_delayed_oracle_episode(
    env: MultiRateLeachEnv,
    ep_cfg: LeachBenchmarkConfig,
    delay_min: int,
) -> tuple[list[dict], float, list[float]]:
    """Oracle that knows instantaneous observable feeds & pH3_true, plus `delay_min`-lagged hidden chemistry."""
    pc = ep_cfg.plant
    gamma_m, k_sup, k_mix = _nominal_ff_coefficients(ep_cfg)
    splitter = DualValveSplitter(ep_cfg, crew_bias_m3h=52.0, k_m3_bias=-3.0, slow_drift_sigma_m3h=0.0)
    splitter.reset(seed=0)

    gen = env.base_env.exo_gen
    obs_ret = 0.0
    cmd_deltas: list[float] = []
    i_fb = 0.0
    prev_ph = 3.25
    initialized = False

    while True:
        k_now = int(getattr(gen, "_t_min", 0))
        k_del = max(0, k_now - int(delay_min))
        ex_now = env.base_env._cur_exo
        assert ex_now is not None
        ph_t = float(env.base_env.plant.inspect_state(ex_now.temp_true_c)["pH3_true"])

        # Delayed hidden chemistry + instantaneous true observable feeds
        cf_d = float(gen._cf_traj[k_del])
        be_d = float(gen._beta_traj[k_del])
        cs_d = float(gen._csup_traj[k_del])
        cm_d = float(gen._cmix_traj[k_del])
        un_d = float(gen._unmeas_traj[k_del])

        mt_eff = ex_now.m1_true_th + ex_now.m2_true_th + 0.86 * ex_now.m3_true_th
        fa_ff_del = gen._estimate_fa_star(
            mt_eff, ex_now.fsup_true_m3h, ex_now.fmix_true_m3h, cf_d, cs_d, cm_d, be_d, un_d
        )

        err = ph_t - ep_cfg.controller.target_ph
        dph = (ph_t - prev_ph) / 5.0 if initialized else 0.0
        prev_ph = ph_t
        i_fb = float(np.clip(i_fb + 0.50 * err * 5.0, -35.0, 35.0))
        fa_tot = float(np.clip(fa_ff_del + i_fb + 28.0 * err + 120.0 * dph, pc.fa_min_m3h, pc.fa_max_m3h))

        b_ext = float(np.clip(-20.0 * (err + 3.5 * dph), -24.0, 24.0))
        # Build minimal obs dict for splitter
        obs_1m = env._cur_obs_1min
        if not initialized:
            splitter.bumpless_init(0.70 * fa_tot, 0.30 * fa_tot, obs_1m)
            initialized = True
        f1, f2 = splitter.split(fa_tot, dt_min=5, b_ext=b_ext)
        f1, f2 = _project_safe_dual(f1, f2, ex_now.m1_true_th, ep_cfg)

        _, r_k, term, trunc, s_info = env.step(np.array([f1, f2], dtype=np.float64))
        obs_ret += float(r_k)
        cmd_deltas.append(float(s_info["cmd_delta_m3h"]))
        for o1 in s_info["obs_1min_seq"]:
            splitter.observe_minute(o1)
        if term or trunc:
            break
    return env.get_diagnostics(), float(obs_ret), cmd_deltas


def _eval_one_worker(payload: tuple[float, str, int]) -> dict[str, Any]:
    kappa, kind, seed = payload
    cfg = make_v25_2d_config(latent_scale=kappa)
    env = MultiRateLeachEnv(cfg)
    obs, r_info = env.reset(seed=int(seed))
    gen = env.base_env.exo_gen

    obs_seq: list[np.ndarray] = []
    dfa_star_5m: list[float] = []
    mins_sw_5m: list[int] = []
    cid_5m: list[int] = []

    if kind == "Oracle_2D":
        diag, obs_ret, cmd_deltas = run_oracle_2d_episode_loop(env, cfg)
    elif kind == "Oracle_Delay60":
        diag, obs_ret, cmd_deltas = run_delayed_oracle_episode(env, cfg, delay_min=60)
    elif kind == "Oracle_Delay90":
        diag, obs_ret, cmd_deltas = run_delayed_oracle_episode(env, cfg, delay_min=90)
    elif kind in ("Causal160DSmithIMC", "GoodSpatialFF_5m"):
        if kind == "Causal160DSmithIMC":
            ctrl = Causal160DSmithIMCController(cfg)
            ctrl.bumpless_init(r_info["fa2d_cmd0"], r_info["obs_1min"], r_info["warmup_obs_1min_seq"])
        else:
            ctrl = GoodSpatialFF2DController(cfg)
            ctrl.reset(seed=int(seed) * 131 + 17)
            ctrl.bumpless_init(r_info["fa2d_cmd0"], r_info["obs_1min"], r_info["warmup_obs_1min_seq"], dt_min_ref=5)
        cur_obs = obs
        cur_o1 = r_info["obs_1min"]
        obs_ret = 0.0
        cmd_deltas = []
        while True:
            ex_cur = env.base_env._cur_exo
            obs_seq.append(cur_obs["flat"].copy())
            dfa_star_5m.append(float(ex_cur.delta_fa_star_m3h))
            mins_sw_5m.append(int(ex_cur.mins_since_hidden_switch))
            cid_5m.append(int(ex_cur.latent_cluster_id))

            act = ctrl.decide(cur_o1, dt_min=5)
            nxt_obs, r_k, term, trunc, s_info = env.step(act)
            obs_ret += float(r_k)
            cmd_deltas.append(float(s_info["cmd_delta_m3h"]))
            for o1 in s_info["obs_1min_seq"]:
                ctrl.observe_minute(o1)
            cur_obs = nxt_obs
            cur_o1 = s_info["obs_1min"]
            if term or trunc:
                break
        diag = env.get_diagnostics()
    else:
        raise ValueError(f"Unknown kind: {kind}")

    pc = cfg.plant
    m = evaluate_5min_episode_metrics(
        diag,
        float(obs_ret),
        cmd_deltas,
        fa_min_m3h=pc.fa_min_m3h,
        fa_max_m3h=pc.fa_max_m3h,
        fa1_bounds_m3h=pc.fa1_bounds_m3h,
        fa2_bounds_m3h=pc.fa2_bounds_m3h,
    )
    fa1_5 = np.array([diag[(i + 1) * 5 - 1]["fa1_cmd_m3h"] for i in range(env.episode_steps)], dtype=np.float64)
    fa2_5 = np.array([diag[(i + 1) * 5 - 1]["fa2_cmd_m3h"] for i in range(env.episode_steps)], dtype=np.float64)
    tex = compute_valve_texture_metrics(fa1_5, fa2_5)
    m.update(tex)
    m["Mean_L1_dFa_m3h"] = float(np.mean(np.abs(np.diff(fa1_5)) + np.abs(np.diff(fa2_5))))
    m["scenario"] = str(cfg.disturbance.scenario)

    # Kept-horizon latent diagnostics
    c0 = cfg.multi_rate.cut_head_steps * 5
    c1 = c0 + cfg.multi_rate.episode_steps * 5
    dfa_kept = gen.delta_fa_star_traj[c0:c1]
    cid_kept = gen.latent_cluster_id_traj[c0:c1]
    msw_kept = gen.mins_since_switch_traj[c0:c1]
    ph1m = np.array([d["pH3_true"] for d in diag], dtype=np.float64)
    oob1m = (ph1m < 3.0) | (ph1m > 3.5)

    blind_m = msw_kept <= 90
    steady_m = msw_kept >= 150
    c34_m = (cid_kept == 3) | (cid_kept == 4)
    c56_m = (cid_kept == 5) | (cid_kept == 6)

    m["Blind90_OOB_pct"] = float(100.0 * np.mean(oob1m[blind_m])) if np.any(blind_m) else float("nan")
    m["Steady_OOB_pct"] = float(100.0 * np.mean(oob1m[steady_m])) if np.any(steady_m) else float("nan")
    m["BoundaryC34_OOB_pct"] = float(100.0 * np.mean(oob1m[c34_m])) if np.any(c34_m) else float("nan")
    m["OrthoC56_OOB_pct"] = float(100.0 * np.mean(oob1m[c56_m])) if np.any(c56_m) else float("nan")
    m["guardrail_trigger_pct"] = float(getattr(gen, "guardrail_trigger_pct", 0.0))
    m["dfa_star_std"] = float(np.std(dfa_kept))
    m["dfa_star_p95_abs"] = float(np.percentile(np.abs(dfa_kept), 95))
    m["dfa_star_max_abs"] = float(np.max(np.abs(dfa_kept)))
    m["blind90_share_pct"] = float(100.0 * np.mean(blind_m))
    m["n_switches_120h"] = int(np.sum((msw_kept[1:] < msw_kept[:-1]) & (msw_kept[1:] <= 2)))
    m["cluster_counts"] = [int(np.sum(cid_kept == i)) for i in range(7)]

    out: dict[str, Any] = {"kappa": kappa, "kind": kind, "seed": seed, "metrics": m}
    if kind == "Causal160DSmithIMC":
        out["probe_data"] = {
            "obs": np.asarray(obs_seq, dtype=np.float32),
            "dfa_star": np.asarray(dfa_star_5m, dtype=np.float32),
            "mins_sw": np.asarray(mins_sw_5m, dtype=np.int32),
        }
    return out


def _cross_week_ridge_r2(probe_list: list[dict[str, np.ndarray]], mask_fn, drop_actions: bool = False) -> float:
    """4-fold leave-one-week-out Ridge R^2 on Val-4 rollouts."""
    y_all, p_all = [], []
    for i in range(len(probe_list)):
        X_tr = np.concatenate([probe_list[j]["obs"] for j in range(len(probe_list)) if j != i], axis=0)
        y_tr = np.concatenate([probe_list[j]["dfa_star"] for j in range(len(probe_list)) if j != i], axis=0)
        X_va = probe_list[i]["obs"]
        y_va = probe_list[i]["dfa_star"]
        m_va = mask_fn(probe_list[i]["mins_sw"])
        if not np.any(m_va):
            continue
        if drop_actions:
            X_tr = X_tr.reshape(-1, 20, 8)[:, :, [0, 3, 4, 5, 6, 7]].reshape(X_tr.shape[0], -1)
            X_va = X_va.reshape(-1, 20, 8)[:, :, [0, 3, 4, 5, 6, 7]].reshape(X_va.shape[0], -1)
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-3
        Z_tr = ((X_tr - mu) / sd).astype(np.float64)
        Z_va = ((X_va[m_va] - mu) / sd).astype(np.float64)
        ym = float(y_tr.mean())
        ZtZ = Z_tr.T @ Z_tr
        Zty = Z_tr.T @ (y_tr.astype(np.float64) - ym)
        w = np.linalg.solve(ZtZ + 200.0 * np.eye(Z_tr.shape[1]), Zty)
        pred = Z_va @ w + ym
        y_all.append(y_va[m_va].astype(np.float64))
        p_all.append(pred)
    y_cat = np.concatenate(y_all)
    p_cat = np.concatenate(p_all)
    return float(1.0 - np.mean((y_cat - p_cat) ** 2) / max(1e-9, np.var(y_cat)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kappas", type=str, default="0.65,0.80,1.00,1.15")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    kappas = [float(x.strip()) for x in args.kappas.split(",") if x.strip()]
    kinds = ["Oracle_2D", "Oracle_Delay60", "Oracle_Delay90", "Causal160DSmithIMC", "GoodSpatialFF_5m"]
    tasks = [(k, kind, s) for k in kappas for kind in kinds for s in VAL_4_OFFICIAL_SEEDS]

    t0 = time.perf_counter()
    print(f"[A0 Probe] Running {len(tasks)} Val-4 rollouts across kappas={kappas} with {args.workers} workers...")
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        results = list(ex.map(_eval_one_worker, tasks))
    elapsed = time.perf_counter() - t0
    print(f"[A0 Probe] Finished in {elapsed:.1f}s.\n")

    summary: dict[str, Any] = {"kappas": kappas, "val4_seeds": list(VAL_4_OFFICIAL_SEEDS), "rows": {}}
    header = (
        f"{'kappa':>5s} | {'Controller':<18s} | {'AllOOB%':>7s} | {'Blind90':>7s} | {'Steady':>6s} | "
        f"{'C34_OOB':>7s} | {'C56_OOB':>7s} | {'OAR<2.8':>7s} | {'dFa_L1':>6s} | {'Sludge':>6s} | {'Guard%':>6s}"
    )
    print(header)
    print("-" * len(header))

    for k in kappas:
        k_key = f"{k:.2f}"
        summary["rows"][k_key] = {}
        for kind in kinds:
            recs = [r["metrics"] for r in results if abs(r["kappa"] - k) < 1e-9 and r["kind"] == kind]
            agg = summarize_episode_records(recs)
            for extra in (
                "Blind90_OOB_pct",
                "Steady_OOB_pct",
                "BoundaryC34_OOB_pct",
                "OrthoC56_OOB_pct",
                "Mean_L1_dFa_m3h",
                "guardrail_trigger_pct",
                "dfa_star_std",
                "dfa_star_p95_abs",
                "dfa_star_max_abs",
                "blind90_share_pct",
                "n_switches_120h",
            ):
                vals = [r[extra] for r in recs if not math.isnan(r[extra])]
                agg[extra] = float(np.mean(vals)) if vals else float("nan")
            summary["rows"][k_key][kind] = agg
            print(
                f"{k:5.2f} | {kind:<18s} | {agg['All_OOB_pct']:7.2f} | {agg['Blind90_OOB_pct']:7.2f} | "
                f"{agg['Steady_OOB_pct']:6.2f} | {agg['BoundaryC34_OOB_pct']:7.2f} | "
                f"{agg['OrthoC56_OOB_pct']:7.2f} | {agg.get('OAR_below285_pct', 0.0):7.2f} | "
                f"{agg['Mean_L1_dFa_m3h']:6.2f} | {agg['Sludge1_pct']:6.2f} | {agg['guardrail_trigger_pct']:6.2f}"
            )

        # Print trajectory stats + quick no-leakage Ridge R^2 on Causal160DSmithIMC
        probes = [r["probe_data"] for r in results if abs(r["kappa"] - k) < 1e-9 and r["kind"] == "Causal160DSmithIMC"]
        r2_all = _cross_week_ridge_r2(probes, lambda ms: np.ones_like(ms, dtype=bool), drop_actions=False)
        r2_blind = _cross_week_ridge_r2(probes, lambda ms: ms <= 90, drop_actions=False)
        r2_steady = _cross_week_ridge_r2(probes, lambda ms: ms >= 150, drop_actions=False)
        r2_blind_noact = _cross_week_ridge_r2(probes, lambda ms: ms <= 90, drop_actions=True)

        m_ref = summary["rows"][k_key]["Causal160DSmithIMC"]
        summary["rows"][k_key]["a0_diagnostics"] = {
            "dfa_star_std": m_ref["dfa_star_std"],
            "dfa_star_p95_abs": m_ref["dfa_star_p95_abs"],
            "dfa_star_max_abs": m_ref["dfa_star_max_abs"],
            "blind90_share_pct": m_ref["blind90_share_pct"],
            "n_switches_120h": m_ref["n_switches_120h"],
            "guardrail_trigger_pct": m_ref["guardrail_trigger_pct"],
            "ridge_r2_all_160d": r2_all,
            "ridge_r2_blind90_160d": r2_blind,
            "ridge_r2_steady150_160d": r2_steady,
            "ridge_r2_blind90_noact": r2_blind_noact,
        }
        print(
            f"      -> dFa* std={m_ref['dfa_star_std']:.1f} p95={m_ref['dfa_star_p95_abs']:.1f} "
            f"max={m_ref['dfa_star_max_abs']:.1f} m3/h | sw/120h={m_ref['n_switches_120h']:.1f} "
            f"blind90={m_ref['blind90_share_pct']:.1f}% | Ridge R2: all={r2_all:.3f}, "
            f"blind90={r2_blind:.3f} (noAct={r2_blind_noact:.3f}), steady={r2_steady:.3f}\n"
        )

    out_dir = ROOT_V25 / "results" / "stage1_a0"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "a0_floor_probe_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[A0 Probe] Saved summary to {out_path}")


if __name__ == "__main__":
    main()
