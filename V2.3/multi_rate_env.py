"""5-minute supervisory decision wrapper with 100-min warm-up protocol and zero-leakage reward.

Implements V3.1 Section II specifications:
    - Underlying physical ODE & DCS instruments advance at dt = 1 min (`ZhuyeNeutralLeachEnv`),
      configured to `(100 + 2880) / 60` hours so warm-up never prematurely truncates the 48h horizon.
    - `reset(seed)` silently executes 20 supervisory steps (100 min, t in [-100, 0)) under noise-free
      standard `FeedforwardPIDController(style="medium")` to populate the `(20, 7)` 5-min mean window
      with realistic causal measurements before bumplessly handing over control at t = 0.
    - Action semantics: commanded spent-acid setpoint `Fa_cmd in [60, 230] m3/h` <-> `a in [-1, 1]`
      held via Zero-Order Hold (ZOH) over 5 physical minutes.
    - Reward `R_k in [-3, 1]` is C^0-continuous and computed strictly from observable `pH3_meas` and
      `Fa_cmd` (zero oracle leakage), while 2880 1-min ground-truth points are logged separately.
"""
from __future__ import annotations

from collections import deque
import copy
import math
from typing import Sequence
import numpy as np

from baseline_controllers import (
    FeedforwardPIDController,
    IndustrialPIDController,
    ManualOperatorController,
    SplitBaselineController,
    WorkshopBehaviorScheduler2D,
)
from config import LeachBenchmarkConfig, MultiRateConfig
from industrial_env import HISTORY_COLUMNS, HISTORY_COLUMNS_8D, ZhuyeNeutralLeachEnv

OBS_DIM_FLAT = 140      # 20 x 7 (1D mode)
OBS_DIM_FLAT_2D = 160   # 20 x 8 (V2.1-2D mode)
ACT_DIM_2D = 2


def fa_cmd_to_action(fa_cmd_m3h: float | np.ndarray, fa_min: float = 60.0, fa_max: float = 230.0) -> float | np.ndarray:
    """Map commanded spent-acid setpoint [60, 230] m3/h linearly to [-1, 1]."""
    span = fa_max - fa_min
    scaled = 2.0 * (np.asarray(fa_cmd_m3h) - fa_min) / span - 1.0
    clipped = np.clip(scaled, -1.0, 1.0)
    if np.isscalar(fa_cmd_m3h):
        return float(clipped)
    return clipped.astype(np.float32)


def action_to_fa_cmd(a_norm: float | np.ndarray, fa_min: float = 60.0, fa_max: float = 230.0) -> float | np.ndarray:
    """Map normalized policy action [-1, 1] linearly to commanded setpoint [60, 230] m3/h."""
    a_clip = np.clip(np.asarray(a_norm), -1.0, 1.0)
    fa = fa_min + 0.5 * (fa_max - fa_min) * (a_clip + 1.0)
    if np.isscalar(a_norm):
        return float(fa)
    return fa.astype(np.float32)


def fa2d_cmd_to_action(
    fa2d_cmd_m3h: Sequence[float] | np.ndarray,
    fa1_bounds: tuple[float, float] = (20.0, 175.0),
    fa2_bounds: tuple[float, float] = (0.0, 105.0),
) -> np.ndarray:
    """Map 2D commanded flows `(Fa1_cmd, Fa2_cmd)` linearly from `([20, 175], [0, 105])` to `[-1, 1]^2`."""
    arr = np.asarray(fa2d_cmd_m3h, dtype=np.float64)
    lo = np.array([fa1_bounds[0], fa2_bounds[0]], dtype=np.float64)
    hi = np.array([fa1_bounds[1], fa2_bounds[1]], dtype=np.float64)
    scaled = 2.0 * (arr - lo) / (hi - lo) - 1.0
    return np.clip(scaled, -1.0, 1.0).astype(np.float32)


def action_to_fa2d_cmd(
    a_norm: Sequence[float] | np.ndarray,
    fa1_bounds: tuple[float, float] = (20.0, 175.0),
    fa2_bounds: tuple[float, float] = (0.0, 105.0),
) -> np.ndarray:
    """Map normalized 2D policy action `[-1, 1]^2` linearly to `([20, 175], [0, 105])` m3/h."""
    a_clip = np.clip(np.asarray(a_norm, dtype=np.float64), -1.0, 1.0)
    lo = np.array([fa1_bounds[0], fa2_bounds[0]], dtype=np.float64)
    hi = np.array([fa1_bounds[1], fa2_bounds[1]], dtype=np.float64)
    fa = lo + 0.5 * (hi - lo) * (a_clip + 1.0)
    return fa.astype(np.float32)


def compute_observable_minute_reward(ph3_meas: float | np.ndarray, mrcfg: MultiRateConfig | None = None) -> float | np.ndarray:
    """C^0-continuous 1-minute observable pH tracking reward."""
    mc = mrcfg or MultiRateConfig()
    y = np.asarray(ph3_meas, dtype=np.float64)
    half_band = 0.5 * (mc.band_high - mc.band_low)

    if getattr(mc, "use_v22_zero_crossing_reward", False):
        in_b = (y >= mc.band_low) & (y <= mc.band_high)
        r_in = 1.0 - ((y - mc.target_ph) / half_band) ** 2
        r_lo = -np.tanh(np.maximum(0.0, mc.band_low - y) / max(1e-6, float(mc.v22_over_tanh_scale)))
        r_hi = -np.tanh(np.maximum(0.0, y - mc.band_high) / max(1e-6, float(mc.v22_under_tanh_scale)))
        r_obs = np.where(in_b, r_in, np.where(y < mc.band_low, r_lo, r_hi))
        if np.isscalar(ph3_meas):
            return float(r_obs)
        return r_obs

    norm_err = np.minimum(np.abs((y - mc.target_ph) / half_band), 1.0)
    r_track = 1.0 - mc.in_band_quad_weight * (norm_err ** 2)

    e_low = np.maximum(0.0, mc.band_low - y)
    e_high = np.maximum(0.0, y - mc.band_high)
    r_obs = (
        r_track
        - mc.over_acid_lin_weight * (e_low + mc.over_acid_quad_coef * (e_low ** 2))
        - mc.under_acid_lin_weight * (e_high + mc.under_acid_quad_coef * (e_high ** 2))
    )
    if np.isscalar(ph3_meas):
        return float(r_obs)
    return r_obs


def compute_observable_5min_reward(
    ph3_meas_seq: list[float] | np.ndarray,
    fa_cmd_k: float,
    fa_cmd_prev: float,
    mrcfg: MultiRateConfig | None = None,
) -> float:
    """Compute clipped 5-min supervisory reward R_k in [-3.0, +1.0] from observable pH3_meas & Fa_cmd."""
    mc = mrcfg or MultiRateConfig()
    r_sub = compute_observable_minute_reward(np.asarray(ph3_meas_seq, dtype=np.float64), mc)
    slew_pen = mc.cmd_slew_weight * (((float(fa_cmd_k) - float(fa_cmd_prev)) / mc.cmd_slew_norm_m3h) ** 2)
    r_tot = float(np.mean(r_sub)) - slew_pen
    return float(np.clip(r_tot, mc.reward_clip_min, mc.reward_clip_max))


def compute_observable_5min_reward_2d(
    ph3_meas_seq: Sequence[float] | np.ndarray,
    fa2d_cmd_k: Sequence[float] | np.ndarray,
    fa2d_cmd_prev: Sequence[float] | np.ndarray,
    m1_meas_smooth_th: float,
    mrcfg: MultiRateConfig | None = None,
) -> float:
    """Zero-oracle-leakage 2D reward R_k in [-3.0, +1.0] using ONLY pH3_meas, M1_meas, and (Fa1_cmd, Fa2_cmd)."""
    mc = mrcfg or MultiRateConfig()
    r_sub = compute_observable_minute_reward(np.asarray(ph3_meas_seq, dtype=np.float64), mc)
    fa1_k, fa2_k = float(fa2d_cmd_k[0]), float(fa2d_cmd_k[1])
    fa1_p, fa2_p = float(fa2d_cmd_prev[0]), float(fa2d_cmd_prev[1])

    s_norm = max(1.0, float(mc.dual_slew_norm_m3h))
    slew_pen = mc.cmd_slew_weight * (((fa1_k - fa1_p) / s_norm) ** 2 + ((fa2_k - fa2_p) / s_norm) ** 2)

    # Observable Tank-1# minimum acid-to-calcine ratio envelope against Tank-1# sludging
    m1_eff = max(10.0, float(m1_meas_smooth_th))
    sludge_pen = mc.fa1_sludge_weight * (max(0.0, mc.fa1_min_acid_ore_ratio - (fa1_k / m1_eff)) ** 2)

    # Observable primary/secondary split comfort envelope (zero penalty anywhere in Fa2/(Fa1+Fa2) <= 0.42)
    r2_share = fa2_k / max(1.0, fa1_k + fa2_k)
    split_pen = mc.fa2_split_weight * (max(0.0, r2_share - mc.fa2_split_comfort_max) ** 2)

    r_tot = float(np.mean(r_sub)) - slew_pen - sludge_pen - split_pen
    return float(np.clip(r_tot, mc.reward_clip_min, mc.reward_clip_max))


def compute_observable_5min_safety_cost_2d(
    ph3_meas_seq: Sequence[float] | np.ndarray,
    fa2d_cmd_k: Sequence[float] | np.ndarray,
    m1_meas_smooth_th: float,
    mrcfg: MultiRateConfig | None = None,
) -> float:
    """Zero-oracle-leakage binary/graded observable safety cost for CMDP / Safe Offline RL.

    Triggered strictly from observable DCS tags (`pH3_meas < 2.80` severe over-acid warning
    or Tank-1# acid/ore sludge guard `Fa1_cmd / M1_meas < fa1_min_acid_ore_ratio`).
    """
    mc = mrcfg or MultiRateConfig()
    ph_arr = np.asarray(ph3_meas_seq, dtype=np.float64)
    over_280 = bool(np.any(ph_arr < 2.80))
    over_250 = bool(np.any(ph_arr < 2.50))
    m1_eff = max(10.0, float(m1_meas_smooth_th))
    sludge_guard = (float(fa2d_cmd_k[0]) / m1_eff) < float(mc.fa1_min_acid_ore_ratio)
    if over_250:
        return 2.0
    if over_280 or sludge_guard:
        return 1.0
    return 0.0


def make_v22_cut_head_controller(base_cfg: LeachBenchmarkConfig) -> SplitBaselineController:
    """Build deterministic noise-free `medium_static_ff` 2D controller for unified 4h cut-head."""
    cut_cfg = copy.deepcopy(base_cfg)
    cut_cfg.controller.v21_static_ff_mode = True
    cut_cfg.controller.v21_sp_lean_ph = 0.0
    cut_cfg.controller.target_ph = 3.25
    inner = FeedforwardPIDController(cut_cfg, style="medium", exploration=False, static_ff_tau_min=10.0)
    ctrl = SplitBaselineController(
        inner,
        cut_cfg,
        crew_bias_m3h=58.4,
        k_m3_bias=0.0,
        slow_drift_sigma_m3h=0.0,
    )
    ctrl.reset(seed=0)
    return ctrl


def _build_warmup_controller(base_cfg: LeachBenchmarkConfig, seed: int):
    """Build deterministic warm-up controller invariant to Stage-3 PID retuning.

    - V1 / M0-M4 (`enable_v2_diverse_warmup=False`): noise-free `FeedforwardPIDController(style='medium')`.
    - V2 M5 (`enable_v2_diverse_warmup=True`): `IndustrialPIDController` (70%) or `ManualOperatorController` (30%)
      with episode-seeded setpoint bias so t=0 spans [2.88, 3.62] with zero FF traces in obs[0].
    - V2.1 (`enable_v21_wide_regimes=True`): regime-aware damped static-FF (65%) or manual (35%) warm-up
      with mild non-double-counted setpoint spread so t=0 enters cleanly without half-unstable oscillation.
    """
    warm_cfg = copy.deepcopy(base_cfg)
    if warm_cfg.disturbance.enable_v21_wide_regimes:
        rng_w = np.random.default_rng(int(seed) * 7919 + 104729)
        sp_bias = float(rng_w.uniform(-0.05, 0.05))
        c_seed = int(rng_w.integers(1, 1_000_000))
        warm_cfg.controller.v21_static_ff_mode = True
        warm_cfg.controller.v21_sp_lean_ph = 0.0  # avoid double-counting lean + random warmup bias
        warm_cfg.controller.target_ph = float(base_cfg.controller.target_ph + sp_bias)
        warm_cfg.controller.manual_ff_attention = 0.92
        if float(rng_w.random()) < 0.65:
            ctrl = FeedforwardPIDController(warm_cfg, style="medium", exploration=False)
        else:
            ctrl = ManualOperatorController(warm_cfg, target_bias_ph=0.0)
        ctrl.reset(seed=c_seed)
        return ctrl

    warm_cfg.controller.fb_5min_gain_scale = 1.0
    warm_cfg.controller.ind_g_fb = 1.0
    warm_cfg.controller.ind_ki_scale = 1.0
    warm_cfg.controller.ind_ctrl_deadband_ph = 0.0
    warm_cfg.controller.ff_g_fb = 1.0
    warm_cfg.controller.ff_ki_scale = 1.0
    warm_cfg.controller.ff_ctrl_deadband_ph = 0.0

    if not warm_cfg.multi_rate.enable_v2_diverse_warmup:
        ctrl = FeedforwardPIDController(warm_cfg, style="medium", exploration=False)
        ctrl.reset(seed=0)
        return ctrl

    rng_w = np.random.default_rng(int(seed) * 7919 + 104729)
    b_lo, b_hi = warm_cfg.multi_rate.warmup_sp_bias_bounds
    sp_bias = float(rng_w.uniform(b_lo, b_hi))
    c_seed = int(rng_w.integers(1, 1_000_000))
    if float(rng_w.random()) < 0.70:
        ctrl = IndustrialPIDController(warm_cfg, target_bias_ph=sp_bias, exploration=False)
    else:
        ctrl = ManualOperatorController(warm_cfg, target_bias_ph=sp_bias)
    ctrl.reset(seed=c_seed)
    return ctrl


class MultiRateLeachEnv:
    """5-minute supervisory control wrapper around 1-minute `ZhuyeNeutralLeachEnv`."""

    def __init__(
        self,
        cfg: LeachBenchmarkConfig | None = None,
        *,
        decision_minutes: int | None = None,
        window_len: int | None = None,
        warmup_steps: int | None = None,
        cut_head_steps: int | None = None,
        episode_steps: int | None = None,
    ):
        self.user_cfg = copy.deepcopy(cfg) if cfg is not None else LeachBenchmarkConfig()
        mc = self.user_cfg.multi_rate

        self.decision_minutes = int(mc.decision_minutes if decision_minutes is None else decision_minutes)
        self.window_len = int(mc.window_len if window_len is None else window_len)
        self.warmup_steps = int(mc.warmup_steps if warmup_steps is None else warmup_steps)
        self.cut_head_steps = int(mc.cut_head_steps if cut_head_steps is None else cut_head_steps)
        self.episode_steps = int(mc.episode_steps if episode_steps is None else episode_steps)
        self.act_dim = int(mc.act_dim)
        self.obs_channels = int(mc.obs_channels)

        if self.decision_minutes < 1:
            raise ValueError("decision_minutes must be >= 1.")
        if self.window_len < 1:
            raise ValueError("window_len must be >= 1.")

        self.cut_head_minutes = self.cut_head_steps * self.decision_minutes
        self.warmup_minutes = self.warmup_steps * self.decision_minutes
        self.horizon_minutes = self.episode_steps * self.decision_minutes
        total_minutes = self.cut_head_minutes + self.warmup_minutes + self.horizon_minutes

        base_cfg = copy.deepcopy(self.user_cfg)
        base_cfg.duration_hours = float(total_minutes) / 60.0
        self.cfg = base_cfg
        self.base_env = ZhuyeNeutralLeachEnv(base_cfg)

        self._window_ring: deque[np.ndarray] = deque(maxlen=self.window_len)
        self._m1_causal_ring: deque[float] = deque(maxlen=3)
        self._sup_step_idx = 0
        self._fa_cmd_prev = base_cfg.plant.fa_nom_m3h
        self._fa2d_cmd_prev = np.array(
            [
                base_cfg.plant.alpha_acid_nom * base_cfg.plant.fa_nom_m3h,
                (1.0 - base_cfg.plant.alpha_acid_nom) * base_cfg.plant.fa_nom_m3h,
            ],
            dtype=np.float32,
        )
        self._cur_obs_1min: dict[str, np.ndarray] | None = None
        self._eval_diagnostics: list[dict] = []
        self._episode_obs_return = 0.0

    def _build_obs(self) -> dict[str, np.ndarray]:
        win = np.stack(list(self._window_ring), axis=0).astype(np.float32)
        return {
            "window": win,
            "flat": win.reshape(-1).copy(),
        }

    def reset(self, *, seed: int = 0) -> tuple[dict[str, np.ndarray], dict]:
        obs_1min, reset_info = self.base_env.reset(seed=int(seed))
        warmup_obs_1min_seq: list[dict[str, np.ndarray]] = [obs_1min]
        pre_cut_diags: list[dict] = []

        self._window_ring.clear()
        self._m1_causal_ring.clear()
        fa_init = float(reset_info.get("fa0_m3h", self.cfg.plant.fa_nom_m3h))
        fa1_init = float(reset_info.get("fa1_0_m3h", self.cfg.plant.alpha_acid_nom * fa_init))
        fa2_init = float(reset_info.get("fa2_0_m3h", fa_init - fa1_init))
        fa_cmd = fa_init
        fa2d_cmd = np.array([fa1_init, fa2_init], dtype=np.float32)
        behav_sched_2d: WorkshopBehaviorScheduler2D | None = None

        if self.cut_head_steps > 0 and self.act_dim == 2:
            if getattr(self.cfg.multi_rate, "use_v22_fixed_cut_head", False):
                cut_ctrl = make_v22_cut_head_controller(self.cfg)
                cut_ctrl.bumpless_init(fa2d_cmd, obs_1min, [obs_1min], dt_min_ref=self.decision_minutes)
                for _ in range(self.cut_head_steps):
                    fa2d_cmd = cut_ctrl.decide(obs_1min, dt_min=self.decision_minutes)
                    fa_cmd = float(fa2d_cmd.sum())
                    dcs_rows = []
                    for _ in range(self.decision_minutes):
                        obs_1min, _, _, trunc_c, _ = self.base_env.step(fa2d_cmd)
                        if trunc_c:
                            raise RuntimeError("Base environment truncated prematurely during cut-head window.")
                        cut_ctrl.observe_minute(obs_1min)
                        warmup_obs_1min_seq.append(obs_1min)
                        dcs_rows.append(obs_1min["history"][-1])
                        pre_cut_diags.append(dict(self.base_env._diagnostics[-1]))
                    mean_row = np.mean(np.stack(dcs_rows, axis=0), axis=0, dtype=np.float64).astype(np.float32)
                    self._window_ring.append(mean_row)
                    self._m1_causal_ring.append(float(mean_row[3]))
            else:
                behav_sched_2d = WorkshopBehaviorScheduler2D(
                    self.cfg,
                    seed=int(seed),
                    cut_head_steps=self.cut_head_steps,
                    kept_episode_steps=self.episode_steps,
                )
                behav_sched_2d.init_at_cold_start(fa2d_cmd, obs_1min)
                for _ in range(self.cut_head_steps):
                    fa2d_cmd = behav_sched_2d.step_supervisory(obs_1min)
                    fa_cmd = float(fa2d_cmd.sum())
                    dcs_rows = []
                    for _ in range(self.decision_minutes):
                        obs_1min, _, _, trunc_c, _ = self.base_env.step(fa2d_cmd)
                        if trunc_c:
                            raise RuntimeError("Base environment truncated prematurely during cut-head window.")
                        behav_sched_2d.observe_minute(obs_1min)
                        warmup_obs_1min_seq.append(obs_1min)
                        dcs_rows.append(obs_1min["history"][-1])
                        pre_cut_diags.append(dict(self.base_env._diagnostics[-1]))
                    mean_row = np.mean(np.stack(dcs_rows, axis=0), axis=0, dtype=np.float64).astype(np.float32)
                    self._window_ring.append(mean_row)
                    self._m1_causal_ring.append(float(mean_row[3]))
            if len(warmup_obs_1min_seq) > 125:
                warmup_obs_1min_seq = warmup_obs_1min_seq[-125:]

        if self.warmup_steps > 0:
            warm_ctrl = _build_warmup_controller(self.cfg, int(seed))
            if self.cfg.disturbance.enable_v21_wide_regimes:
                warm_ctrl.bumpless_init(fa_cmd, obs_1min, warmup_obs_1min_seq, dt_min_ref=self.decision_minutes)
            else:
                warm_ctrl.observe_minute(obs_1min)

            for _ in range(self.warmup_steps):
                fa_cmd = warm_ctrl.decide(obs_1min, dt_min=self.decision_minutes)
                dcs_rows = []
                for _ in range(self.decision_minutes):
                    obs_1min, _, _, trunc_w, _ = self.base_env.step(fa_cmd)
                    if trunc_w:
                        raise RuntimeError("Base environment truncated prematurely during warm-up.")
                    warm_ctrl.observe_minute(obs_1min)
                    warmup_obs_1min_seq.append(obs_1min)
                    dcs_rows.append(obs_1min["history"][-1])
                mean_row = np.mean(np.stack(dcs_rows, axis=0), axis=0, dtype=np.float64).astype(np.float32)
                self._window_ring.append(mean_row)

        if len(self._window_ring) < self.window_len:
            row0 = obs_1min["history"][-1].astype(np.float32)
            while len(self._window_ring) < self.window_len:
                self._window_ring.appendleft(row0.copy())
        if len(self._m1_causal_ring) < 3:
            m1_0 = float(obs_1min["history"][-1, 3])
            while len(self._m1_causal_ring) < 3:
                self._m1_causal_ring.appendleft(m1_0)

        self._sup_step_idx = 0
        self._fa_cmd_prev = float(fa_cmd)
        self._fa2d_cmd_prev = fa2d_cmd.copy()
        self._cur_obs_1min = obs_1min
        self._eval_diagnostics.clear()
        self._episode_obs_return = 0.0

        obs = self._build_obs()
        info = {
            "step": 0,
            "fa_cmd0": float(fa_cmd),
            "fa2d_cmd0": fa2d_cmd.copy(),
            "obs_1min": obs_1min,
            "warmup_obs_1min_seq": warmup_obs_1min_seq,
            "pre_cut_diagnostics": pre_cut_diags,
            "behavior_scheduler_2d": behav_sched_2d,
        }
        return obs, info

    def step(self, fa_cmd_m3h: float | Sequence[float] | np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict]:
        if self._cur_obs_1min is None:
            raise RuntimeError("MultiRateLeachEnv must be reset() before step().")
        if self._sup_step_idx >= self.episode_steps:
            raise RuntimeError("Episode already truncated; call reset() before stepping again.")

        pc = self.cfg.plant
        is_2d = self.act_dim == 2 or self.base_env.dual_valve_mode

        if is_2d:
            arr_in = np.asarray(fa_cmd_m3h, dtype=np.float64).reshape(-1)
            if arr_in.size >= 2:
                f1 = float(np.clip(arr_in[0], *pc.fa1_bounds_m3h))
                f2 = float(np.clip(arr_in[1], *pc.fa2_bounds_m3h))
            else:
                tot = float(np.clip(arr_in[0], pc.fa_min_m3h, pc.fa_max_m3h))
                f1 = float(np.clip(pc.alpha_acid_nom * tot, *pc.fa1_bounds_m3h))
                f2 = float(np.clip(tot - f1, *pc.fa2_bounds_m3h))
            if f2 < self.cfg.instrument.fa2_zero_seat_m3h:
                f2 = 0.0
            fa2d_cmd = np.array([f1, f2], dtype=np.float32)
            fa_cmd = float(f1 + f2)
            net_cmd_delta = abs(fa_cmd - float(self._fa2d_cmd_prev.sum()))
            dfa1_step = abs(f1 - float(self._fa2d_cmd_prev[0]))
            dfa2_step = abs(f2 - float(self._fa2d_cmd_prev[1]))
            # L1 dual-valve actuator travel catches anti-phase (+Fa1, -Fa2) chattering!
            cmd_delta_step = dfa1_step + dfa2_step
            step_input: float | np.ndarray = fa2d_cmd
            # Causal M1_meas observed in s_k BEFORE action a_k is applied over [t_k, t_{k+1})
            m1_smooth_causal = float(np.mean(self._m1_causal_ring))
        else:
            fa_cmd = float(np.clip(float(np.asarray(fa_cmd_m3h).reshape(-1)[0]), pc.fa_min_m3h, pc.fa_max_m3h))
            fa2d_cmd = np.array([pc.alpha_acid_nom * fa_cmd, (1.0 - pc.alpha_acid_nom) * fa_cmd], dtype=np.float32)
            cmd_delta_step = abs(fa_cmd - self._fa_cmd_prev)
            net_cmd_delta = cmd_delta_step
            dfa1_step = 0.0
            dfa2_step = 0.0
            step_input = fa_cmd
            m1_smooth_causal = 24.0

        obs_1min_seq: list[dict[str, np.ndarray]] = []
        dcs_rows: list[np.ndarray] = []
        ph3_meas_sub: list[float] = []

        for sub_m in range(self.decision_minutes):
            obs_1min, _, term_sub, trunc_sub, _ = self.base_env.step(step_input)
            obs_1min_seq.append(obs_1min)
            row_m = obs_1min["history"][-1]
            dcs_rows.append(row_m)
            ph3_meas_sub.append(float(row_m[0]))

            # Copy post-cut/post-warmup 1-min diagnostic point and re-index time to [1..horizon_min]
            raw_diag = dict(self.base_env._diagnostics[-1])
            eval_min_idx = len(self._eval_diagnostics) + 1
            raw_diag["step"] = eval_min_idx
            raw_diag["time_min"] = float(eval_min_idx)
            raw_diag["time_hr"] = float(eval_min_idx) / 60.0
            raw_diag["sup_step"] = self._sup_step_idx + 1
            raw_diag["fa_cmd_step_delta_m3h"] = cmd_delta_step if sub_m == 0 else 0.0
            raw_diag["fa1_cmd_step_delta_m3h"] = dfa1_step if sub_m == 0 else 0.0
            raw_diag["fa2_cmd_step_delta_m3h"] = dfa2_step if sub_m == 0 else 0.0
            self._eval_diagnostics.append(raw_diag)

            if term_sub:
                raise RuntimeError("Unexpected terminal signal from non-shutdown leaching simulator.")
            if trunc_sub and not (self._sup_step_idx == self.episode_steps - 1 and sub_m == self.decision_minutes - 1):
                raise RuntimeError("Base environment truncated before completing all supervisory steps.")

        mean_row = np.mean(np.stack(dcs_rows, axis=0), axis=0, dtype=np.float64).astype(np.float32)
        self._window_ring.append(mean_row)
        self._m1_causal_ring.append(float(mean_row[3]))

        if is_2d:
            r_k = compute_observable_5min_reward_2d(
                ph3_meas_sub,
                fa2d_cmd,
                self._fa2d_cmd_prev,
                m1_smooth_causal,
                self.cfg.multi_rate,
            )
            c_k = compute_observable_5min_safety_cost_2d(
                ph3_meas_sub,
                fa2d_cmd,
                m1_smooth_causal,
                self.cfg.multi_rate,
            )
            self._fa2d_cmd_prev = fa2d_cmd.copy()
        else:
            r_k = compute_observable_5min_reward(ph3_meas_sub, fa_cmd, self._fa_cmd_prev, self.cfg.multi_rate)
            c_k = 1.0 if float(np.min(ph3_meas_sub)) < 2.80 else 0.0

        self._episode_obs_return += r_k
        self._fa_cmd_prev = fa_cmd
        self._cur_obs_1min = obs_1min_seq[-1]
        self._sup_step_idx += 1

        terminated = False
        truncated = self._sup_step_idx >= self.episode_steps
        next_obs = self._build_obs()
        info = {
            "step": self._sup_step_idx,
            "fa_cmd_m3h": fa_cmd,
            "fa2d_cmd_m3h": fa2d_cmd.copy(),
            "cmd_delta_m3h": cmd_delta_step,
            "net_cmd_delta_m3h": net_cmd_delta,
            "dfa1_m3h": dfa1_step,
            "dfa2_m3h": dfa2_step,
            "safety_cost": float(c_k),
            "pH3_meas_mean": float(mean_row[0]),
            "obs_1min": obs_1min_seq[-1],
            "obs_1min_seq": obs_1min_seq,
        }
        return next_obs, r_k, terminated, truncated, info

    def step_normalized(self, action_norm: float | Sequence[float] | np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict]:
        """Convenience wrapper accepting normalized action `a in [-1, 1]` (1D) or `[-1, 1]^2` (2D)."""
        pc = self.cfg.plant
        if self.act_dim == 2 or self.base_env.dual_valve_mode:
            a_vec = np.asarray(action_norm, dtype=np.float64).reshape(-1)[:2]
            fa2d = action_to_fa2d_cmd(a_vec, pc.fa1_bounds_m3h, pc.fa2_bounds_m3h)
            return self.step(fa2d)
        a_scalar = float(np.asarray(action_norm).reshape(-1)[0])
        fa_cmd = float(action_to_fa_cmd(a_scalar, pc.fa_min_m3h, pc.fa_max_m3h))
        return self.step(fa_cmd)

    def get_diagnostics(self) -> list[dict]:
        return list(self._eval_diagnostics)


def run_1min_post_warmup_episode(
    cfg: LeachBenchmarkConfig,
    ctrl,
    *,
    seed: int,
    warmup_steps: int | None = None,
    cut_head_steps: int | None = None,
    decision_minutes_warmup: int = 5,
    eval_minutes: int | None = None,
) -> tuple[list[dict], float]:
    """Run a native 1-min controller on the EXACT same post-warmup / post-cut-head disturbance timeline.

    Guarantees 100% identical initial plant state at evaluation t = 0 and 100% identical exogenous trajectory
    exo(t) over the full horizon when comparing 1-min native baselines against 5-min controllers & RL policies.
    """
    mc = cfg.multi_rate
    is_2d = mc.act_dim == 2 or cfg.disturbance.enable_v21_dual_valve_and_m3
    c_steps = int(mc.cut_head_steps if cut_head_steps is None else cut_head_steps)
    w_steps = int(mc.warmup_steps if warmup_steps is None else warmup_steps)
    dt_w = int(decision_minutes_warmup)
    c_mins = c_steps * dt_w
    w_mins = w_steps * dt_w
    h_mins = int(mc.episode_steps * mc.decision_minutes if eval_minutes is None else eval_minutes)

    base_cfg = copy.deepcopy(cfg)
    base_cfg.duration_hours = float(c_mins + w_mins + h_mins) / 60.0
    base_env = ZhuyeNeutralLeachEnv(base_cfg)

    obs_1min, reset_info = base_env.reset(seed=int(seed))
    warmup_seq = [obs_1min]

    fa_init = float(reset_info.get("fa0_m3h", base_cfg.plant.fa_nom_m3h))
    fa1_init = float(reset_info.get("fa1_0_m3h", base_cfg.plant.alpha_acid_nom * fa_init))
    fa2_init = float(reset_info.get("fa2_0_m3h", fa_init - fa1_init))
    fa_cmd = fa_init
    fa2d_cmd = np.array([fa1_init, fa2_init], dtype=np.float32)
    win_m1: deque[float] = deque([float(obs_1min["history"][-1, 3])] * 3, maxlen=3)

    if c_steps > 0 and is_2d:
        if getattr(mc, "use_v22_fixed_cut_head", False):
            cut_ctrl = make_v22_cut_head_controller(base_cfg)
            cut_ctrl.bumpless_init(fa2d_cmd, obs_1min, [obs_1min], dt_min_ref=dt_w)
            for _ in range(c_steps):
                fa2d_cmd = cut_ctrl.decide(obs_1min, dt_min=dt_w)
                fa_cmd = float(fa2d_cmd.sum())
                m1_sub = []
                for _ in range(dt_w):
                    obs_1min, _, _, _, _ = base_env.step(fa2d_cmd)
                    cut_ctrl.observe_minute(obs_1min)
                    warmup_seq.append(obs_1min)
                    m1_sub.append(float(obs_1min["history"][-1, 3]))
                win_m1.append(float(np.mean(m1_sub)))
        else:
            behav_sched = WorkshopBehaviorScheduler2D(
                base_cfg, seed=int(seed), cut_head_steps=c_steps, kept_episode_steps=mc.episode_steps
            )
            behav_sched.init_at_cold_start(fa2d_cmd, obs_1min)
            for _ in range(c_steps):
                fa2d_cmd = behav_sched.step_supervisory(obs_1min)
                fa_cmd = float(fa2d_cmd.sum())
                m1_sub = []
                for _ in range(dt_w):
                    obs_1min, _, _, _, _ = base_env.step(fa2d_cmd)
                    behav_sched.observe_minute(obs_1min)
                    warmup_seq.append(obs_1min)
                    m1_sub.append(float(obs_1min["history"][-1, 3]))
                win_m1.append(float(np.mean(m1_sub)))
        if len(warmup_seq) > 125:
            warmup_seq = warmup_seq[-125:]

    if w_steps > 0:
        warm_ctrl = _build_warmup_controller(base_cfg, int(seed))
        if base_cfg.disturbance.enable_v21_wide_regimes:
            warm_ctrl.bumpless_init(fa_cmd, obs_1min, warmup_seq, dt_min_ref=dt_w)
        else:
            warm_ctrl.observe_minute(obs_1min)

        for _ in range(w_steps):
            fa_cmd = warm_ctrl.decide(obs_1min, dt_min=dt_w)
            for _ in range(dt_w):
                obs_1min, _, _, _, _ = base_env.step(fa_cmd)
                warm_ctrl.observe_minute(obs_1min)
                warmup_seq.append(obs_1min)

    init_handover: float | np.ndarray = fa2d_cmd.copy() if is_2d else float(fa_cmd)
    ctrl.bumpless_init(init_handover, obs_1min, warmup_seq, dt_min_ref=1)

    eval_diags: list[dict] = []
    obs_ret_5m = 0.0
    prev_cmd_5m = float(fa_cmd)
    prev_cmd2d_5m = fa2d_cmd.copy()
    ph_buf_5m: list[float] = []
    m1_buf_5m: list[float] = []
    last_cmd_in_5m = float(fa_cmd)
    last_cmd2d_in_5m = fa2d_cmd.copy()

    for m_idx in range(h_mins):
        u_cmd = ctrl.decide(obs_1min, dt_min=1)
        obs_1min, _, _, _, _ = base_env.step(u_cmd)
        ctrl.observe_minute(obs_1min)

        d = dict(base_env._diagnostics[-1])
        d["step"] = m_idx + 1
        d["time_min"] = float(m_idx + 1)
        d["time_hr"] = float(m_idx + 1) / 60.0
        if m_idx == 0:
            d["fa_cmd0_m3h"] = float(fa_cmd)
            d["fa1_cmd0_m3h"] = float(fa2d_cmd[0])
            d["fa2_cmd0_m3h"] = float(fa2d_cmd[1])
        eval_diags.append(d)

        ph_buf_5m.append(float(obs_1min["history"][-1, 0]))
        m1_buf_5m.append(float(obs_1min["history"][-1, 3]))
        if is_2d:
            arr_u = np.asarray(u_cmd, dtype=np.float64).reshape(-1)
            f1_u = float(np.clip(arr_u[0], *base_cfg.plant.fa1_bounds_m3h))
            f2_u = float(np.clip(arr_u[1], *base_cfg.plant.fa2_bounds_m3h)) if arr_u.size >= 2 else 0.0
            if f2_u < base_cfg.instrument.fa2_zero_seat_m3h:
                f2_u = 0.0
            last_cmd2d_in_5m = np.array([f1_u, f2_u], dtype=np.float32)
            last_cmd_in_5m = float(f1_u + f2_u)
        else:
            last_cmd_in_5m = float(np.asarray(u_cmd).reshape(-1)[0])

        if len(ph_buf_5m) == 5:
            if is_2d:
                m1_sm = float(np.mean(win_m1))
                obs_ret_5m += compute_observable_5min_reward_2d(
                    ph_buf_5m, last_cmd2d_in_5m, prev_cmd2d_5m, m1_sm, mc
                )
                prev_cmd2d_5m = last_cmd2d_in_5m.copy()
                win_m1.append(float(np.mean(m1_buf_5m)))
            else:
                obs_ret_5m += compute_observable_5min_reward(ph_buf_5m, last_cmd_in_5m, prev_cmd_5m, mc)
                prev_cmd_5m = last_cmd_in_5m
            ph_buf_5m.clear()
            m1_buf_5m.clear()

    return eval_diags, float(obs_ret_5m)


def evaluate_5min_episode_metrics(
    diag: list[dict],
    obs_return: float,
    cmd_deltas: list[float] | np.ndarray,
    *,
    fa_min_m3h: float = 60.0,
    fa_max_m3h: float = 230.0,
    fa1_bounds_m3h: tuple[float, float] = (20.0, 175.0),
    fa2_bounds_m3h: tuple[float, float] = (0.0, 105.0),
) -> dict[str, float]:
    """Compute full 1-min ground-truth metallurgical & control KPIs for an episode."""
    ph3 = np.array([d["pH3_true"] for d in diag], dtype=np.float64)
    ph3_m = np.array([d["pH3_meas"] for d in diag], dtype=np.float64)
    fa_true = np.array([d["fa_true_m3h"] for d in diag], dtype=np.float64)
    fa_cmd = np.array([d["fa_cmd_m3h"] for d in diag], dtype=np.float64)
    fe3 = np.array([d["c_fe3_3_gl"] for d in diag], dtype=np.float64)
    eta_zn = np.array([d["zn_leach_eff_pct"] for d in diag], dtype=np.float64)

    in_band = (ph3 >= 3.0) & (ph3 <= 3.5)
    tight_band = (ph3 >= 3.15) & (ph3 <= 3.35)
    over_acid = ph3 < 3.0
    severe_over = ph3 < 2.85
    over_280 = ph3 < 2.80
    over_250 = ph3 < 2.50
    under_acid = ph3 > 3.5
    in_band_meas = (ph3_m >= 3.0) & (ph3_m <= 3.5)

    def _max_true_run(mask: np.ndarray) -> float:
        if not np.any(mask):
            return 0.0
        padded = np.concatenate([[0], mask.astype(np.int8), [0]])
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        return float(np.max(ends - starts)) if starts.size > 0 else 0.0

    max_oob_run_min = _max_true_run(~in_band)
    max_over_run_min = _max_true_run(over_acid)
    act_track_mae = float(np.mean(np.abs(fa_true - fa_cmd)))

    cd = np.asarray(cmd_deltas, dtype=np.float64)
    mean_step_dfa_cmd = float(np.mean(np.abs(cd))) if cd.size > 0 else 0.0

    is_dual = ("fa1_cmd_m3h" in diag[0]) and (float(fa_max_m3h) >= 265.0)
    if is_dual:
        fa1_cmd = np.array([d["fa1_cmd_m3h"] for d in diag], dtype=np.float64)
        fa2_cmd = np.array([d["fa2_cmd_m3h"] for d in diag], dtype=np.float64)
        lo1, hi1 = float(fa1_bounds_m3h[0]), float(fa1_bounds_m3h[1])
        _lo2, hi2 = float(fa2_bounds_m3h[0]), float(fa2_bounds_m3h[1])
        fa1_sat = (fa1_cmd <= lo1 + 1.0) | (fa1_cmd >= hi1 - 1.0)
        fa2_hi_sat = fa2_cmd >= hi2 - 1.0
        # Physical valve limit saturation (note: Fa2 == 0.0 is normal trim shutoff, tracked in Fa2_Zero_pct)
        near_sat = fa1_sat | fa2_hi_sat
        fa1_sat_pct = float(100.0 * np.mean(fa1_sat))
        fa2_hi_sat_pct = float(100.0 * np.mean(fa2_hi_sat))
    else:
        near_sat = (fa_cmd <= float(fa_min_m3h) + 1.0) | (fa_cmd >= float(fa_max_m3h) - 1.0)
        fa1_sat_pct = 0.0
        fa2_hi_sat_pct = 0.0

    fa1_true = np.array([d.get("fa1_true_m3h", 0.75 * d["fa_true_m3h"]) for d in diag], dtype=np.float64)
    fa2_true = np.array([d.get("fa2_true_m3h", 0.25 * d["fa_true_m3h"]) for d in diag], dtype=np.float64)
    s_zno_1 = np.array([d.get("s_zno_1_gl", 0.0) for d in diag], dtype=np.float64)
    s_zno_3 = np.array([d.get("s_zno_3_gl", d.get("s_zno_s_3_gl", 0.0)) for d in diag], dtype=np.float64)
    iso_raw = np.array([bool(d.get("iso_shift_active", False)) for d in diag], dtype=np.bool_)
    reg_flags = np.array([int(d.get("regime_flag", 0)) for d in diag], dtype=np.int32)
    has_rflags = any("regime_flag" in d for d in diag)
    # Include 105-min downstream hydraulic settling wake after Iso-Total Shift (`bit 1` when regime_flag is logged)
    if has_rflags:
        iso_eval = (reg_flags & 2) != 0
    else:
        iso_eval = iso_raw.copy()
        for idx_i in np.flatnonzero(iso_raw):
            iso_eval[idx_i : min(len(iso_eval), idx_i + 105)] = True
    iso_oob = float(100.0 * np.mean(~in_band[iso_eval])) if np.any(iso_eval) else 0.0

    # Minute-weighted per-regime counts & OOB% (NaN when a regime did not appear in this week)
    reg_ids = np.array([int(d.get("regime_id", 1)) for d in diag], dtype=np.int32)
    oob_mask = ~in_band
    reg_metrics: dict[str, float] = {}
    for rk, rmask in (
        ("R1", reg_ids == 1),
        ("R2", reg_ids == 2),
        ("R3", reg_ids == 3),
        ("R4a", reg_ids == 4),
        ("R4b", reg_ids == 5),
        ("R4", (reg_ids == 4) | (reg_ids == 5)),
        ("Transient", ((reg_flags & 14) != 0) if has_rflags else ((reg_ids == 4) | (reg_ids == 5))),
        ("Steady", ((reg_flags & 14) == 0) if has_rflags else ((reg_ids != 4) & (reg_ids != 5))),
        ("HighLoad", ((reg_flags & 1) != 0) if has_rflags else (reg_ids == 3)),
        ("IsoWake", ((reg_flags & 2) != 0) if has_rflags else iso_eval),
        ("HiddenWake", ((reg_flags & 4) != 0) if has_rflags else np.zeros_like(oob_mask)),
        ("FeedWake", ((reg_flags & 8) != 0) if has_rflags else np.zeros_like(oob_mask)),
    ):
        m_cnt = int(np.sum(rmask))
        o_cnt = int(np.sum(oob_mask & rmask))
        reg_metrics[f"{rk}_min"] = float(m_cnt)
        reg_metrics[f"{rk}_oob_min"] = float(o_cnt)
        reg_metrics[f"{rk}_OOB_pct"] = (100.0 * o_cnt / float(m_cnt)) if m_cnt > 0 else float("nan")

    n_sup = max(1, cd.size if cd.size > 0 else (len(diag) // 5))

    return {
        "OOB_pct": float(100.0 * np.mean(~in_band)),
        "IBR_30_35_pct": float(100.0 * np.mean(in_band)),
        "IBR_315_335_pct": float(100.0 * np.mean(tight_band)),
        "OAR_below30_pct": float(100.0 * np.mean(over_acid)),
        "OAR_below285_pct": float(100.0 * np.mean(severe_over)),
        "OAR_below280_pct": float(100.0 * np.mean(over_280)),
        "OAR_below250_pct": float(100.0 * np.mean(over_250)),
        "Max_OOB_Run_min": max_oob_run_min,
        "Max_OverAcid_Run_min": max_over_run_min,
        "Actuator_Track_MAE_m3h": act_track_mae,
        "UAR_above35_pct": float(100.0 * np.mean(under_acid)),
        "OOB_meas_pct": float(100.0 * np.mean(~in_band_meas)),
        "IsoShift_OOB_pct": iso_oob,
        **reg_metrics,
        "RMSE_325": float(np.sqrt(np.mean((ph3 - 3.25) ** 2))),
        "Mean_step_dFa_cmd": mean_step_dfa_cmd,
        "Mean_Fa_cmd_m3h": float(np.mean(fa_cmd)),
        "Mean_Fa_true_m3h": float(np.mean(fa_true)),
        "Fa1_Share_mean": float(np.mean(fa1_true / np.maximum(1.0, fa_true))),
        "Fa2_Zero_pct": float(100.0 * np.mean(fa2_true < 0.2)),
        "Sat_pct": float(100.0 * np.mean(near_sat)),
        "Fa1_Sat_pct": fa1_sat_pct,
        "Fa2_HighSat_pct": fa2_hi_sat_pct,
        "Init_pH3_true": float(ph3[0]),
        "Sludge1_pct": float(100.0 * np.mean(s_zno_1 > 6.0)),
        "Max_Sludge1_gl": float(np.max(s_zno_1)) if s_zno_1.size > 0 else 0.0,
        "Unleached_ZnO3_gl": float(np.mean(s_zno_3)),
        "Mean_Fe3_gl": float(np.mean(fe3)),
        "P95_Fe3_gl": float(np.percentile(fe3, 95.0)),
        "Mean_ZnEff_pct": float(np.mean(eta_zn)),
        "Obs_Return": float(obs_return),
        "Avg_Step_Return": float(obs_return) / float(n_sup),
    }
