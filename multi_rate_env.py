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
import numpy as np

from baseline_controllers import (
    FeedforwardPIDController,
    IndustrialPIDController,
    ManualOperatorController,
)
from config import LeachBenchmarkConfig, MultiRateConfig
from industrial_env import HISTORY_COLUMNS, ZhuyeNeutralLeachEnv

OBS_DIM_FLAT = 140  # 20 x 7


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


def compute_observable_minute_reward(ph3_meas: float | np.ndarray, mrcfg: MultiRateConfig | None = None) -> float | np.ndarray:
    """C^0-continuous 1-minute observable reward (+0.35 everywhere outside [3.0, 3.5] before penalties)."""
    mc = mrcfg or MultiRateConfig()
    y = np.asarray(ph3_meas, dtype=np.float64)
    half_band = 0.5 * (mc.band_high - mc.band_low)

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


def _build_warmup_controller(base_cfg: LeachBenchmarkConfig, seed: int):
    """Build deterministic warm-up controller invariant to Stage-3 PID retuning.

    - V1 / M0-M4 (`enable_v2_diverse_warmup=False`): noise-free `FeedforwardPIDController(style='medium')`.
    - V2 M5 (`enable_v2_diverse_warmup=True`): `IndustrialPIDController` (70%) or `ManualOperatorController` (30%)
      with episode-seeded setpoint bias so t=0 spans [2.88, 3.62] with zero FF traces in obs[0].
    """
    warm_cfg = copy.deepcopy(base_cfg)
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
        episode_steps: int | None = None,
    ):
        self.user_cfg = copy.deepcopy(cfg) if cfg is not None else LeachBenchmarkConfig()
        mc = self.user_cfg.multi_rate

        self.decision_minutes = int(mc.decision_minutes if decision_minutes is None else decision_minutes)
        self.window_len = int(mc.window_len if window_len is None else window_len)
        self.warmup_steps = int(mc.warmup_steps if warmup_steps is None else warmup_steps)
        self.episode_steps = int(mc.episode_steps if episode_steps is None else episode_steps)

        if self.decision_minutes < 1:
            raise ValueError("decision_minutes must be >= 1.")
        if self.window_len < 2:
            raise ValueError("window_len must be >= 2.")

        self.warmup_minutes = self.warmup_steps * self.decision_minutes
        self.horizon_minutes = self.episode_steps * self.decision_minutes
        total_minutes = self.warmup_minutes + self.horizon_minutes

        base_cfg = copy.deepcopy(self.user_cfg)
        base_cfg.duration_hours = float(total_minutes) / 60.0
        self.cfg = base_cfg
        self.base_env = ZhuyeNeutralLeachEnv(base_cfg)

        self._window_ring: deque[np.ndarray] = deque(maxlen=self.window_len)
        self._sup_step_idx = 0
        self._fa_cmd_prev = base_cfg.plant.fa_nom_m3h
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
        obs_1min, _ = self.base_env.reset(seed=int(seed))
        warmup_obs_1min_seq: list[dict[str, np.ndarray]] = [obs_1min]

        warm_ctrl = _build_warmup_controller(self.cfg, int(seed))
        warm_ctrl.observe_minute(obs_1min)

        self._window_ring.clear()
        fa_cmd = self.cfg.plant.fa_nom_m3h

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

        if self.warmup_steps == 0:
            row0 = obs_1min["history"][-1].astype(np.float32)
            for _ in range(self.window_len):
                self._window_ring.append(row0.copy())

        self._sup_step_idx = 0
        self._fa_cmd_prev = float(fa_cmd)
        self._cur_obs_1min = obs_1min
        self._eval_diagnostics.clear()
        self._episode_obs_return = 0.0

        obs = self._build_obs()
        info = {
            "step": 0,
            "fa_cmd0": float(fa_cmd),
            "obs_1min": obs_1min,
            "warmup_obs_1min_seq": warmup_obs_1min_seq,
        }
        return obs, info

    def step(self, fa_cmd_m3h: float) -> tuple[dict[str, np.ndarray], float, bool, bool, dict]:
        if self._cur_obs_1min is None:
            raise RuntimeError("MultiRateLeachEnv must be reset() before step().")
        if self._sup_step_idx >= self.episode_steps:
            raise RuntimeError("Episode already truncated; call reset() before stepping again.")

        pc = self.cfg.plant
        fa_cmd = float(np.clip(fa_cmd_m3h, pc.fa_min_m3h, pc.fa_max_m3h))
        cmd_delta_step = abs(fa_cmd - self._fa_cmd_prev)

        obs_1min_seq: list[dict[str, np.ndarray]] = []
        dcs_rows: list[np.ndarray] = []
        ph3_meas_sub: list[float] = []

        for sub_m in range(self.decision_minutes):
            obs_1min, _, term_sub, trunc_sub, _ = self.base_env.step(fa_cmd)
            obs_1min_seq.append(obs_1min)
            row_m = obs_1min["history"][-1]
            dcs_rows.append(row_m)
            ph3_meas_sub.append(float(row_m[0]))

            # Copy post-warmup 1-min diagnostic point and re-index time to [1..2880] min (0..48 h)
            raw_diag = dict(self.base_env._diagnostics[-1])
            eval_min_idx = len(self._eval_diagnostics) + 1
            raw_diag["step"] = eval_min_idx
            raw_diag["time_min"] = float(eval_min_idx)
            raw_diag["time_hr"] = float(eval_min_idx) / 60.0
            raw_diag["sup_step"] = self._sup_step_idx + 1
            raw_diag["fa_cmd_step_delta_m3h"] = cmd_delta_step if sub_m == 0 else 0.0
            self._eval_diagnostics.append(raw_diag)

            if term_sub:
                raise RuntimeError("Unexpected terminal signal from non-shutdown leaching simulator.")
            if trunc_sub and not (self._sup_step_idx == self.episode_steps - 1 and sub_m == self.decision_minutes - 1):
                raise RuntimeError("Base environment truncated before completing all supervisory steps.")

        mean_row = np.mean(np.stack(dcs_rows, axis=0), axis=0, dtype=np.float64).astype(np.float32)
        self._window_ring.append(mean_row)

        r_k = compute_observable_5min_reward(ph3_meas_sub, fa_cmd, self._fa_cmd_prev, self.cfg.multi_rate)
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
            "cmd_delta_m3h": cmd_delta_step,
            "pH3_meas_mean": float(mean_row[0]),
            "obs_1min": obs_1min_seq[-1],
            "obs_1min_seq": obs_1min_seq,
        }
        return next_obs, r_k, terminated, truncated, info

    def step_normalized(self, action_norm: float | np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict]:
        """Convenience wrapper accepting normalized action a in [-1, 1]."""
        a_scalar = float(np.asarray(action_norm).reshape(-1)[0])
        fa_cmd = float(action_to_fa_cmd(a_scalar, self.cfg.plant.fa_min_m3h, self.cfg.plant.fa_max_m3h))
        return self.step(fa_cmd)

    def get_diagnostics(self) -> list[dict]:
        return list(self._eval_diagnostics)


def run_1min_post_warmup_episode(
    cfg: LeachBenchmarkConfig,
    ctrl,
    *,
    seed: int,
    warmup_steps: int | None = None,
    decision_minutes_warmup: int = 5,
    eval_minutes: int | None = None,
) -> tuple[list[dict], float]:
    """Run a native 1-min controller on the EXACT same post-100-min warm-up disturbance timeline.

    Guarantees 100% identical initial plant state at t = 0 and 100% identical exogenous trajectory
    exo(t) over t in [0, 48 h) when comparing 1-min native baselines against 5-min controllers.
    """
    mc = cfg.multi_rate
    w_steps = int(mc.warmup_steps if warmup_steps is None else warmup_steps)
    w_mins = w_steps * int(decision_minutes_warmup)
    h_mins = int(mc.episode_steps * mc.decision_minutes if eval_minutes is None else eval_minutes)

    base_cfg = copy.deepcopy(cfg)
    base_cfg.duration_hours = float(w_mins + h_mins) / 60.0
    base_env = ZhuyeNeutralLeachEnv(base_cfg)

    obs_1min, _ = base_env.reset(seed=int(seed))
    warmup_seq = [obs_1min]

    warm_ctrl = _build_warmup_controller(base_cfg, int(seed))
    warm_ctrl.observe_minute(obs_1min)

    fa_cmd = base_cfg.plant.fa_nom_m3h
    for _ in range(w_steps):
        fa_cmd = warm_ctrl.decide(obs_1min, dt_min=int(decision_minutes_warmup))
        for _ in range(int(decision_minutes_warmup)):
            obs_1min, _, _, _, _ = base_env.step(fa_cmd)
            warm_ctrl.observe_minute(obs_1min)
            warmup_seq.append(obs_1min)

    ctrl.bumpless_init(float(fa_cmd), obs_1min, warmup_seq, dt_min_ref=1)

    eval_diags: list[dict] = []
    obs_ret_5m = 0.0
    prev_cmd_5m = float(fa_cmd)
    ph_buf_5m: list[float] = []
    last_cmd_in_5m = float(fa_cmd)

    for m_idx in range(h_mins):
        u_cmd = ctrl.decide(obs_1min, dt_min=1)
        obs_1min, _, _, _, _ = base_env.step(u_cmd)
        ctrl.observe_minute(obs_1min)

        d = dict(base_env._diagnostics[-1])
        d["step"] = m_idx + 1
        d["time_min"] = float(m_idx + 1)
        d["time_hr"] = float(m_idx + 1) / 60.0
        eval_diags.append(d)

        ph_buf_5m.append(float(obs_1min["history"][-1, 0]))
        last_cmd_in_5m = float(u_cmd)
        if len(ph_buf_5m) == 5:
            obs_ret_5m += compute_observable_5min_reward(ph_buf_5m, last_cmd_in_5m, prev_cmd_5m, mc)
            prev_cmd_5m = last_cmd_in_5m
            ph_buf_5m.clear()

    return eval_diags, float(obs_ret_5m)


def evaluate_5min_episode_metrics(diag: list[dict], obs_return: float, cmd_deltas: list[float] | np.ndarray) -> dict[str, float]:
    """Compute full 1-min ground-truth metallurgical & control KPIs for a 48h episode."""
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
    under_acid = ph3 > 3.5
    in_band_meas = (ph3_m >= 3.0) & (ph3_m <= 3.5)

    cd = np.asarray(cmd_deltas, dtype=np.float64)
    mean_step_dfa_cmd = float(np.mean(np.abs(cd))) if cd.size > 0 else 0.0
    near_sat = (fa_cmd <= 61.0) | (fa_cmd >= 229.0)

    return {
        "OOB_pct": float(100.0 * np.mean(~in_band)),
        "IBR_30_35_pct": float(100.0 * np.mean(in_band)),
        "IBR_315_335_pct": float(100.0 * np.mean(tight_band)),
        "OAR_below30_pct": float(100.0 * np.mean(over_acid)),
        "OAR_below285_pct": float(100.0 * np.mean(severe_over)),
        "UAR_above35_pct": float(100.0 * np.mean(under_acid)),
        "OOB_meas_pct": float(100.0 * np.mean(~in_band_meas)),
        "RMSE_325": float(np.sqrt(np.mean((ph3 - 3.25) ** 2))),
        "Mean_step_dFa_cmd": mean_step_dfa_cmd,
        "Mean_Fa_cmd_m3h": float(np.mean(fa_cmd)),
        "Mean_Fa_true_m3h": float(np.mean(fa_true)),
        "Sat_pct": float(100.0 * np.mean(near_sat)),
        "Init_pH3_true": float(ph3[0]),
        "Mean_Fe3_gl": float(np.mean(fe3)),
        "P95_Fe3_gl": float(np.percentile(fe3, 95.0)),
        "Mean_ZnEff_pct": float(np.mean(eta_zn)),
        "Obs_Return": float(obs_return),
    }
