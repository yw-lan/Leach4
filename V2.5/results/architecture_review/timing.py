"""Paired, isolated ablation of the V2.5 LIMS read clock. No changes to project files."""
from review_common import CAL, TRAIN, VAL, dump_csv, dump_json, np, read_pair, reset, scores
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor


def clone_action(beh, obs1, value):
    # decide() only assigns scalars/new arrays and advances rng_micro. Never advance the live RNG.
    other = copy.copy(beh)
    other.rng_micro = copy.deepcopy(beh.rng_micro)
    return other.decide(obs1, float(value), dt_min=5)


def run(job):
    from baseline_controllers import HomologousCascadeBehaviorV25, OffLogLimsSimulatorV25
    from multi_rate_env import fa2d_cmd_to_action
    seed, rho, mode = job
    cfg, env, obs, ri = reset(seed)
    obs1, warm = ri["obs_1min"], ri["warmup_obs_1min_seq"]
    legacy = OffLogLimsSimulatorV25(cfg, seed=seed)
    u0 = legacy.reset_from_env(env.base_env, obs1, warm)
    minute = copy.deepcopy(legacy)
    u1 = u0.copy()
    beh = HomologousCascadeBehaviorV25(cfg, seed=seed, rho=rho)
    beh.bumpless_init(ri["fa2d_cmd0"], obs1, warm, u_offlog_0=float(u0[-1]))

    # Read after each minute using exactly the existing _read_true_tuple endpoint rule.
    # Both branches keep the project's initialization and _cur_exo convention unchanged.
    step1 = env.base_env.step
    shifts = {"tit": [], "lab": []}

    def hooked(cmd):
        result = step1(cmd)
        minute.observe_minute(result[0], env.base_env)
        for kind in shifts:
            report = getattr(minute, f"_last_{kind}_min")
            sample = report - getattr(minute, f"tau_{kind}_min")
            if report == minute._min_idx and sample > 0:
                shifts[kind].append((-sample) % 5)
        return result

    env.base_env.step = hooked
    diff, actdiff, direct, err, reward = [], [], [], [], []
    replay = seed == TRAIN[0]
    if replay:
        ds, dg = read_pair(rho)
    for t in range(env.episode_steps):
        assert legacy._min_idx == minute._min_idx == 5 * t
        assert legacy._last_tit_min == minute._last_tit_min
        assert legacy._last_lab_min == minute._last_lab_min
        diff.append(np.abs(u1 - u0))
        using, other = (u0, u1) if mode == "block" else (u1, u0)
        alt = clone_action(beh, obs1, other[-1])
        neutral = clone_action(beh, obs1, 0.0)
        cmd = beh.decide(obs1, float(using[-1]), dt_min=5)
        actdiff.append(np.abs(alt - cmd).sum())
        direct.append(np.abs(neutral - cmd).sum())
        nxt, r, term, trunc, info = env.step(cmd)
        reward.append(r)
        if replay:
            a = fa2d_cmd_to_action(info["fa2d_cmd_m3h"])
            err.append([np.max(np.abs(obs["flat"] - ds["observations"][t])),
                        np.max(np.abs(u0 - dg["u_offlog_8d"][t])),
                        np.max(np.abs(a - ds["actions"][t])),
                        abs(float(np.float32(r) - ds["rewards"][t]))])
        assert not term and trunc == (t == 1439)
        for o in info["obs_1min_seq"]:
            beh.observe_minute(o)
            legacy.observe_minute(o, env.base_env)
        _, u0 = legacy.step_supervisory_smooth(dt_min=5)
        _, u1 = minute.step_supervisory_smooth(dt_min=5)
        obs, obs1 = nxt, info["obs_1min"]
    env.base_env.step = step1
    if replay:
        assert np.max(err) < 1e-6, np.max(err, axis=0)
    if rho == 0:
        assert max(direct) == max(actdiff) == 0
    d = np.stack(diff)
    result = dict(split="train_replay" if replay else ("val" if seed in VAL else "calib"),
                  seed=seed, rho=rho, clock=mode, **scores(env), mean_reward=np.mean(reward),
                  tit_n=len(shifts["tit"]), tit_shifted=sum(x > 0 for x in shifts["tit"]),
                  lab_n=len(shifts["lab"]), lab_shifted=sum(x > 0 for x in shifts["lab"]),
                  tit_minutes=np.mean(shifts["tit"]), lab_minutes=np.mean(shifts["lab"]),
                  ch1_mae=np.mean(d[:, 0]), ph2_mae=np.mean(d[:, 2]), u_mae=np.mean(d[:, -1]),
                  u_q95=np.quantile(d[:, -1], 0.95), u_max=np.max(d[:, -1]),
                  changed_clock_pct=100 * np.mean(np.array(actdiff) > 1e-4),
                  changed_remove_u_pct=100 * np.mean(np.array(direct) > 1e-4),
                  l1_clock=np.mean(actdiff), l1_remove_u=np.mean(direct),
                  train_max_err=float(np.max(err)) if err else "")
    return result


def summarize(rows):
    out = {"replay_max_abs_error": max(float(r["train_max_err"]) for r in rows if r["split"] == "train_replay")}
    for split in ("val", "calib", "combined"):
        ds = [r for r in rows if r["split"] == split or (split == "combined" and r["split"] != "train_replay")]
        block = [r for r in ds if r["rho"] == 1 and r["clock"] == "block"]
        point = [r for r in ds if r["rho"] == 1 and r["clock"] == "minute"]
        rho0 = [r for r in ds if r["rho"] == 0]
        assert [r["seed"] for r in block] == [r["seed"] for r in point] == [r["seed"] for r in rho0]
        def mean(xs, k):
            return float(np.mean([r[k] for r in xs]))
        delta = np.array([p["oob"] - b["oob"] for p, b in zip(point, block)])
        averages = ("oob", "low", "high", "severe", "depth", "max_depth", "mean_reward")
        out[split] = dict(n=len(block), original_rho0={k: mean(rho0,k) for k in averages},
                          original_rho1={k: mean(block,k) for k in averages},
                          minute_rho1={k: mean(point,k) for k in averages},
                          minute_minus_block_pp=float(delta.mean()), improved_weeks=int((delta < 0).sum()),
                          range_pp=[float(delta.min()), float(delta.max())],
                          fixed_path={k:mean(block,k) for k in ("tit_minutes", "lab_minutes", "u_mae", "u_q95",
                                      "changed_clock_pct", "changed_remove_u_pct", "l1_clock", "l1_remove_u")},
                          max_u_error=max(float(r["u_max"]) for r in block))
        for kind in ("tit", "lab"):
            total, moved = [sum(r[f"{kind}_{k}"] for r in block) for k in ("n", "shifted")]
            out[split]["fixed_path"][kind + "_n"] = total
            out[split]["fixed_path"][kind + "_shifted"] = moved
    return out


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=6)
    args = pa.parse_args()
    jobs = [(TRAIN[0], 1, "block")] + [(s, rho, c) for s in VAL + CAL
                                      for rho, c in ((0, "block"), (1, "block"), (1, "minute"))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for j, r in enumerate(pool.map(run, jobs), start=1):
            rows.append(r)
            print(j, r["seed"], r["rho"], r["clock"], round(r["oob"], 3), flush=True)
    dump_csv("timing_by_seed.csv", rows)
    dump_json("timing_summary.json", summarize(rows))
