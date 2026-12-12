"""Fork true pre-action simulator states to test the meaning of the four heuristic gradient labels.

Sample at most two decisions per zone per training week without looking at the outcome.
The simulator's unmodified rewards, actuator logic, exogenous traces and RNG are retained.
Only the first total command is perturbed. The follow-up is either the fixed logged
sequence or the archived raw160 IQL policy (the offline critic has a different target).
"""
from review_common import OUT, ROOT, TRAIN, dump_csv, np, read_pair, reset
from concurrent.futures import ProcessPoolExecutor
import argparse
import copy
import hashlib

ZONES = ("latent_low", "latent_high", "oob_low", "oob_high")
HORIZON = 36
H = (1, 6, 12, 18, 24, 36)
MIX = np.array((0.65, 0.35))
STEPS = (0.5, 2.0)


def zones(ph, age, star, cmd):
    latent = (age >= 15) & (age <= 90) & (ph >= 3.0) & (ph <= 3.5)
    masks = [latent & (star <= -10), latent & (star >= 10),
             (ph >= 2.7) & (ph < 3.0) & (cmd > 45), (ph > 3.5) & (ph <= 3.7) & (cmd < 245)]
    return np.select(masks, ZONES, default="other")


def select(seed, pre, cmd, obs):
    rng = np.random.default_rng([seed, 4721])
    # No truncation, no switching across the Fa2 zero seat and no extrapolation beyond the delta box.
    feasible = ((np.abs(cmd - obs[:, -7:-5]) + MIX * max(STEPS) <= 15).all(axis=1)
        & (cmd[:, 0] > 22) & (cmd[:, 0] < 173) & (cmd[:, 1] > 5) & (cmd[:, 1] < 103))
    feasible[0] = False
    feasible[len(obs) - HORIZON + 1:] = False
    candidates = {z: rng.permutation(np.flatnonzero(feasible & (pre == z))) for z in ZONES}
    picked = []
    for _ in range(2):
        for z in rng.permutation(ZONES):
            for t in candidates[z]:
                if all(abs(t - s) >= HORIZON for s in picked):
                    picked.append(int(t))
                    break
    return sorted(picked)


def copy_state(env):
    # Diagnostics lists are output-only, keeping the entire week in each branch is wasteful.
    return copy.deepcopy(env, {id(env._eval_diagnostics): [], id(env.base_env._diagnostics): []})


def rollout(state, commands, pol, perturb):
    sim = copy_state(state)
    r = []
    for j, cmd in enumerate(commands):
        if j == 0:
            act = np.asarray(cmd + perturb * MIX, dtype=np.float32)
        elif pol is not None:
            act = pol.act_fa_cmd_batch(obs["flat"])
        else:
            act = cmd
        obs, val, term, trunc, info = sim.step(act)
        if j == 0:
            assert np.max(np.abs(info["fa2d_cmd_m3h"] - act)) < 1e-5
        assert not term and (not trunc or j == HORIZON - 1)
        r.append(val)
    d = sim.get_diagnostics()
    ph = np.asarray([row["pH3_true"] for row in d])
    exo = np.asarray([(row["cf_true_gl"],row["beta_sol_true"],row["csup_true_gl"],row["regime_id"]) for row in d])
    depth = np.maximum(3.0 - ph, 0.0) + np.maximum(ph - 3.5, 0.0)
    return (np.cumsum(np.asarray(r) * 0.97**np.arange(HORIZON)), float(depth.sum()),
            int(np.sum(depth > 0)), hashlib.sha256(exo.tobytes()).hexdigest(), np.asarray(r), ph)


def setup_worker():
    global ds, dg, policy
    from offline_rl_policy_np import DeltaRLNumpyPolicy
    ds, dg = read_pair(1)
    p = ROOT / "results" / "stage1_fastcheck" / "checkpoints" / "rho10_raw160" / "IQL_s0_step40000.npz"
    policy = DeltaRLNumpyPolicy.load_npz(p)
    assert policy.feature_mode == "raw160_delta"


def evaluate(i):
    from baseline_controllers import HomologousCascadeBehaviorV25
    from multi_rate_env import action_to_fa2d_cmd, fa2d_cmd_to_action
    seed = TRAIN[i]
    cfg, env, obs, ri = reset(seed)
    sl = slice(i * 1440, (i+1) * 1440)
    u = dg["u_offlog_8d"][sl, -1]
    ac = ds["actions"][sl]
    expected = ds["observations"][sl]
    cmds = action_to_fa2d_cmd(ac)
    ph, age, star = (dg[k][sl] for k in ("pH3_true_5m", "mins_since_switch_5m", "delta_fa_star_5m"))
    pre = zones(np.roll(ph, 1), np.roll(age, 1), np.roll(star, 1), cmds.sum(axis=1))
    post = zones(ph, age, star, cmds.sum(axis=1))
    picks = select(seed, pre, cmds, expected)
    saved = {}
    obs1 = ri["obs_1min"]
    beh = HomologousCascadeBehaviorV25(cfg, seed=seed, rho=1)
    beh.bumpless_init(ri["fa2d_cmd0"], obs1, ri["warmup_obs_1min_seq"], u_offlog_0=float(u[0]))
    # Recover the exact float32 physical commands to avoid round-trip error in the normalized file.
    for t in range(len(ac)):
        assert np.array_equal(obs["flat"], expected[t]), (seed, t)
        if t in picks:
            saved[t] = copy_state(env)
        cmd = beh.decide(obs1, float(u[t]), dt_min=5)
        obs, r, _, _, info = env.step(cmd)
        cmds[t] = info["fa2d_cmd_m3h"]
        assert np.array_equal(fa2d_cmd_to_action(cmds[t]), ac[t])
        for o in info["obs_1min_seq"]:
            beh.observe_minute(o)
        obs1 = info["obs_1min"]
    out = []
    for t, state in saved.items():
        k = 1440*i + t
        center = cmds[t:t+HORIZON]
        reference = rollout(state, center, None, 0)
        assert np.max(np.abs(reference[4] - ds["rewards"][k:k+HORIZON])) < 1e-6
        assert np.max(np.abs(reference[5] - dg["pH3_true_1m"].reshape(-1)[5*k:5*(k+HORIZON)])) < 1e-5
        for tail, pol in (("archived_IQL", policy), ("fixed_log", None)):
            g0, d0, o0, h0, _, _ = reference if pol is None else rollout(state, center, pol, 0)
            for step in (STEPS if pol is not None else (2.0,)):
                gm, dm, om, hm, _, _ = rollout(state, center, pol, -step)
                gp, dp, op, hp, _, _ = rollout(state, center, pol, step)
                assert hm == hp == h0 == reference[3]
                row = dict(idx=k, seed=seed, t=t, zone=pre[t], post=post[t], age=int(age[t-1]),
                           ph=float(ph[t-1]), star=float(star[t-1]), fa1=cmds[t,0], fa2=cmds[t,1],
                           tail=tail, step=step, want=1 if pre[t].endswith("high") else -1,
                           depth_minus=dm, depth_ref=d0, depth_plus=dp, oob_minus=om, oob_ref=o0, oob_plus=op)
                for h in H:
                    row[f"g{h}_minus"] = gm[h-1]
                    row[f"g{h}_ref"] = g0[h-1]
                    row[f"g{h}_plus"] = gp[h-1]
                out.append(row)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup_worker) as pool:
        for i, batch in enumerate(pool.map(evaluate, range(30))):
            rows.extend(batch)
            print(i+1, TRAIN[i], len(batch), flush=True)
    dump_csv("paired_rollouts.csv", rows)
