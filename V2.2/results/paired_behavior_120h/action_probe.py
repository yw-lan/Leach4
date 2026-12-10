"""Matched same-state interventions: change the first five-minute command only."""
from pathlib import Path
import copy
import csv
import json
import numpy as np
from run_comparison import (
    EXO, SPECS, CTRL_SEED, MultiRateLeachEnv, make_v22_2d_config, instantiate_v22_role_controller,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "action_probe"
SEEDS = (20027, 40003)
H = 36
MED = "medium_static_ff"


def checkpoints(reg):
    """Early and middle of the longest observed block of each requested regime."""
    groups = {}
    edges = np.r_[0, np.flatnonzero(reg[1:] != reg[:-1]) + 1, len(reg)]
    for j in (1, 2, 3):
        beg, end = max(((a,b) for a,b in zip(edges[:-1],edges[1:]) if reg[a] == j),
                       key=lambda p: p[1] - p[0])
        for slot, k in (("early", (int(beg)+4)//5 + 3), ("middle", int(beg+end)//10)):
            assert beg <= k*5 < end and (k+H)*5 <= len(reg)
            groups[k] = j, slot
    assert len(groups) == 6
    return groups


def sync_last_command(ctrl, cmd):
    if hasattr(ctrl, "_held_fa2d"):
        ctrl._held_fa2d = cmd.copy()
    if hasattr(ctrl, "inner"):
        ctrl.inner._prev_cmd = float(cmd.sum(dtype=np.float64))
    ctrl.splitter._prev_fa1, ctrl.splitter._prev_fa2 = map(float, cmd)
    ctrl.splitter._prev_fa_tot = float(cmd.sum(dtype=np.float64))


def collect(seed):
    saved = np.genfromtxt(HERE/f"paired_trace_seed{seed}.csv", delimiter=",", names=True)
    where = checkpoints(saved["regime_id"])
    cfg = make_v22_2d_config()
    ref = MultiRateLeachEnv(cfg)
    _, info = ref.reset(seed=seed)
    minute = info["obs_1min"]
    prev = info["fa2d_cmd0"]
    roles = [s.role for s in SPECS]
    ctrls = {s.role:instantiate_v22_role_controller(s,cfg) for s in SPECS}
    for p in ctrls.values():
        p.reset(seed=CTRL_SEED)
        p.bumpless_init(prev, minute, info["warmup_obs_1min_seq"], dt_min_ref=5)
    snaps, actions = {}, []
    for k in range(max(where)+H):
        proposals = {n:p.decide(minute,dt_min=5) for n,p in ctrls.items()}
        if k in where:
            snaps[k] = (copy.deepcopy(ref), copy.deepcopy(ctrls[MED]), proposals, prev.copy())
        _, reward, term, trunc, info = ref.step(proposals[MED])
        assert not term
        prev = info["fa2d_cmd_m3h"]
        actions.append(prev.copy())
        for n,p in ctrls.items():
            # Shadow roles see the same process and applied commands. Keep
            # their own filter, integral and inspection timer state.
            if n != MED:
                sync_last_command(p, prev)
            for x in info["obs_1min_seq"]:
                p.observe_minute(x)
        minute = info["obs_1min"]
    diag = ref.get_diagnostics()
    def select(trace, keys):
        return np.array([[x[f] for f in keys] for x in trace])
    def oob(ph):
        return (ph<3.0)|(ph>3.5)
    def severity(ph):
        return np.maximum(3-ph,0)+np.maximum(ph-3.5,0)
    assert np.allclose(select(diag,["pH3_true"]).ravel(),
                       saved[MED+"__pH3_true"][:len(diag)], atol=1e-6, rtol=0)
    rows, curves = [], {}
    for k,(before, follow, proposals, previous) in sorted(snaps.items()):
        j, slot = where[k]
        baseline_diag = diag[k*5:(k+H)*5]
        expected_exo = select(baseline_diag, EXO)
        expected_ph = select(baseline_diag, ["pH3_true"]).ravel()
        for continuation in ("fixed_commands","medium_feedback"):
            for n in roles:
                e = copy.deepcopy(before)
                ctrl = copy.deepcopy(follow)
                last_obs = e._cur_obs_1min
                assert np.array_equal(e.base_env.plant.state,before.base_env.plant.state)
                assert np.array_equal(e._build_obs()["flat"],before._build_obs()["flat"])
                trace_rewards, applied, travel = [], [], []
                for i in range(H):
                    a = (proposals[n] if i==0 else actions[k+i] if continuation=="fixed_commands"
                         else ctrl.decide(last_obs,dt_min=5))
                    _, rr, end, timeout, info = e.step(a)
                    assert not end and (not timeout or i==H-1)
                    trace_rewards.append(rr)
                    applied.append(info["fa2d_cmd_m3h"])
                    travel.append(info["cmd_delta_m3h"])
                    if continuation=="medium_feedback":
                        if i==0 and not np.array_equal(applied[-1],actions[k]):
                            sync_last_command(ctrl,applied[-1])
                        for x in info["obs_1min_seq"]:
                            ctrl.observe_minute(x)
                    last_obs=info["obs_1min"]
                d = e.get_diagnostics()[-H*5:]
                assert np.array_equal(select(d,EXO), expected_exo)
                if continuation=="fixed_commands":
                    assert np.array_equal(applied[1:],actions[k+1:k+H])
                ph = select(d,["pH3_true"]).ravel()
                if n==MED:
                    assert np.array_equal(ph,expected_ph)
                sludge = select(d,["s_zno_1_gl"]).ravel()
                rows.append(dict(seed=seed, step=k, hour=k/12, regime=j, slot=slot, role=n, follow=continuation,
                    initial_ph_meas=float(before._cur_obs_1min["history"][-1,0]),
                    prev_fa1=float(previous[0]), prev_fa2=float(previous[1]),
                    fa1=float(applied[0][0]), fa2=float(applied[0][1]),
                    oob_min_180=int(oob(ph).sum()), excess_ph_min_180=float(severity(ph).sum()),
                    oob_min_5=int(oob(ph[:5]).sum()), reward_180=float(sum(trace_rewards)),
                    max_ph_delta_vs_med=float(np.max(abs(ph-expected_ph))),
                    ph_abs_error_180=float(np.abs(ph-3.25).sum()),
                    sludge_min_180=int((sludge>6.).sum()), total_travel=float(sum(travel))))
                curves[f"{seed}_{j}_{slot}_{continuation}_{n}"]=ph
    print(seed, "verified across", len(where), "checkpoints", len(rows), "intervention branches", flush=True)
    return rows, curves


def main():
    OUT.mkdir(exist_ok=True)
    rows, curves = [], {}
    for seed in SEEDS:
        r,c = collect(seed)
        rows.extend(r)
        curves.update(c)
    assert len(rows)==len(curves)==72
    with (OUT/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,list(rows[0])); w.writeheader();w.writerows(rows)
    np.savez_compressed(OUT/"ph_1min.npz",**curves)
    protocol = dict(seeds=SEEDS, predeclared_pick="largest block per R1-R3, +15 min or midpoint",
                    controller_seed=CTRL_SEED, intervention_min=5, horizon_min=180,
                    checked=["same complete reset copy", "same applied disturbance every minute",
                             "same post-intervention commands in fixed_commands arm",
                             "medium branch reproduces original reference pH exactly in both arms"])
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
