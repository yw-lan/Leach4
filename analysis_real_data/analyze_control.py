"""Quantitative diagnosis of why pH control is poor in the real leaching dataset.

Assumes 1-min sampling. Prints: overall/segment OOB, excursion episodes with preceding input changes,
operator acid-move statistics, feedforward evidence, and a lagged linear pH model.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"E:/postgraduate/data/浸出数据.xlsx")
LO, HI = 3.0, 3.5

df = pd.read_excel(SRC)
df.columns = ["pH", "Fsup", "Fa1", "Fa2", "Fmix", "M1", "M2", "M3", "Fa", "M"]
n = len(df)
t_h = np.arange(n) / 60.0
ph = df.pH.to_numpy()

# ---------------------------------------------------------------- 1. overall
print(f"N={n} rows (~{n/60:.1f} h @1min)")
oob = (ph < LO) | (ph > HI)
print(f"OOB={oob.mean()*100:.1f}%  over-acid(<3.0)={np.mean(ph<LO)*100:.1f}%  under-acid(>3.5)={np.mean(ph>HI)*100:.1f}%")
print(f"pH<2.8: {np.mean(ph<2.8)*100:.1f}%   pH<2.5: {np.mean(ph<2.5)*100:.1f}%")

stop = (df.M < 5).to_numpy()
acid_off = (df.Fa < 5).to_numpy()
print(f"calcine stopped (M<5) {stop.mean()*100:.1f}%  acid off (Fa<5) {acid_off.mean()*100:.1f}%")
# shutdown window = calcine total < 20 t/h (partial restart) -- find contiguous block
low_feed = (df.M < 25).to_numpy()
print(f"low feed (M<25 t/h) {low_feed.mean()*100:.1f}% of time, OOB inside {oob[low_feed].mean()*100:.1f}%, outside {oob[~low_feed].mean()*100:.1f}%")

# ---------------------------------------------------------------- 2. pH plateaus (data quality)
runs, cur = [], 1
for i in range(1, n):
    if ph[i] == ph[i - 1]:
        cur += 1
    else:
        runs.append(cur)
        cur = 1
runs.append(cur)
runs = np.array(runs)
print(f"pH constant-value runs: median {np.median(runs):.0f}, p95 {np.percentile(runs,95):.0f}, max {runs.max()} rows; "
      f"rows in runs>=30: {runs[runs>=30].sum()/n*100:.1f}%")

# ---------------------------------------------------------------- 3. excursion episodes
def episodes(mask, min_len=15, merge_gap=20):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    eps, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p > merge_gap:
            eps.append((s, p))
            s = i
        p = i
    eps.append((s, p))
    return [(a, b) for a, b in eps if b - a + 1 >= min_len]


def ctx(a, look=120):
    """Input changes from (a-look) to a, plus acid/ore ratio."""
    s = max(0, a - look)
    row = {}
    for c in ["Fa1", "Fa2", "Fa", "M1", "M2", "M3", "M", "Fsup", "Fmix"]:
        row["d" + c] = df[c].iloc[a] - df[c].iloc[s]
    return row


rows = []
for kind, mask in [("过酸", ph < LO), ("欠酸", ph > HI)]:
    for a, b in episodes(mask):
        seg = ph[a:b + 1]
        r = {"type": kind, "start_h": t_h[a], "dur_h": (b - a + 1) / 60, "extreme": seg.min() if kind == "过酸" else seg.max()}
        r.update(ctx(a, 120))
        # operator response: first acid change in the corrective direction after leaving band
        fa = df.Fa.to_numpy()
        sign = -1 if kind == "过酸" else +1
        resp = None
        for k in range(a, min(n, b + 240)):
            if sign * (fa[k] - fa[a]) > 3.0:  # >3 m3/h corrective move
                resp = (k - a)
                break
        r["first_corr_move_min"] = resp
        r["Fa_change_during"] = fa[b] - fa[a]
        rows.append(r)
ep = pd.DataFrame(rows).sort_values("start_h")
pd.set_option("display.width", 250)
print("\nExcursion episodes (>=15 min). d* = change over the 2 h BEFORE leaving the band:")
print(ep.round(1).to_string(index=False))

# ---------------------------------------------------------------- 4. operator acid moves
dfa = df.Fa.diff().to_numpy()
fa_running = ~acid_off
moves = np.flatnonzero((np.abs(dfa) > 2.0) & fa_running)
# merge consecutive-minute moves into one action
acts = []
for i in moves:
    if acts and i - acts[-1][1] <= 3:
        acts[-1][1] = i
    else:
        acts.append([i, i])
sizes = np.array([df.Fa.iloc[b] - df.Fa.iloc[max(0, a - 1)] for a, b in acts])
gaps = np.diff([a for a, _ in acts]) if len(acts) > 1 else np.array([])
print(f"\nAcid moves (|dFa|>2 m3/h, merged): {len(acts)} in {fa_running.sum()/60:.0f} running hours "
      f"-> {len(acts)/(fa_running.sum()/60):.2f} per hour; median interval {np.median(gaps):.0f} min, p90 {np.percentile(gaps,90):.0f} min")
print(f"move size |dFa|: median {np.median(np.abs(sizes)):.1f}, p90 {np.percentile(np.abs(sizes),90):.1f} m3/h")

# direction correctness: when pH is out of band, is acid moved the right way?
right = wrong = 0
for a, b in acts:
    p = ph[max(0, a - 1)]
    d = df.Fa.iloc[b] - df.Fa.iloc[max(0, a - 1)]
    if p < LO:
        right += d < 0
        wrong += d > 0
    elif p > HI:
        right += d > 0
        wrong += d < 0
print(f"moves made while pH out of band: right direction {right}, wrong direction {wrong}")

# time out of band with NO acid move at all for >=60 min
fa = df.Fa.to_numpy()
idle_oob = 0
for i in range(60, n):
    if oob[i] and fa_running[i] and np.ptp(fa[i - 60:i + 1]) < 2.0:
        idle_oob += 1
print(f"OOB minutes where acid unchanged for previous 60 min: {idle_oob} ({idle_oob/max(1,oob.sum())*100:.1f}% of OOB minutes)")

# ---------------------------------------------------------------- 5. feedforward evidence
dM = df.M.diff().to_numpy()
cal_steps = np.flatnonzero((np.abs(dM) > 2.5) & (df.M.to_numpy() > 5))
cal_ev = []
for i in cal_steps:
    if cal_ev and i - cal_ev[-1] <= 5:
        continue
    cal_ev.append(i)
follow = []
for i in cal_ev:
    step = df.M.iloc[min(n - 1, i + 5)] - df.M.iloc[max(0, i - 1)]
    if abs(step) < 2.5:
        continue
    fa0 = df.Fa.iloc[max(0, i - 1)]
    win = df.Fa.iloc[i:min(n, i + 30)].to_numpy() - fa0
    same = np.flatnonzero(np.sign(step) * win > 2.0)
    follow.append((t_h[i], step, same[0] if same.size else None, win[-1]))
fol = pd.DataFrame(follow, columns=["t_h", "dM_step", "acid_follow_min", "dFa_after_30min"])
n_f = fol.acid_follow_min.notna().sum()
print(f"\nCalcine step events (|dM|>2.5 t/h): {len(fol)}; acid followed in same direction within 30 min: {n_f} ({n_f/max(1,len(fol))*100:.0f}%)")
print(fol.round(1).to_string(index=False))

# acid/ore ratio spread while running
run = (df.M > 25).to_numpy() & fa_running
ratio = (df.Fa / df.M).to_numpy()[run]
print(f"\nacid/ore ratio (M>25): mean {ratio.mean():.2f}, std {ratio.std():.2f}, p5 {np.percentile(ratio,5):.2f}, p95 {np.percentile(ratio,95):.2f} m3/t")

# ---------------------------------------------------------------- 6. lagged linear model of pH
def lag_filter(x, tau, delay):
    y = np.empty_like(x, dtype=float)
    a = 1.0 / tau
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    out = np.empty_like(y)
    out[:delay] = y[0]
    out[delay:] = y[:-delay] if delay else y
    return out

feat_cols = ["Fa1", "Fa2", "Fsup", "Fmix", "M1", "M2", "M3"]
best = None
for tau in (30, 45, 60, 90):
    for delay in (10, 20, 30):
        X = np.column_stack([lag_filter(df[c].to_numpy(), tau, delay) for c in feat_cols] + [np.ones(n)])
        mask = np.arange(n) > 240
        coef, *_ = np.linalg.lstsq(X[mask], ph[mask], rcond=None)
        pred = X @ coef
        r2 = 1 - np.var(ph[mask] - pred[mask]) / np.var(ph[mask])
        if best is None or r2 > best[0]:
            best = (r2, tau, delay, coef, X)
r2, tau, delay, coef, X = best
print(f"\nLagged linear pH model (1st-order tau={tau} min, delay={delay} min): R2={r2:.3f}")
std_x = X[:, :-1].std(axis=0)
for c, b, s in zip(feat_cols, coef[:-1], std_x):
    print(f"  {c:5s} coef {b:+.4f} pH per unit   | 1-sigma effect {b*s:+.3f} pH")
# contribution to pH variance by group
contrib = {}
Xc = X[:, :-1] - X[:, :-1].mean(axis=0)
for g, cols in {"废酸 Fa1+Fa2": ["Fa1", "Fa2"], "酸上清 Fsup": ["Fsup"], "混合液 Fmix": ["Fmix"],
                "焙砂 M1+M2": ["M1", "M2"], "3#焙砂 M3": ["M3"]}.items():
    ix = [feat_cols.index(c) for c in cols]
    contrib[g] = np.std(Xc[:, ix] @ coef[ix])
print("  1-sigma pH swing contributed by each input group:", {k: round(v, 3) for k, v in contrib.items()})

ep.to_csv(Path(__file__).with_name("excursion_episodes.csv"), index=False, encoding="utf-8-sig")
