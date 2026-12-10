"""Independent re-check of claims in real_dcs_multichannel_diagnosis (other analysis) on the same xlsx."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"E:/postgraduate/data/浸出数据.xlsx")
df = pd.read_excel(SRC)
df.columns = ["pH", "Fsup", "Fa1", "Fa2", "Fmix", "M1", "M2", "M3", "Fa", "M"]
n = len(df)
ph = df.pH.to_numpy()
t_h = np.arange(n) / 60.0
pd.set_option("display.width", 220)

# ---------------------------------------------------------------- 1. median-filter signature
print("=== 1. Long constant-pH plateaus: extremum (median-filter signature) vs monotonic hold ===")
runs, s = [], 0
for k in range(1, n + 1):
    if k == n or ph[k] != ph[s]:
        runs.append((s, k - s))
        s = k
cnt = {"min": 0, "max": 0, "mono": 0}
lens = {"min": [], "max": [], "mono": []}
for s, L in runs:
    if L < 30 or s < 10 or s + L + 10 >= n:
        continue
    before, after, v = ph[s - 10], ph[s + L + 9], ph[s]
    kind = "min" if (before > v and after > v) else "max" if (before < v and after < v) else "mono"
    cnt[kind] += 1
    lens[kind].append(L)
print({k: (cnt[k], round(float(np.mean(lens[k])), 1) if lens[k] else None) for k in cnt})
for c in ["Fsup", "Fa", "M", "Fmix"]:
    x = df[c].to_numpy()
    r, s = [], 0
    for k in range(1, n + 1):
        if k == n or x[k] != x[s]:
            r.append(k - s)
            s = k
    r = np.array(r)
    print(f"  {c:5s}: rows in constant runs >=30: {r[r>=30].sum()/n*100:.0f}%")

# ---------------------------------------------------------------- 2. 10 equal blocks
print("\n=== 2. 10 equal blocks (~13.9 h each, NOT real 8 h shifts) ===")
edges = np.linspace(0, n, 11).astype(int)
rows = []
for b in range(10):
    a, e = edges[b], edges[b + 1]
    p = ph[a:e]
    rows.append({"block": b + 1, "t0_h": t_h[a], "t1_h": t_h[e - 1], "OOB%": np.mean((p < 3) | (p > 3.5)) * 100,
                 "pH_min": p.min(), "pH_max": p.max(), "Fsup_range": np.ptp(df.Fsup.iloc[a:e]),
                 "M_range": np.ptp(df.M.iloc[a:e]), "Fa_moves>2": int((df.Fa.iloc[a:e].diff().abs() > 2).sum())})
print(pd.DataFrame(rows).round(1).to_string(index=False))
# OOB in the 6 h right after block 6 and block 8
for b in (6, 8):
    e = edges[b]
    p = ph[e:e + 360]
    print(f"  6 h after block {b}: OOB {np.mean((p<3)|(p>3.5))*100:.0f}%  pH min {p.min():.2f}")

# ---------------------------------------------------------------- 3. hidden drift: 60 h vs 95 h
print("\n=== 3. Same measured load, different acid demand? (2 h windows) ===")
for c0 in (58, 60, 62, 93, 95):
    w = df.iloc[int(c0 * 60):int(c0 * 60) + 120]
    print(f"  t={c0:3d}-{c0+2}h: pH {w.pH.mean():.2f}±{w.pH.std():.2f}  Fa {w.Fa.mean():6.1f}  M {w.M.mean():5.1f} "
          f"(M1 {w.M1.mean():4.1f} M2 {w.M2.mean():4.1f} M3 {w.M3.mean():4.1f})  Fsup {w.Fsup.mean():5.0f}  Fmix {w.Fmix.mean():5.0f}")

# ---------------------------------------------------------------- 4. Fmix cut & M3 conditional rates
print("\n=== 4. Conditional rates ===")
over, under = ph < 3.0, ph > 3.5
fmix_cut = df.Fmix.to_numpy() < 1
running = df.M.to_numpy() >= 25
print(f"  P(pH<3 | Fmix<1) = {over[fmix_cut].mean()*100:.1f}%  (overall {over.mean()*100:.1f}%)")
print(f"  ... running only (M>=25): P(pH<3 | Fmix<1) = {over[fmix_cut & running].mean()*100:.1f}%  vs Fmix>=1: {over[~fmix_cut & running].mean()*100:.1f}%")
cut_recent = pd.Series(fmix_cut.astype(float)).rolling(90, min_periods=1).max().to_numpy() > 0
print(f"  running, Fmix cut within past 90 min: P(pH<3) = {over[cut_recent & running].mean()*100:.1f}%  vs not: {over[~cut_recent & running].mean()*100:.1f}%")
m3on = df.M3.to_numpy() > 0.5
print(f"  P(M3>0.5 | pH>3.5) = {m3on[under].mean()*100:.1f}%  (base rate P(M3>0.5) = {m3on.mean()*100:.1f}%)")
print(f"  P(pH>3.5 | M3>0.5) = {under[m3on].mean()*100:.1f}%  vs M3=0: {under[~m3on].mean()*100:.1f}%")

# ---------------------------------------------------------------- 5. lag spectrum: marginal vs joint
print("\n=== 5. Lag spectrum on 30-min differences ===")
d = df.diff(30)
lags = list(range(-60, 181, 15))
cols = ["Fsup", "Fa1", "Fa2", "M1", "M2", "M3", "Fmix"]
print("  marginal corr(dpH(t), dX(t-lag)):")
print("  lag  " + " ".join(f"{c:>6s}" for c in cols))
for L in lags:
    print(f"  {L:+4d} " + " ".join(f"{d.pH.corr(d[c].shift(L)):+6.2f}" for c in cols))
# joint distributed-lag regression (inputs only, lags 0..180 step 15), standardized
Ls = list(range(0, 181, 15))
X = np.column_stack([d[c].shift(L).to_numpy() for c in cols for L in Ls])
y = d.pH.to_numpy()
ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y) & running
Xs = (X[ok] - X[ok].mean(0)) / X[ok].std(0)
ys = (y[ok] - y[ok].mean()) / y[ok].std()
coef, *_ = np.linalg.lstsq(np.column_stack([Xs, np.ones(len(ys))]), ys, rcond=None)
coef = coef[:-1].reshape(len(cols), len(Ls))
r2 = 1 - np.var(ys - np.column_stack([Xs]) @ coef.reshape(-1)) / np.var(ys)
print(f"\n  joint distributed-lag model (running rows, R2={r2:.2f}); standardized coefs:")
print("  lag  " + " ".join(f"{c:>6s}" for c in cols))
for j, L in enumerate(Ls):
    print(f"  {L:+4d} " + " ".join(f"{coef[i, j]:+6.2f}" for i in range(len(cols))))
# step response (cumulative) sign and time to half of final, per input
print("\n  cumulative response (sum of coefs) and lag reaching 50% of it:")
for i, c in enumerate(cols):
    cs = np.cumsum(coef[i])
    tot = cs[-1]
    half = next((Ls[j] for j in range(len(Ls)) if abs(cs[j]) >= 0.5 * abs(tot)), None)
    print(f"  {c:5s} total {tot:+.2f}  t50 ~ {half} min")

# ---------------------------------------------------------------- 6. Ep14 (97-103 h) valve moves
print("\n=== 6. 96-104 h valve moves ===")
for h in range(96, 105):
    r = df.iloc[h * 60]
    print(f"  t={h}h pH {r.pH:.2f}  Fa1 {r.Fa1:6.1f}  Fa2 {r.Fa2:5.1f}  Fa {r.Fa:6.1f}  Fsup {r.Fsup:5.0f}  Fmix {r.Fmix:5.0f}")
