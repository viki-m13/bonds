"""Walk-forward expected net return (ask->bid, 180d) in cross-sectional units. Trained each January on labels fully realised before then."""
import os, numpy as np, pandas as pd, lightgbm as lgb, sys, time
from numba import njit, prange
from sim import *; from feats import load, NAMES; from feats2 import N2, label
FE = ["ytm", "cs", "edge", "vol90", "dv60", "ba60", "dur", "px", "cpn", "age", "amt", "val", "r5", "r20", "trend", "r60", "r250", "dd250", "dcs20", "dcs60", "sibgap", "sib60", "ind5", "ind21", "ind126", "bind60", "n90"]
def frame(B, F, G):
    """Entry rows i (tradable today) with features from row i-1, ranked within day over the wide universe."""
    P = B.P; i = np.flatnonzero(B.ok); j = B.prev[i]; c = P["cpn"][B.bor[j]]
    u = (F[j, 2] >= 9) & (F[j, 11] >= .1) & (P["mat"][j] >= 2) & (P["mat"][j] <= 12) & (P["cs"][j] >= .01) & (P["cs"][j] <= .2) & (P["mid"][j] >= 60) & (P["mid"][j] <= 115); i, j, c = i[u], j[u], c[u]
    X = {k: F[j, n] for n, k in enumerate(NAMES)} | {k: G[j, n] for n, k in enumerate(N2)}
    X |= dict(cs=P["cs"][j], dur=P["dur"][j], px=P["mid"][j], amt=P["amt"][j], cpn=c, edge=(P["mid"][j] - P["ask"][i]) / P["mid"][j]); X["ytm"] = (c + (100 - X["px"]) / np.maximum(P["mat"][j], 1)) / X["px"]
    d = P["day"][i]; o = np.argsort(d, kind="stable"); i, d = i[o], d[o]; R = np.empty((len(i), len(FE)), np.float32)
    st = np.r_[0, np.flatnonzero(np.diff(d)) + 1, len(d)]
    for n, k in enumerate(FE): R[:, n] = _rank(X[k][o].astype(np.float32), st)
    return i, d, R, X["vol90"][o], X["dur"][o]
@njit(parallel=True, cache=True)
def _rank(x, st):
    out = np.full(len(x), 0.0, np.float32)
    for g in prange(len(st) - 1):
        a, z = st[g], st[g + 1]; v = x[a:z]; ok = np.flatnonzero(np.isfinite(v)); m = len(ok)
        if m < 2: continue
        s = np.argsort(v[ok])
        for r in range(m): out[a + ok[s[r]]] = (r + .5) / m - .5
    return out
def target(B, i, d, H):
    P = B.P; y = label(P["off"], P["day"], P["ask"], P["bid"], P["mid"], P["cpn"], H, int(P["day"].max()))[i]
    y = np.clip(y, -.5, .5); w = d // 14; s = pd.Series(y).groupby(w); return (y - s.transform("mean").to_numpy()), y
def walk(i, d, R, ty, H, y0=2005, y1=2025, seed=0):
    ridge = np.full(len(i), np.nan); gbm = np.full(len(i), np.nan); rng = np.random.default_rng(seed); sub = rng.random(len(i)) < .35; C = {}
    for y in range(y0, y1 + 1):
        a, b = D(f"{y}-01-01"), D(f"{y+1}-01-01"); tr = np.flatnonzero((d < a - H - 45) & np.isfinite(ty) & sub); te = np.flatnonzero((d >= a) & (d < b))
        if not len(te): continue
        A, t = R[tr], ty[tr]; co = np.linalg.solve(A.T @ A + np.eye(A.shape[1]) * len(tr) * .002, A.T @ t); ridge[te] = R[te] @ co; C[y] = co
        m = lgb.train(dict(objective="huber", alpha=.1, learning_rate=.05, num_leaves=31, min_data_in_leaf=3000, feature_fraction=.5, bagging_fraction=.5, bagging_freq=1, lambda_l2=50, verbose=-1, num_threads=4, seed=1), lgb.Dataset(A, t), 150)
        gbm[te] = m.predict(R[te], num_threads=4)
    return ridge, gbm, C
if __name__ == "__main__":
    c = os.environ["V3_CACHE"]; tag = sys.argv[1]; H = 180; P = load(tag + ".npz"); F = np.load(f"{c}/feat_{tag}.npy"); G = np.load(f"{c}/feat2_{tag}.npy"); B = Book(P, F); t = time.time()
    i, d, R, vol, dur = frame(B, F, G); ty, y = target(B, i, d, H); print(len(i), "rows", round(time.time() - t), "s", flush=True)
    ri, gb, C = walk(i, d, R, ty, H); np.savez(f"{c}/pred_{tag}.npz", i=i, d=d, ridge=ri, gbm=gb, vol=vol, dur=dur, edge=R[:, FE.index("edge")]); print("trained", round(time.time() - t), "s")
    m = np.isfinite(ty) & np.isfinite(ri) & (d <= IS[1] - H - 45)      # IS diagnostics only
    for nm, p in (("ridge", ri), ("gbm", gb)):
        q = pd.DataFrame({"w": d[m] // 30, "p": p[m], "y": ty[m] * 100}); q["b"] = q.groupby("w").p.rank(pct=True).mul(10).clip(upper=9.99).astype(int); print(nm, "IS 180d net return vs average, by predicted decile:", q.groupby("b").y.mean().round(2).tolist())
    print("ridge 2015 coefs", sorted(zip(FE, (C[2015] * 100).round(2).tolist()), key=lambda x: -abs(x[1]))[:14])
