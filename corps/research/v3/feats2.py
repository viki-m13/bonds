"""Second feature block: cross-sectional fair value, issuer siblings, industry equity momentum. Known after row j."""
import os, io, zipfile, numpy as np, pandas as pd
from numba import njit, prange
N2 = ["val", "sib20", "sib60", "sibgap", "ind5", "ind21", "ind126", "bind60", "mkt21", "r5"]

@njit(cache=True)
def _value(dptr, drow, cs, dur, vol, cpn, mat, amt, out, univ):
    """Residual of log(cs) on [1, log dur, log vol, cpn, log amt] using today's universe rows (needs >=100)."""
    for k in range(len(dptr) - 1):
        r = drow[dptr[k]:dptr[k + 1]]; r = r[univ[r]]
        if len(r) < 100: continue
        X = np.ones((len(r), 5)); y = np.log(cs[r]).astype(np.float64)
        X[:, 1] = np.log(np.maximum(dur[r], .2)); X[:, 2] = np.log(np.maximum(vol[r], .002)); X[:, 3] = cpn[r]; X[:, 4] = np.log(np.maximum(amt[r], 1000.0))
        A = X.T @ X + np.eye(5) * 1e-6; b = np.linalg.solve(A, X.T @ y); e = y - X @ b
        for i in range(len(r)): out[r[i]] = e[i]

@njit(parallel=True, cache=True)
def _sib(isp, isb, off, day, r20, r60, out):
    for q in prange(len(isp) - 1):
        bs = isb[isp[q]:isp[q + 1]]
        if len(bs) < 2: continue
        bs = bs[:60]
        for b in bs:
            ptr = np.array([off[c] for c in bs])
            for j in range(off[b], off[b + 1]):
                s2 = 0.0; s6 = 0.0; n = 0; n6 = 0
                for u in range(len(bs)):
                    c = bs[u]
                    if c == b: continue
                    while ptr[u] < off[c + 1] and day[ptr[u]] <= day[j]: ptr[u] += 1
                    i = ptr[u] - 1
                    if i >= off[c] and day[j] - day[i] <= 10:
                        if np.isfinite(r20[i]): s2 += r20[i]; n += 1
                        if np.isfinite(r60[i]): s6 += r60[i]; n6 += 1
                if n: out[j, 1] = s2 / n
                if n6: out[j, 2] = s6 / n6

@njit(parallel=True, cache=True)
def _r5(off, day, mid, out):
    for b in prange(len(off) - 1):
        a, z = off[b], off[b + 1]
        for j in range(a, z):
            q = np.searchsorted(day[a:j + 1], day[j] - 5, side="right") - 1
            if q >= 0 and day[j] - 5 - day[a + q] <= 15: out[j, 9] = mid[j] / mid[a + q] - 1

def french(path, days):
    t = zipfile.ZipFile(path); t = t.read(t.namelist()[0]).decode().splitlines(); i = [k for k, l in enumerate(t) if "Average Value Weighted Returns -- Daily" in l][0]
    j = [k for k, l in enumerate(t) if "Average Equal Weighted Returns -- Daily" in l][0]
    d = pd.read_csv(io.StringIO("\n".join(t[i + 1:j]))); d.columns = ["d"] + list(d.columns[1:]); d = d.dropna()
    x = d.iloc[:, 1:].astype(float).to_numpy(); x[x < -90] = 0
    dd = pd.to_datetime(d["d"].astype(str).str.strip().str[:8]).values.astype("datetime64[D]").astype(int); L = np.log1p(x / 100).cumsum(0)
    out = {}
    for h, n in ((5, 5), (21, 21), (126, 126)):
        r = np.full_like(L, np.nan); r[n:] = L[n:] - L[:-n]
        ix = np.searchsorted(dd, days, side="right") - 1         # closes through day t; consumer trades next print
        out[h] = r[ix]
    return out

def build(B, F, path):
    P = B.P; n = len(P["day"]); O = np.full((n, len(N2)), np.nan, np.float32); c = P["cpn"][B.bor]
    univ = (P["cs"] > .002) & (P["cs"] < .5) & (P["mat"] > 1.2) & np.isfinite(F[:, 1]) & np.isfinite(P["dur"]) & (F[:, 2] >= 9); v = np.full(n, np.nan, np.float32)
    _value(B.dptr, B.drow, P["cs"], P["dur"], F[:, 1], c, P["mat"], P["amt"], v, univ); O[:, 0] = v
    o = np.argsort(B.iss, kind="stable"); isp = np.r_[np.searchsorted(B.iss[o], np.arange(B.iss.max() + 1)), len(o)]
    _sib(isp, o, P["off"], P["day"], F[:, 3], F[:, 4], O); O[:, 3] = O[:, 1] - F[:, 3]; _r5(P["off"], P["day"], P["mid"], O)
    fr = french(path, B.days); k = P["day"] - B.dbase; i30 = P["ff30"][B.bor].astype(int)
    good = (i30 >= 1) & (i30 <= 30); mk = {h: fr[h].mean(1) for h in fr}
    for col, h in ((4, 5), (5, 21), (6, 126)): O[:, col] = np.where(good, fr[h][k, np.clip(i30 - 1, 0, 29)] - mk[h][k], 0)
    O[:, 8] = mk[21][k]
    # industry bond momentum: mean r60 of liquid bonds in same FF30 over the last ~5 days
    m = np.isfinite(F[:, 4]) & (F[:, 2] >= 9); key = k[m] * 31 + i30[m]; sz = len(B.days) * 31
    s = np.bincount(key, F[m, 4], sz).reshape(-1, 31); ct = np.bincount(key, minlength=sz).reshape(-1, 31)
    s = pd.DataFrame(s).rolling(7, min_periods=1).sum().to_numpy() / np.maximum(pd.DataFrame(ct).rolling(7, min_periods=1).sum().to_numpy(), 1); O[:, 7] = s[k, np.clip(i30, 0, 30)]
    return O

@njit(parallel=True, cache=True)
def label(off, day, ask, bid, mid, cpn, H, end):
    """Net ask->bid total return over ~H days (1/8pt each side); vanished bonds at last bid; nan if panel ends first."""
    n = len(day); y = np.full(n, np.nan, np.float32)
    for b in prange(len(off) - 1):
        a, z = off[b], off[b + 1]
        for i in range(a, z):
            if not np.isfinite(ask[i]) or day[i] + H + 45 > end: continue
            j = i + np.searchsorted(day[i:z], day[i] + H)
            while j < z and not np.isfinite(bid[j]) and day[j] <= day[i] + H + 45: j += 1
            if j >= z or not np.isfinite(bid[j]):
                j = min(j, z - 1)
                while j > i and not np.isfinite(bid[j]): j -= 1
                if j == i: continue
            px = bid[j]
            if px < 80 and z - 1 == j and day[j] < day[i] + H: px = min(px, 40.0)
            y[i] = (px - .125 + cpn[b] * (day[j] - day[i]) / 365) / (ask[i] + .125) - 1
    return y

if __name__ == "__main__":
    import sys, time; from sim import *; from feats import load
    fn = sys.argv[1]; P = load(fn); C = os.environ["V3_CACHE"]; F = np.load(f"{C}/feat_{fn[:-4]}.npy"); B = Book(P, F); t = time.time()
    O = build(B, F, C + "/../ff30.zip"); np.save(f"{C}/feat2_{fn[:-4]}.npy", O); print("built", round(time.time() - t), "s", dict(zip(N2, np.nanpercentile(O[::50], 90, axis=0).round(3))))
