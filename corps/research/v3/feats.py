"""Row-level features (all use rows <= j of the same bond; consumers shift by one row)."""
import os, numpy as np
from numba import njit, prange
NAMES = ["trend", "vol90", "n90", "r20", "r60", "r120", "r250", "dcs20", "dcs60", "dcs120", "ba60", "dv60", "dd250", "age"]

@njit(parallel=True, cache=True)
def bond_feats(off, day, mid, bid, ask, cs, dv):
    n = len(day); F = np.full((n, 14), np.nan, np.float32)
    for b in prange(len(off) - 1):
        a, z = off[b], off[b + 1]
        p60 = p90 = a
        for j in range(a, z):
            d = day[j]
            while day[p60] < d - 60: p60 += 1
            while day[p90] < d - 90: p90 += 1
            m = mid[j]
            if j - p60 >= 5:
                F[j, 0] = m / np.median(mid[p60:j]) - 1
            k = j - p90 + 1; F[j, 2] = k
            if k >= 5:
                s = 0.0; s2 = 0.0
                for i in range(p90, j + 1): s += mid[i]
                mu = s / k
                for i in range(p90, j + 1): s2 += (mid[i] - mu) ** 2
                F[j, 1] = np.sqrt(s2 / k) / mu
            for c, h in ((3, 20), (4, 60), (5, 120), (6, 250)):
                q = np.searchsorted(day[a:j + 1], d - h, side="right") - 1
                if q >= 0 and d - h - day[a + q] <= 30:
                    F[j, c] = m / mid[a + q] - 1
                    if c < 6: F[j, c + 4] = cs[j] - cs[a + q]
            s = 0.0; k = 0; v = 0.0
            for i in range(p60, j + 1):
                if np.isfinite(ask[i]) and np.isfinite(bid[i]): s += ask[i] - bid[i]; k += 1
                if np.isfinite(dv[i]): v += dv[i]
            if k >= 3: F[j, 10] = s / k
            F[j, 11] = v / (j - p60 + 1)
            q = a + np.searchsorted(day[a:j + 1], d - 250)
            F[j, 12] = m / mid[q:j + 1].max() - 1
            F[j, 13] = (d - day[a]) / 365.25
    return F

def load(fn):
    z = np.load(f"{os.environ['V3_CACHE']}/{fn}", allow_pickle=True); return {k: z[k] for k in z.files}

if __name__ == "__main__":
    import sys, time
    fn = sys.argv[1]; P = load(fn); t = time.time()
    F = bond_feats(P["off"], P["day"], P["mid"], P["bid"], P["ask"], P["cs"], P["dv"])
    np.save(f"{os.environ['V3_CACHE']}/feat_{fn[:-4]}.npy", F); print(time.time() - t, "s", F.shape)
    if fn.startswith("research"):
        for i, k in enumerate(NAMES): print(k, np.nanpercentile(F[::50, i], [5, 50, 95]).round(4), "nan", np.isnan(F[::50, i]).mean().round(3))
        print("cs", np.nanpercentile(P["cs"][::50], [5, 50, 95]), "ytm", np.nanpercentile(P["ytm"][::50], [5, 50, 95]), "dv", np.nanpercentile(P["dv"][::50], [5, 50, 95]), "amt", np.nanpercentile(P["amt"][::50], [5, 50, 95]))
