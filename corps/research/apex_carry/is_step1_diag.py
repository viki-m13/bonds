"""IS-ONLY (2003-01-01 .. 2015-12-31) feature precomputation & empirical return anatomy.
HARD FIREWALL: Reads ONLY is_bonds.pkl and truncates all FRED/ETF series to <= 2015-12-31.
"""
import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

t0 = time.time()
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "corps" / "research"))
import engine2 as e2

CACHE_DIR = Path(os.environ.get("APEX_CACHE_DIR", "/tmp/corps_cache"))
IS_LO = e2.D("2003-01-01")
IS_MID = e2.D("2010-01-01")
IS_HI = e2.D("2015-12-31")

with open(CACHE_DIR / "is_bonds.pkl", "rb") as f:
    bonds = pickle.load(f)

assert max(int(b["day"][-1]) for b in bonds.values()) <= IS_HI, "OOS leak!"
print(f"Loaded IS-firewalled bonds: {len(bonds):,} ({time.time()-t0:.1f}s)", flush=True)


# 1. Check ETF benchmarks in IS (2003-2015, 2003-2009, 2010-2015)
def etf_stats(ticker, lo, hi):
    p = REPO / "corps" / "data" / "etf" / f"{ticker}.csv.gz"
    if p.exists():
        df = pd.read_csv(p)
        d = pd.to_datetime(df["date"]).values.astype("datetime64[D]").astype(np.int64)
        v = pd.to_numeric(df["adjclose"], errors="coerce").to_numpy(float)
    else:
        df = pd.read_csv(REPO / "data" / "etfs" / f"{ticker}.csv")
        d = pd.to_datetime(df["Date"]).values.astype("datetime64[D]").astype(np.int64)
        v = pd.to_numeric(df["Close"], errors="coerce").to_numpy(float)
    ok = np.isfinite(v) & (d >= lo) & (d <= hi)
    d, v = d[ok], v[ok]
    if len(d) < 30:
        return None
    days = np.arange(int(d[0]), int(d[-1]) + 1)
    s = pd.Series(np.nan, index=days)
    s.loc[d] = v
    nav = s.ffill().to_numpy()
    nav = nav / nav[0]
    daily = np.concatenate([[0.0], nav[1:] / nav[:-1] - 1.0])
    return e2.perf_stats(days, nav, daily)


print("\n=== PASSIVE BENCHMARKS (IS ONLY <= 2015-12-31) ===")
for tk in ["LQD", "HYG", "AGG", "TLT", "IEF", "SHY", "VCSH", "VCIT", "JNK"]:
    for lbl, lo, hi in [("IS_FULL(03-15)", IS_LO, IS_HI), ("IS1(03-09)", IS_LO, IS_MID - 1), ("IS2(10-15)", IS_MID, IS_HI)]:
        ps = etf_stats(tk, lo, hi)
        if ps:
            print(f"  {tk:5s} {lbl:15s}: cagr={ps['cagr']*100:+6.2f}%  sh_m={ps['sharpe_m']:5.2f}  sh_a={ps['sharpe_a'] or 0:5.2f}  dd={ps['maxdd']*100:6.1f}%  yrs={ps['years']}")

# 2. Sample empirical anatomy of 6m / 12m realized ask->bid returns on IS
# Strictly causal features on day_prev (row i-1 before entry day row i where s_px[i] exists):
rng = np.random.default_rng(42)
rows = []
keys = list(bonds.keys())
rng.shuffle(keys)

for six in keys[:8000]:
    b = bonds[six]
    day = b["day"]
    mid = b["mid"].astype(np.float64)
    spx = b["s_px"].astype(np.float64)
    ppx = b["p_px"].astype(np.float64)
    ytw = b["ytw"].astype(np.float64)
    cs = b["cs"].astype(np.float64)
    matf = b["matf"].astype(np.float64)
    dv = b["dv"].astype(np.float64)
    cpn = b["cpn_true"]
    amt = b["amt_out"]
    n = len(day)
    if n < 30:
        continue

    ba_day = np.where(np.isfinite(spx) & np.isfinite(ppx), spx - ppx, np.nan)
    idx_dt = pd.to_datetime(day, unit="D")
    s_mid = pd.Series(mid, index=idx_dt)
    med20 = s_mid.rolling("20D", min_periods=3).median().to_numpy()
    med60 = s_mid.rolling("60D", min_periods=5).median().to_numpy()
    med120 = s_mid.rolling("120D", min_periods=8).median().to_numpy()
    vol90 = s_mid.rolling("90D", min_periods=8).std().to_numpy() / np.maximum(med60, 1.0)
    ba60 = pd.Series(ba_day, index=idx_dt).rolling("60D", min_periods=3).median().to_numpy()
    cs_med60 = pd.Series(cs, index=idx_dt).rolling("60D", min_periods=5).median().to_numpy()
    dv60 = pd.Series(np.nan_to_num(dv, nan=0.0), index=idx_dt).rolling("60D", min_periods=5).mean().to_numpy()
    n90 = np.searchsorted(day, day) - np.searchsorted(day, day - 90)

    pm = np.isfinite(ppx)
    p_day = day[pm]; p_val = ppx[pm]
    if len(p_day) < 5:
        continue

    cand_i = np.flatnonzero(np.isfinite(spx) & (day >= IS_LO) & (day <= e2.D("2014-12-31")))
    if not len(cand_i):
        continue
    pick_i = rng.choice(cand_i, size=min(8, len(cand_i)), replace=False)
    for i in pick_i:
        if i < 10:
            continue
        ip = i - 1
        if day[i] - day[ip] > 14 or n90[i] < 8:
            continue
        if not (np.isfinite(mid[ip]) and np.isfinite(ytw[ip]) and np.isfinite(cs[ip]) and np.isfinite(matf[ip]) and np.isfinite(med60[ip])):
            continue
        ed = int(day[i])
        ep = float(spx[i]) + 0.125
        k = np.searchsorted(p_day, ed + 365, side="left")
        if k < len(p_day) and p_day[k] <= ed + 455:
            xd, xp, kind = int(p_day[k]), float(p_val[k]) - 0.125, "normal"
        else:
            k2 = np.searchsorted(p_day, ed + 455, side="right") - 1
            if k2 >= 0 and p_day[k2] > ed:
                last_d = int(day[-1])
                xp_raw = float(p_val[k2])
                if last_d >= ed + 455 or last_d >= IS_HI - 5:
                    xd, xp, kind = ed + 455, xp_raw - 0.125, "stale"
                elif b["last_mat"] <= 1.1:
                    xd, xp, kind = int(p_day[k2]), xp_raw - 0.125, "gone_mat"
                elif xp_raw >= 95:
                    xd, xp, kind = int(p_day[k2]), xp_raw - 0.125, "gone_par"
                else:
                    xd, xp, kind = int(p_day[k2]), min(xp_raw, 40.0) - 0.125, "gone_low"
            else:
                last_d = int(day[-1])
                last_m = float(mid[-1])
                if b["last_mat"] <= 1.1:
                    xd, xp, kind = last_d, last_m - 0.125, "gone_mat"
                elif last_m >= 95:
                    xd, xp, kind = last_d, last_m - 0.125, "gone_par"
                else:
                    xd, xp, kind = last_d, min(last_m, 40.0) - 0.125, "gone_low"
        xp = max(xp, 0.01)
        z = np.searchsorted(day, xd, side="right")
        seg = mid[i:z]
        br = np.flatnonzero(np.isfinite(seg) & (seg < 40.0))
        cstop = int(day[i + br[0]]) if len(br) else 10**9
        acc_days = max(min(xd, cstop) - ed, 0)
        tot_ret = (xp - ep + cpn / 365.0 * acc_days) / ep
        ann_ret = tot_ret * (365.0 / max(xd - ed, 30))
        rows.append({
            "ed": ed,
            "yr": int(str(np.datetime64(ed, "D"))[:4]),
            "ep": ep,
            "ask_prem": float(spx[i] - mid[ip]),
            "mid_prev": float(mid[ip]),
            "ytw": float(ytw[ip]),
            "cs": float(cs[ip]),
            "matf": float(matf[ip]),
            "cpn": cpn,
            "amt": amt,
            "ba60": float(ba60[ip]) if np.isfinite(ba60[ip]) else np.nan,
            "vol90": float(vol90[ip]) if np.isfinite(vol90[ip]) else np.nan,
            "tr60": float((mid[ip] - med60[ip]) / med60[ip]),
            "tr120": float((mid[ip] - med120[ip]) / med120[ip]) if np.isfinite(med120[ip]) else np.nan,
            "cs_chg60": float(cs[ip] - cs_med60[ip]) if np.isfinite(cs_med60[ip]) else np.nan,
            "dv60": float(dv60[ip]),
            "n90": int(n90[i]),
            "tot_ret": tot_ret,
            "ann_ret": ann_ret,
            "kind": kind,
        })

df = pd.DataFrame(rows)
print(f"\nSampled {len(df):,} honest 1y ask->bid trades in IS ({time.time()-t0:.1f}s)")
print("Exit kinds:", df["kind"].value_counts(normalize=True).round(4).to_dict())

df_q = df[df["ask_prem"] <= 0.50].copy()
print(f"After quote-ceiling (s_px <= mid_prev + 0.50): {len(df_q):,} trades, mean 1y ret = {df_q['tot_ret'].mean()*100:+.2f}% (vs {df['tot_ret'].mean()*100:+.2f}% unfiltered!)")

for col, bins in [
    ("cs", [0, 0.01, 0.02, 0.035, 0.06, 0.10, 0.20, 1.0]),
    ("matf", [1, 2.5, 5, 8, 12, 30, 100]),
    ("mid_prev", [0, 60, 80, 92, 99, 104, 112, 200]),
    ("tr60", [-1.0, -0.05, -0.015, 0.0, 0.015, 0.04, 1.0]),
    ("ba60", [0.0, 0.35, 0.75, 1.25, 2.5, 20.0]),
    ("vol90", [0.0, 0.01, 0.02, 0.04, 0.08, 1.0]),
    ("amt", [0, 150000, 350000, 750000, 1e9]),
]:
    g = df_q.groupby(pd.cut(df_q[col], bins), observed=True)["tot_ret"].agg(["count", "mean", "std", lambda x: (x > 0).mean()])
    g.columns = ["n", "mean", "std", "win"]
    g["ir"] = g["mean"] / g["std"]
    print(f"\n--- 1y Honest Return by {col} (IS 2003-2014) ---")
    print(g.to_string())
