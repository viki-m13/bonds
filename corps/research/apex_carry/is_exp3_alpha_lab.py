"""IS Experiment 3: Deep Alpha Discovery Lab on IS ONLY (2003-2015).
Tests net-of-cost realized returns and full $10M live-faithful cash-ledger portfolios across:
  A. Intra-Issuer Sibling Divergence (`itr60 - t20`, `cp - ics`, `dc60 - idc60`)
  B. Stabilized Institutional Dislocation (`-t20` / `-t60` with `imin_px >= 80` and macro non-widening)
  C. Discount Pull-to-Par + Risk-Adjusted Net Carry
  D. Macro Rate & Credit Index Lead-Lag Catch-Up (`r_macro_20d - t20`, using 2-day lagged FRED DGS & OAS!)
  E. Holding horizon x Signal interaction (`60d, 90d, 135d, 180d, 270d, 365d`).
"""
import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CACHE_DIR = Path(os.environ.get("APEX_CACHE_DIR", "/tmp/corps_cache"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "corps" / "research"))
import engine2 as e2
import is_live_engine as ile

IS_LO = e2.D("2003-01-01")
IS_MID = e2.D("2009-12-31")
IS2_LO = e2.D("2010-01-01")
IS_HI = e2.D("2015-12-31")

with open(CACHE_DIR / "is_bonds.pkl", "rb") as f:
    bonds = pickle.load(f)
with open(CACHE_DIR / "is_events_v2.pkl", "rb") as f:
    ev = pickle.load(f)

# Extend macro table with 20-day changes (strictly 2-day lagged, IS-only source!)
macro = ile.build_macro_grid(IS_LO, IS_HI, lag_days=2, max_source_day=IS_HI)
for k in ["dgs2", "dgs5", "dgs10", "bbb", "hy", "ig"]:
    s = pd.Series(macro[k])
    macro[f"{k}_c20"] = (macro[k] - s.shift(20).bfill().to_numpy()) / 100.0   # in decimal yield!
    macro[f"{k}_c60"] = (macro[k] - s.shift(60).bfill().to_numpy()) / 100.0

six_list = ev["six_list"]
u_days = ev["u_days"]
d_starts = ev["day_starts"]
d_ends = ev["day_ends"]
bid_arr = ev["bid"]
F = ev["F"]
# COLS:
# 0:ep, 1:dv_ed, 2:mp, 3:yp, 4:cp, 5:mfp, 6:agep, 7:cpn, 8:amt,
# 9:v90, 10:rv90, 11:t20, 12:t60, 13:t120, 14:dc60, 15:ba, 16:n90, 17:dv60,
# 18:imin_px, 19:itr60, 20:idc60, 21:ics, 22:iobs


def sub_stats(days, nav, lo, hi):
    m = (days >= lo) & (days <= hi)
    nv = nav[m] / nav[m][0]
    dl = np.concatenate([[0.0], nv[1:] / nv[:-1] - 1.0])
    return e2.perf_stats(days[m], nv, dl)


# Part 1: Sample 60,000 institutional liquid IS candidate events (2003-2014) and measure
# TRUE net-of-cost ask->bid return at 60d, 120d, 240d, 365d to see which exact features have highest net alpha per day!
print("=== PART 1: EMPIRICAL NET ASK->BID RETURN ANATOMY BY MECHANISM & HORIZON (IS 2003-2014) ===", flush=True)
rng = np.random.default_rng(123)
idx_map = macro["idx_map"]

samp_feats = []
samp_rets = {60: [], 120: [], 240: [], 365: []}
max_ed_part1 = e2.D("2014-12-31")

step_d = 3  # every 3rd trading day
for di in range(0, len(u_days), step_d):
    ed_i = int(u_days[di])
    if ed_i > max_ed_part1:
        break
    mi = idx_map.get(ed_i)
    if mi is None:
        continue
    s, e = int(d_starts[di]), int(d_ends[di])
    sub = F[s:e]
    # Liquid institutional filter (`dv_ed >= 0.25M`, `amt >= 200k`, `mfp >= 2.0`, `mp in [65, 112]`, `ba <= 1.0`)
    ok = (
        (sub[:, 1] >= 0.25)
        & (sub[:, 8] >= 200_000.0)
        & (sub[:, 16] >= 12.0)
        & (sub[:, 5] >= 2.0) & (sub[:, 5] <= 20.0)
        & (sub[:, 2] >= 65.0) & (sub[:, 2] <= 112.0)
        & (sub[:, 15] <= 1.00)
    )
    cand = np.flatnonzero(ok)
    if len(cand) == 0:
        continue
    if len(cand) > 45:
        cand = rng.choice(cand, size=45, replace=False)

    # Macro 20d rate + credit change
    dy5_20 = macro["dgs5_c20"][mi]
    dy10_20 = macro["dgs10_c20"][mi]
    dbbb_20 = macro["bbb_c20"][mi]
    dhy_20 = macro["hy_c20"][mi]
    hy_lvl = macro["hy"][mi]
    hy_r60 = macro["hy_ratio60"][mi]
    hy_ma20 = macro["hy_ma20"][mi]

    b_sub = bid_arr[s:e]
    for ci in cand:
        six = six_list[int(b_sub[ci])]
        b = bonds[six]
        ep_raw = float(sub[ci, 0])
        dv_ed = float(sub[ci, 1])
        ba_est = float(sub[ci, 15])
        mfp = float(sub[ci, 5])
        cp = float(sub[ci, 4])

        # Effective duration proxy: ~ 0.80 * min(mfp, 12)
        dur_p = 0.78 * min(mfp, 12.0)
        dy_tsy = dy5_20 if mfp <= 7.0 else dy10_20
        doas_idx = dbbb_20 if cp <= 0.030 else (0.5 * dbbb_20 + 0.5 * dhy_20)
        r_macro20 = -dur_p * (dy_tsy + doas_idx)

        # Evaluate actual realized net return (`$100k` ticket, h=0.125, impact=0.35, central) at 4 horizons
        ok_h = True
        r_dict = {}
        for h_days in (60, 120, 240, 365):
            pos = ile.resolve_position_lifecycle(
                b, ed_i, ep_raw, ba_est, 100_000.0, dv_ed, IS_HI, np.empty(0, np.int32),
                {"h": 0.125, "impact": 0.35, "max_part": 0.20, "min_hold": h_days, "max_hold": h_days, "mode": "central"},
            )
            hold_actual = max(pos["xd"] - ed_i, h_days)
            # Annualized excess return over RF=1.5% avg in IS
            r_ann = (1.0 + max(pos["ret"], -0.95)) ** (365.0 / hold_actual) - 1.0
            r_dict[h_days] = (pos["ret"], r_ann)

        samp_feats.append((
            ed_i,
            float(sub[ci, 0]),   # 1: ep
            float(sub[ci, 2]),   # 2: mp
            float(sub[ci, 3]),   # 3: yp
            float(sub[ci, 4]),   # 4: cp
            mfp,                 # 5: mfp
            float(sub[ci, 7]),   # 6: cpn
            float(sub[ci, 9]),   # 7: v90
            float(sub[ci, 11]),  # 8: t20
            float(sub[ci, 12]),  # 9: t60
            float(sub[ci, 13]),  # 10: t120
            float(sub[ci, 14]),  # 11: dc60
            ba_est,              # 12: ba
            float(sub[ci, 18]),  # 13: imin_px
            float(sub[ci, 19]),  # 14: itr60
            float(sub[ci, 20]),  # 15: idc60
            float(sub[ci, 21]),  # 16: ics
            float(sub[ci, 22]),  # 17: iobs
            r_macro20,           # 18: r_macro20
            hy_lvl,              # 19: hy_lvl
            hy_r60,              # 20: hy_r60
            float(hy_lvl <= hy_ma20),  # 21: hy_narrowing
        ))
        for h_days in (60, 120, 240, 365):
            samp_rets[h_days].append(r_dict[h_days])

X = np.array(samp_feats, dtype=np.float64)
print(f"Sampled {len(X):,} live-priced institutional IS trades.", flush=True)

ep_x = X[:, 1]; mp_x = X[:, 2]; yp_x = X[:, 3]; cp_x = X[:, 4]; mfp_x = X[:, 5]
cpn_x = X[:, 6]; v90_x = X[:, 7]; t20_x = X[:, 8]; t60_x = X[:, 9]; t120_x = X[:, 10]
dc60_x = X[:, 11]; ba_x = X[:, 12]; imin_x = X[:, 13]; itr60_x = X[:, 14]
idc60_x = X[:, 15]; ics_x = X[:, 16]; iobs_x = X[:, 17]; rmac20_x = X[:, 18]
hy_x = X[:, 19]; hyr_x = X[:, 20]; hynar_x = X[:, 21]

# Construct candidate alpha signals on healthy non-distressed rows (`imin >= 75`)
healthy = (imin_x >= 75.0) & (hyr_x <= 1.15)
signals = {
    "S1_net_ytw": yp_x - (ba_x + 0.35) / mp_x,
    "S2_cs_over_vol": (cp_x - (ba_x + 0.35) / mp_x) / (v90_x + 0.002 * mfp_x),
    "S3_sibling_lag_px (itr60 - t20)": np.where(iobs_x >= 5, itr60_x - t20_x, 0.0),
    "S4_sibling_curve_rv (cp - ics)": np.where(iobs_x >= 5, cp_x - ics_x, 0.0),
    "S5_spread_widened_60d (dc60)": dc60_x,
    "S6_short_pullback (-t20)": -t20_x,
    "S7_med_pullback (-t60)": -t60_x,
    "S8_macro_catchup (rmac20 - t20)": rmac20_x - t20_x,
    "S9_ask_vs_mid_disc (mp - ep)/mp": (mp_x - ep_x) / mp_x,
    "S10_pull_to_par (100 - mp)/mp": (100.0 - mp_x) / mp_x,
    "S11_current_yield (cpn / mp)": cpn_x / (mp_x / 100.0) if np.median(cpn_x) > 1.0 else cpn_x / (mp_x / 100.0) * 100.0,
}

for h_days in (60, 120, 240, 365):
    ra = np.array(samp_rets[h_days])
    r_raw = ra[healthy, 0]
    r_ann = ra[healthy, 1]
    print(f"\n--- Horizon = {h_days}d (Unconditional healthy mean raw={r_raw.mean()*100:+.2f}%, ann={r_ann.mean()*100:+.2f}%, IR={r_raw.mean()/r_raw.std():.3f}) ---", flush=True)
    for sname, svec in signals.items():
        sv = svec[healthy]
        q90 = np.quantile(sv, 0.90)
        q10 = np.quantile(sv, 0.10)
        top = r_raw[sv >= q90]
        bot = r_raw[sv <= q10]
        top_ann = r_ann[sv >= q90]
        ir_top = top.mean() / max(top.std(), 1e-6)
        print(
            f"  {sname:<34s} | Top10% raw={top.mean()*100:+6.2f}% (ann={top_ann.mean()*100:+6.2f}%, IR={ir_top:5.3f}, win={(top>0).mean()*100:4.1f}%) | Bot10% raw={bot.mean()*100:+6.2f}% | Spread={(top.mean()-bot.mean())*100:+6.2f}%",
            flush=True,
        )
