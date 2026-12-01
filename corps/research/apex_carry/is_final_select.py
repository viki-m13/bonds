"""Fast final IS-only (2003-2015) specification screen for APEX-CARRY.
Strictly uses ONLY `is_bonds.pkl` and `is_events_v2.pkl` (<= 2015-12-31).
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

macro = ile.build_macro_grid(IS_LO, IS_HI, lag_days=2, max_source_day=IS_HI)
for k in ["dgs5", "dgs10", "bbb", "hy"]:
    s = pd.Series(macro[k])
    macro[f"{k}_c20"] = (macro[k] - s.shift(20).bfill().to_numpy()) / 100.0

six_list = ev["six_list"]
u_days = ev["u_days"]
d_starts = ev["day_starts"]
d_ends = ev["day_ends"]
bid_arr = ev["bid"]
F = ev["F"]


def sub_stats(days, nav, lo, hi):
    m = (days >= lo) & (days <= hi)
    nv = nav[m] / nav[m][0]
    dl = np.concatenate([[0.0], nv[1:] / nv[:-1] - 1.0])
    return e2.perf_stats(days[m], nv, dl)


def test_cfg(name, spec, sim):
    idx_map = macro["idx_map"]
    m_days = macro["days"]
    hy = macro["hy"]; hy_ma20 = macro["hy_ma20"]; hy_r60 = macro["hy_ratio60"]
    bbb_r60 = macro["bbb_ratio60"]; dgs5_c60 = macro["dgs5_chg60"]
    dy5_20 = macro["dgs5_c20"]; dy10_20 = macro["dgs10_c20"]
    dbbb_20 = macro["bbb_c20"]; dhy_20 = macro["hy_c20"]

    if spec.get("use_regime", True):
        widening = (hy > hy_ma20 * 1.02) & ((hy_r60 > 1.14) | (bbb_r60 > 1.15))
        entry_ok = ~widening
        exit_m = (hy_r60 >= 1.32) & (hy > hy_ma20 * 1.04) & (hy >= 6.0) if spec.get("macro_exit", False) else np.zeros(len(m_days), bool)
    else:
        entry_ok = np.ones(len(m_days), bool)
        exit_m = np.zeros(len(m_days), bool)

    macro_exit_days = m_days[exit_m]
    daily_picks = {}
    hold_yr = sim["max_hold"] / 365.0

    for di, ed in enumerate(u_days):
        ed_i = int(ed)
        mi = idx_map.get(ed_i)
        if mi is None or not entry_ok[mi]:
            continue

        snapback = spec.get("snapback", False) and (hy[mi] >= 5.5) and (hy[mi] <= hy_ma20[mi] * 1.01)
        max_mat = 6.0 if (spec.get("rate_mat", True) and dgs5_c60[mi] > 0.35) else spec.get("max_mat", 10.0)
        min_px = 70.0 if snapback else spec.get("min_px", 82.0)
        max_cs = 0.16 if snapback else spec.get("max_cs", 0.10)

        s, e = int(d_starts[di]), int(d_ends[di])
        sub = F[s:e]
        ep = sub[:, 0]; dv_ed = sub[:, 1]; mp = sub[:, 2]; yp = sub[:, 3]; cp = sub[:, 4]
        mfp = sub[:, 5]; cpn = sub[:, 7]; amt = sub[:, 8]; v90 = sub[:, 9]
        t20 = sub[:, 11]; t60 = sub[:, 12]; dc60 = sub[:, 14]; ba = sub[:, 15]
        n90 = sub[:, 16]; dv60 = sub[:, 17]; imin_px = sub[:, 18]; itr60 = sub[:, 19]

        ok = (
            (amt >= spec.get("min_amt", 250_000.0))
            & (n90 >= 15.0)
            & (dv60 >= 0.25)
            & (ba <= spec.get("max_ba", 0.80))
            & (mfp >= 2.2) & (mfp <= max_mat)
            & (mp >= min_px) & (mp <= spec.get("max_px", 108.0))
            & (imin_px >= (68.0 if snapback else 78.0))
            & (cp >= spec.get("min_cs", 0.012)) & (cp <= max_cs)
            & (ep <= mp + spec.get("max_markup", 0.30))
            & (ep >= mp - 1.25)
        )
        if spec.get("req_non_crash", False):
            ok &= (t60 >= -0.025) & (itr60 >= -0.020)

        idx = np.flatnonzero(ok)
        if not len(idx):
            continue

        ep_s = ep[idx]; mp_s = mp[idx]; yp_s = yp[idx]; cp_s = cp[idx]; mfp_s = mfp[idx]
        cpn_s = cpn[idx]; v90_s = v90[idx]; t20_s = t20[idx]; dc60_s = dc60[idx]; ba_s = ba[idx]

        cost_ann = ((ba_s + 0.30 + np.maximum(ep_s - mp_s, 0.0)) / np.maximum(mp_s, 50.0)) / hold_yr
        cur_yld = cpn_s / (mp_s / 100.0)
        net_carry = 0.55 * yp_s + 0.45 * cur_yld - cost_ann

        # Small tie-breaker alpha: 60d spread compression + 20d macro catchup
        dur_eff = 0.78 * np.minimum(mfp_s, 12.0)
        dy_tsy = np.where(mfp_s <= 7.0, dy5_20[mi], dy10_20[mi])
        doas = np.where(cp_s <= 0.030, dbbb_20[mi], 0.5 * dbbb_20[mi] + 0.5 * dhy_20[mi])
        mac_lag = np.clip(-dur_eff * (dy_tsy + doas) - t20_s, -0.03, 0.04)
        dcs_comp = np.clip(-dc60_s, -0.015, 0.020)

        num = net_carry + spec.get("w_alpha", 0.20) * (0.5 * mac_lag + 0.5 * dcs_comp)

        # In post-crisis snapback, cap panic-inflated trailing vol90 so discounted 9-13% YTW bonds aren't over-penalized!
        v_eff = np.minimum(np.maximum(v90_s, 0.0045), 0.018) if snapback else np.maximum(v90_s, 0.0045)
        rpow = 0.65 if snapback else spec.get("risk_pow", 1.0)
        sc = num / ((v_eff + spec.get("dur_pen", 0.0015) * mfp_s) ** rpow)

        top_n = 30
        if len(idx) > top_n:
            pi = np.argpartition(-sc, top_n)[:top_n]
            oi = pi[np.argsort(-sc[pi])]
        else:
            oi = np.argsort(-sc)
        sel = idx[oi]
        b_sub = bid_arr[s:e][sel]
        daily_picks[ed_i] = [
            (six_list[int(b_sub[k])], float(ep[sel[k]]), float(dv_ed[sel[k]]), float(ba[sel[k]]), 1.25 if snapback else 1.0)
            for k in range(len(sel))
        ]

    res = ile.run_portfolio_sim(bonds, daily_picks, IS_LO, IS_HI, IS_HI, macro_exit_days, sim)
    sb = res["stats_bid"]; sm = res["stats_mid"]
    s1 = sub_stats(res["days"], res["nav_bid"], IS_LO, IS_MID)
    s2 = sub_stats(res["days"], res["nav_bid"], IS2_LO, IS_HI)
    rets = np.array([tr["ret"] for tr in res["trades"]])
    print(
        f"{name:<34s} | BID {sb['cagr']*100:6.2f}% ShM {sb['sharpe_m']:5.2f} ShG {sb['sharpe_geltner']:5.2f} DD {sb['maxdd']*100:6.2f}% "
        f"| MID {sm['cagr']*100:6.2f}%/{sm['sharpe_m']:4.2f} "
        f"| IS1 {s1['cagr']*100:5.2f}%/{s1['sharpe_m']:4.2f} IS2 {s2['cagr']*100:5.2f}%/{s2['sharpe_m']:4.2f} "
        f"| N={len(rets):4d} win={(rets>0).mean()*100:4.1f}% exp={res['expo'].mean()*100:4.1f}%",
        flush=True,
    )


base_sim = {"aum0": 10_000_000.0, "K": 50, "max_positions": 110, "max_part": 0.20, "min_lot_usd": 35_000.0, "h": 0.125, "impact": 0.35, "min_hold": 30, "max_hold": 300, "min_mat_roll": 1.25, "mode": "central"}

test_cfg("S1_pure_carry_no_reg", {"use_regime": False, "snapback": False, "w_alpha": 0.0}, base_sim)
test_cfg("S2_carry_plus_widen_guard", {"use_regime": True, "snapback": False, "w_alpha": 0.0}, base_sim)
test_cfg("S3_carry_widen_plus_snapback", {"use_regime": True, "snapback": True, "w_alpha": 0.0, "req_non_crash": True}, base_sim)
test_cfg("S4_add_tiebreak_alpha_0.20", {"use_regime": True, "snapback": True, "w_alpha": 0.20, "req_non_crash": True}, base_sim)
test_cfg("S5_hold365_full_deploy", {"use_regime": True, "snapback": True, "w_alpha": 0.20, "req_non_crash": True}, {**base_sim, "max_hold": 365})
test_cfg("S6_hold365_rpow0.85_higher_cagr", {"use_regime": True, "snapback": True, "w_alpha": 0.20, "req_non_crash": True, "risk_pow": 0.85, "min_cs": 0.015, "max_cs": 0.12}, {**base_sim, "max_hold": 365})
test_cfg("S7_hold365_rpow0.75_higher_cagr", {"use_regime": True, "snapback": True, "w_alpha": 0.20, "req_non_crash": True, "risk_pow": 0.75, "min_cs": 0.018, "max_cs": 0.13}, {**base_sim, "max_hold": 365})
test_cfg("S8_S5_under_STRESS_mode", {"use_regime": True, "snapback": True, "w_alpha": 0.20, "req_non_crash": True}, {**base_sim, "max_hold": 365, "mode": "stress", "impact": 1.0})
