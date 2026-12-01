"""IS Experiment 4: Test Orthogonal Composite Signal (Carry + Spread Compression + Macro/Sibling Catch-Up Lag)
strictly on IS (2003-2015), both on trade-level deciles and on full $10M live-faithful cash-ledger simulation!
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
for k in ["dgs2", "dgs5", "dgs10", "bbb", "hy", "ig"]:
    s = pd.Series(macro[k])
    macro[f"{k}_c20"] = (macro[k] - s.shift(20).bfill().to_numpy()) / 100.0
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


def run_composite(label: str, cfg_sig: dict, cfg_sim: dict):
    t0 = time.time()
    idx_map = macro["idx_map"]
    m_days = macro["days"]
    hy = macro["hy"]
    hy_ma20 = macro["hy_ma20"]
    hy_ma60 = macro["hy_ma60"]
    hy_r60 = macro["hy_ratio60"]
    hy_c20_pts = macro["hy_chg20"]
    bbb_r60 = macro["bbb_ratio60"]
    dgs5_c60_pts = macro["dgs5_chg60"]

    dy5_20 = macro["dgs5_c20"]
    dy10_20 = macro["dgs10_c20"]
    dbbb_20 = macro["bbb_c20"]
    dhy_20 = macro["hy_c20"]

    reg = cfg_sig.get("regime", "none")
    if reg == "none":
        entry_ok = np.ones(len(m_days), dtype=bool)
        exit_m = np.zeros(len(m_days), dtype=bool)
    elif reg == "widen_guard":
        widening = (hy > hy_ma20 * cfg_sig.get("widen_mult", 1.02)) & (
            (hy_r60 > cfg_sig.get("hy_r_in", 1.15)) | (bbb_r60 > cfg_sig.get("bbb_r_in", 1.16))
        )
        entry_ok = ~widening
        if cfg_sig.get("macro_exit", False):
            exit_m = (hy_r60 >= cfg_sig.get("hy_r_out", 1.32)) & (hy > hy_ma20 * 1.04) & (hy >= 6.0)
        else:
            exit_m = np.zeros(len(m_days), dtype=bool)

    macro_exit_days = m_days[exit_m]

    min_amt = cfg_sig.get("min_amt", 250_000.0)
    min_n90 = cfg_sig.get("min_n90", 15.0)
    min_dv60 = cfg_sig.get("min_dv60", 0.25)
    max_ba = cfg_sig.get("max_ba", 0.85)
    min_mat = cfg_sig.get("min_mat", 2.2)
    max_mat0 = cfg_sig.get("max_mat", 12.0)
    min_px = cfg_sig.get("min_px", 78.0)
    max_px = cfg_sig.get("max_px", 108.0)
    min_imin = cfg_sig.get("min_imin", 75.0)
    min_cs = cfg_sig.get("min_cs", 0.012)
    max_cs = cfg_sig.get("max_cs", 0.140)
    max_dc60 = cfg_sig.get("max_dc60", 99.0)
    max_ep_markup = cfg_sig.get("max_ep_markup", 0.35)   # ep <= mp + max_ep_markup
    min_ep_gap = cfg_sig.get("min_ep_gap", -1.50)        # avoid huge single-day gap-down knives!

    w_carry = cfg_sig.get("w_carry", 1.0)
    w_dcs = cfg_sig.get("w_dcs", 1.0)
    w_mac_lag = cfg_sig.get("w_mac_lag", 0.5)
    w_sib_lag = cfg_sig.get("w_sib_lag", 0.5)
    w_ask_disc = cfg_sig.get("w_ask_disc", 0.0)
    risk_pow = cfg_sig.get("risk_pow", 1.0)
    dur_pen = cfg_sig.get("dur_pen", 0.0015)
    top_day = cfg_sig.get("top_day", 25)

    daily_picks = {}
    for di, ed in enumerate(u_days):
        ed_i = int(ed)
        mi = idx_map.get(ed_i)
        if mi is None or not entry_ok[mi]:
            continue

        max_mat = max_mat0
        if cfg_sig.get("rate_mat", False) and dgs5_c60_pts[mi] > 0.35:
            max_mat = min(max_mat0, 6.5)

        s, e = int(d_starts[di]), int(d_ends[di])
        sub = F[s:e]
        ep = sub[:, 0]; dv_ed = sub[:, 1]; mp = sub[:, 2]; yp = sub[:, 3]; cp = sub[:, 4]
        mfp = sub[:, 5]; cpn = sub[:, 7]; amt = sub[:, 8]; v90 = sub[:, 9]
        t20 = sub[:, 11]; t60 = sub[:, 12]; dc60 = sub[:, 14]; ba = sub[:, 15]
        n90 = sub[:, 16]; dv60 = sub[:, 17]; imin_px = sub[:, 18]; itr60 = sub[:, 19]
        idc60 = sub[:, 20]; iobs = sub[:, 22]

        ok = (
            (amt >= min_amt)
            & (n90 >= min_n90)
            & (dv60 >= min_dv60)
            & (ba <= max_ba)
            & (mfp >= min_mat) & (mfp <= max_mat)
            & (mp >= min_px) & (mp <= max_px)
            & (imin_px >= min_imin)
            & (cp >= min_cs) & (cp <= max_cs)
            & (dc60 <= max_dc60)
            & (ep <= mp + max_ep_markup)
            & (ep >= mp + min_ep_gap)
        )
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue

        ep_s = ep[idx]; mp_s = mp[idx]; yp_s = yp[idx]; cp_s = cp[idx]; mfp_s = mfp[idx]
        cpn_s = cpn[idx]; v90_s = v90[idx]; t20_s = t20[idx]; dc60_s = dc60[idx]
        ba_s = ba[idx]; itr60_s = itr60[idx]; idc60_s = idc60[idx]; iobs_s = iobs[idx]

        # Expected annualized round-trip cost drag over holding period
        hold_yr = cfg_sim.get("max_hold", 240) / 365.0
        cost_ann = ((ba_s + 0.35) / np.maximum(mp_s, 50.0)) / max(hold_yr, 0.25)

        # Component 1: Net Yield / Current Carry (`cpn/mp` + `yp`, net of annualized bid-ask)
        cur_yld = cpn_s / (mp_s / 100.0)
        net_carry = 0.5 * yp_s + 0.5 * cur_yld - cost_ann

        # Component 2: 60d Credit Spread Compression (`-dc60` & `-idc60`, clipped to avoid outliers)
        dcs_comp = 0.6 * np.clip(-dc60_s, -0.02, 0.03) + 0.4 * np.clip(-idc60_s, -0.02, 0.03)

        # Component 3: 20d Macro Rate + OAS Implied Return Catch-Up (`r_macro20 - t20`)
        dur_eff = 0.78 * np.minimum(mfp_s, 12.0)
        dy_tsy = np.where(mfp_s <= 7.0, dy5_20[mi], dy10_20[mi])
        doas = np.where(cp_s <= 0.030, dbbb_20[mi], 0.5 * dbbb_20[mi] + 0.5 * dhy_20[mi])
        r_mac20 = -dur_eff * (dy_tsy + doas)
        mac_lag = np.clip(r_mac20 - t20_s, -0.04, 0.06)

        # Component 4: Intra-Issuer Sibling Price Catch-Up (`itr60 - t20` when multi-bond complex exists)
        sib_lag = np.where(iobs_s >= 5, np.clip(itr60_s - t20_s, -0.04, 0.06), 0.0)

        # Component 5: Entry-day Ask vs Prior Mid Execution Edge (`(mp - ep)/mp`)
        ask_edge = np.clip((mp_s - ep_s) / mp_s, -0.01, 0.02)

        num = (
            w_carry * net_carry
            + w_dcs * dcs_comp
            + w_mac_lag * mac_lag
            + w_sib_lag * sib_lag
            + w_ask_disc * ask_edge
        )
        denom = (np.maximum(v90_s, 0.005) + dur_pen * mfp_s) ** risk_pow
        sc = num / denom

        if len(idx) > top_day:
            pi = np.argpartition(-sc, top_day)[:top_day]
            oi = pi[np.argsort(-sc[pi])]
        else:
            oi = np.argsort(-sc)

        sel = idx[oi]
        b_sub = bid_arr[s:e][sel]
        daily_picks[ed_i] = [
            (six_list[int(b_sub[k])], float(ep[sel[k]]), float(dv_ed[sel[k]]), float(ba[sel[k]]), 1.0)
            for k in range(len(sel))
        ]

    res = ile.run_portfolio_sim(bonds, daily_picks, IS_LO, IS_HI, IS_HI, macro_exit_days, cfg_sim)
    sb = res["stats_bid"]
    sm = res["stats_mid"]
    s1 = sub_stats(res["days"], res["nav_bid"], IS_LO, IS_MID)
    s2 = sub_stats(res["days"], res["nav_bid"], IS2_LO, IS_HI)
    rets = np.array([tr["ret"] for tr in res["trades"]]) if res["trades"] else np.zeros(1)
    print(
        f"{label:<36s} | BID {sb['cagr']*100:6.2f}% ShM {sb['sharpe_m']:5.2f} ShG {sb['sharpe_geltner']:5.2f} DD {sb['maxdd']*100:6.2f}% "
        f"| MID {sm['cagr']*100:6.2f}%/{sm['sharpe_m']:4.2f} "
        f"| IS1 {s1['cagr']*100:5.2f}%/{s1['sharpe_m']:4.2f} IS2 {s2['cagr']*100:5.2f}%/{s2['sharpe_m']:4.2f} "
        f"| N={len(res['trades']):4d} win={(rets>0).mean()*100:4.1f}% exp={res['expo'].mean()*100:4.1f}%",
        flush=True,
    )
    return res


sim_base = {
    "aum0": 10_000_000.0,
    "K": 60,
    "max_part": 0.20,
    "min_lot_usd": 40_000.0,
    "h": 0.125,
    "impact": 0.35,
    "min_hold": 30,
    "max_hold": 240,
    "min_mat_roll": 1.25,
    "mode": "central",
}

print("=== IS COMPOSITE SIGNAL BUILDUP ($10M AUM, K=60, 20% part, h=0.125+0.35*sqrt(q/V)) ===", flush=True)
run_composite("C1_net_carry_only", {"w_carry": 1.0, "w_dcs": 0.0, "w_mac_lag": 0.0, "w_sib_lag": 0.0}, sim_base)
run_composite("C2_carry_plus_dcs_tight", {"w_carry": 1.0, "w_dcs": 2.0, "w_mac_lag": 0.0, "w_sib_lag": 0.0, "max_dc60": 0.000}, sim_base)
run_composite("C3_add_macro_catchup", {"w_carry": 1.0, "w_dcs": 2.0, "w_mac_lag": 0.8, "w_sib_lag": 0.0, "max_dc60": 0.000}, sim_base)
run_composite("C4_add_sibling_lag", {"w_carry": 1.0, "w_dcs": 2.0, "w_mac_lag": 0.8, "w_sib_lag": 0.8, "max_dc60": 0.000}, sim_base)
run_composite("C5_add_ask_edge", {"w_carry": 1.0, "w_dcs": 2.0, "w_mac_lag": 0.8, "w_sib_lag": 0.8, "w_ask_disc": 1.5, "max_dc60": 0.000}, sim_base)
run_composite("C6_risk_pow_0.5_high_cagr", {"w_carry": 1.0, "w_dcs": 2.0, "w_mac_lag": 0.8, "w_sib_lag": 0.8, "w_ask_disc": 1.5, "max_dc60": 0.000, "risk_pow": 0.5}, sim_base)
run_composite("C7_risk_pow_0.0_raw_alpha", {"w_carry": 1.0, "w_dcs": 2.0, "w_mac_lag": 0.8, "w_sib_lag": 0.8, "w_ask_disc": 1.5, "max_dc60": 0.000, "risk_pow": 0.0}, sim_base)
run_composite("C8_widen_guard_regime", {"w_carry": 1.0, "w_dcs": 2.0, "w_mac_lag": 0.8, "w_sib_lag": 0.8, "w_ask_disc": 1.5, "max_dc60": 0.000, "risk_pow": 0.5, "regime": "widen_guard", "macro_exit": True, "rate_mat": True}, sim_base)

print("\n=== HORIZON SWEEP ON C6 & C7 ===", flush=True)
for mh in [120, 180, 240, 365]:
    run_composite(f"C6_hold_{mh}d", {"w_carry": 1.0, "w_dcs": 2.0, "w_mac_lag": 0.8, "w_sib_lag": 0.8, "w_ask_disc": 1.5, "max_dc60": 0.000, "risk_pow": 0.5, "regime": "widen_guard", "macro_exit": True, "rate_mat": True}, {**sim_base, "max_hold": mh})
    run_composite(f"C7_hold_{mh}d", {"w_carry": 1.0, "w_dcs": 2.0, "w_mac_lag": 0.8, "w_sib_lag": 0.8, "w_ask_disc": 1.5, "max_dc60": 0.000, "risk_pow": 0.0, "regime": "widen_guard", "macro_exit": True, "rate_mat": True}, {**sim_base, "max_hold": mh})
