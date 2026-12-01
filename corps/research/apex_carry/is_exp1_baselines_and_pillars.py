"""IS Experiment 1: Systematic Pillar-by-Pillar Discovery on Live-Faithful Cash Ledger (STRICTLY IS 2003-2015).
Every test runs on `$10M` AUM, `20%` daily TRACE participation cap on entry & exit, `h = 0.125` + `1.0 * sqrt(q/V)` impact,
multi-print sliced bid exits, true FISD default-aware coupons, zero future-bid foresight, reporting BOTH Bid-NAV and Mid-NAV,
and splitting IS into IS1 (2003-2009) and IS2 (2010-2015).
"""
import os, pickle, sys, time
from pathlib import Path
from pathlib import Path
import numpy as np

t0 = time.time()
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

print("Loading IS caches...", flush=True)
with open(CACHE_DIR / "is_bonds.pkl", "rb") as f:
    bonds = pickle.load(f)
with open(CACHE_DIR / "is_events_v2.pkl", "rb") as f:
    ev = pickle.load(f)

macro = ile.build_macro_grid(IS_LO, IS_HI, lag_days=2, max_source_day=IS_HI)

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


def build_picks_and_run(name: str, spec: dict, sim_cfg: dict):
    t_s = time.time()
    idx_map = macro["idx_map"]

    # Macro entry gate & macro exit days
    m_days = macro["days"]
    hy = macro["hy"]
    hy_r60 = macro["hy_ratio60"]
    hy_ma20 = macro["hy_ma20"]
    hy_c20 = macro["hy_chg20"]
    bbb_r60 = macro["bbb_ratio60"]
    vix = macro["vix"]
    dgs5_c60 = macro["dgs5_chg60"]

    reg_mode = spec.get("regime", "none")
    if reg_mode == "none":
        entry_ok_m = np.ones(len(m_days), dtype=bool)
        exit_m = np.zeros(len(m_days), dtype=bool)
    elif reg_mode == "simple_hy":
        # Block entries when HY spreads surging; exit on severe surge
        entry_ok_m = (hy_r60 <= spec.get("hy_r_in", 1.15)) & (bbb_r60 <= spec.get("bbb_r_in", 1.18))
        exit_m = (hy_r60 >= spec.get("hy_r_out", 1.32)) & (hy > hy_ma20)
    elif reg_mode == "state_machine":
        # Block entries ONLY while credit is widening (`hy > hy_ma20` AND `hy_r60 > thr`);
        # Re-enable entries as soon as HY stops widening (`hy <= hy_ma20 * snap_mult`) to capture post-crisis snapback!
        widening = (hy > hy_ma20 * spec.get("snap_mult", 1.00)) & (
            (hy_r60 > spec.get("hy_r_in", 1.12)) | (hy_c20 > spec.get("hy_c20_in", 0.75)) | (bbb_r60 > spec.get("bbb_r_in", 1.15))
        )
        entry_ok_m = ~widening
        exit_m = (hy_r60 >= spec.get("hy_r_out", 1.30)) & (hy > hy_ma20 * 1.02) & (hy >= spec.get("hy_abs_out", 6.0))

    macro_exit_days = m_days[exit_m]

    daily_picks = {}
    min_amt = spec.get("min_amt", 250_000.0)
    min_n90 = spec.get("min_n90", 15.0)
    min_dv60 = spec.get("min_dv60", 0.25)
    max_ba = spec.get("max_ba", 0.90)
    min_mat = spec.get("min_mat", 2.2)
    max_mat_base = spec.get("max_mat", 10.0)
    rate_aware_mat = spec.get("rate_aware_mat", False)
    min_px = spec.get("min_px", 75.0)
    max_px = spec.get("max_px", 106.0)
    min_imin = spec.get("min_imin", 70.0)
    min_cs = spec.get("min_cs", 0.010)
    max_cs = spec.get("max_cs", 0.120)
    min_t60 = spec.get("min_t60", -9.0)
    min_itr60 = spec.get("min_itr60", -9.0)
    quote_buf = spec.get("quote_buf", 99.0)
    score_type = spec.get("score_type", "cs_over_vol")
    top_day = spec.get("top_day", 12)

    for di, ed in enumerate(u_days):
        ed_i = int(ed)
        mi = idx_map.get(ed_i)
        if mi is None or not entry_ok_m[mi]:
            continue

        max_mat = max_mat_base
        if rate_aware_mat and dgs5_c60[mi] > 0.35:
            max_mat = min(max_mat_base, 5.5)

        s, e = int(d_starts[di]), int(d_ends[di])
        sub = F[s:e]
        ep = sub[:, 0]
        dv_ed = sub[:, 1]
        mp = sub[:, 2]
        yp = sub[:, 3]
        cp = sub[:, 4]
        mfp = sub[:, 5]
        cpn = sub[:, 7]
        amt = sub[:, 8]
        v90 = sub[:, 9]
        t20 = sub[:, 11]
        t60 = sub[:, 12]
        t120 = sub[:, 13]
        dc60 = sub[:, 14]
        ba = sub[:, 15]
        n90 = sub[:, 16]
        dv60 = sub[:, 17]
        imin_px = sub[:, 18]
        itr60 = sub[:, 19]
        ics = sub[:, 21]

        ok = (
            (amt >= min_amt)
            & (n90 >= min_n90)
            & (dv60 >= min_dv60)
            & (ba <= max_ba)
            & (mfp >= min_mat) & (mfp <= max_mat)
            & (mp >= min_px) & (mp <= max_px)
            & (imin_px >= min_imin)
            & (cp >= min_cs) & (cp <= max_cs)
            & (t60 >= min_t60)
            & (itr60 >= min_itr60)
            & (ep <= mp + quote_buf)
        )
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue

        # Score strictly using `<= t-1` features! (Notice neither `ep` nor `dv_ed` enters `score`!)
        cp_s = cp[idx]; yp_s = yp[idx]; mp_s = mp[idx]; mfp_s = mfp[idx]
        v90_s = v90[idx]; ba_s = ba[idx]; t60_s = t60[idx]; itr60_s = itr60[idx]
        t20_s = t20[idx]; dc60_s = dc60[idx]; ics_s = ics[idx]

        cost_drag = (ba_s + 0.25) / np.maximum(mp_s, 50.0)
        tot_risk = np.maximum(v90_s, 0.006) + 0.0020 * mfp_s

        if score_type == "random":
            rng = np.random.default_rng(ed_i + 42)
            sc = rng.standard_normal(len(idx))
        elif score_type == "raw_ytw":
            sc = yp_s
        elif score_type == "cs_over_vol":
            sc = (cp_s - cost_drag) / tot_risk
        elif score_type == "carry_mom":
            sc = (cp_s - cost_drag + 0.35 * np.clip(t60_s, -0.05, 0.08)) / tot_risk
        elif score_type == "carry_iss_mom":
            # Net spread + bond momentum + issuer complex momentum + intra-issuer curve cheapness
            cs_rel_iss = np.clip(cp_s - ics_s, -0.02, 0.03)
            mom_blend = 0.5 * np.clip(t60_s, -0.05, 0.08) + 0.5 * np.clip(itr60_s, -0.05, 0.08)
            sc = (cp_s - cost_drag + 0.40 * mom_blend + 0.50 * cs_rel_iss) / tot_risk
        elif score_type == "pull_par_mom":
            # Explicit pull-to-par discount kicker + net carry + issuer/bond momentum
            disc_ann = np.clip((100.0 - mp_s) / np.maximum(mp_s * mfp_s, 50.0), -0.01, 0.04)
            cs_rel_iss = np.clip(cp_s - ics_s, -0.02, 0.03)
            mom_blend = 0.5 * np.clip(t60_s, -0.05, 0.08) + 0.5 * np.clip(itr60_s, -0.05, 0.08)
            sc = (cp_s + 0.5 * disc_ann - cost_drag + 0.40 * mom_blend + 0.50 * cs_rel_iss) / tot_risk
        else:
            raise ValueError(score_type)

        if len(idx) > top_day:
            part_i = np.argpartition(-sc, top_day)[:top_day]
            ord_i = part_i[np.argsort(-sc[part_i])]
        else:
            ord_i = np.argsort(-sc)

        sel = idx[ord_i]
        b_sub = bid_arr[s:e][sel]
        daily_picks[ed_i] = [
            (six_list[int(b_sub[k])], float(ep[sel[k]]), float(dv_ed[sel[k]]), float(ba[sel[k]]), 1.0)
            for k in range(len(sel))
        ]

    res = ile.run_portfolio_sim(bonds, daily_picks, IS_LO, IS_HI, IS_HI, macro_exit_days, sim_cfg)
    sm = res["stats_mid"]
    sb = res["stats_bid"]
    s1 = sub_stats(res["days"], res["nav_bid"], IS_LO, IS_MID)
    s2 = sub_stats(res["days"], res["nav_bid"], IS2_LO, IS_HI)
    rets = np.array([tr["ret"] for tr in res["trades"]]) if res["trades"] else np.zeros(1)
    print(
        f"{name:<32s} | BID: CAGR {sb['cagr']*100:6.2f}% ShM {sb['sharpe_m']:5.2f} ShG {sb['sharpe_geltner']:5.2f} DD {sb['maxdd']*100:6.2f}% "
        f"| MID: CAGR {sm['cagr']*100:6.2f}% ShM {sm['sharpe_m']:5.2f} "
        f"| IS1 {s1['cagr']*100:5.2f}%/{s1['sharpe_m']:4.2f} IS2 {s2['cagr']*100:5.2f}%/{s2['sharpe_m']:4.2f} "
        f"| N={len(res['trades']):4d} win={(rets>0).mean()*100:4.1f}% exp={res['expo'].mean()*100:4.1f}% ({time.time()-t_s:.1f}s)",
        flush=True,
    )
    return res


base_sim = {
    "aum0": 10_000_000.0,
    "K": 30,
    "max_part": 0.20,
    "h": 0.125,
    "impact": 1.0,
    "min_hold": 30,
    "max_hold": 270,
    "min_mat_roll": 1.25,
    "mode": "central",
}

print("\n=== IS (2003-2015) PILLAR PROGRESSION ($10M AUM, 20% part, h=0.125 + sqrt impact, BID & MID NAV) ===", flush=True)

# 0. Random institutional bond selection (null baseline)
build_picks_and_run("P0_random_inst", {"score_type": "random"}, base_sim)

# 1. Raw high YTW (naive yield-chasing)
build_picks_and_run("P1a_naive_raw_ytw", {"score_type": "raw_ytw", "max_cs": 0.25, "min_px": 55.0, "min_imin": 45.0}, base_sim)

# 2. Risk-adjusted net spread (`cs_over_vol`) + quality/convexity bounds
build_picks_and_run("P1b_net_cs_over_vol", {"score_type": "cs_over_vol"}, base_sim)

# 3. Add bond + issuer credit momentum (`t60 >= 0.005`, `itr60 >= 0.002`)
build_picks_and_run("P2a_add_mom_filter", {"score_type": "carry_mom", "min_t60": 0.005, "min_itr60": 0.002}, base_sim)

# 4. Add issuer complex momentum + intra-issuer curve cheapness (`carry_iss_mom`)
build_picks_and_run("P2b_add_iss_complex_rv", {"score_type": "carry_iss_mom", "min_t60": 0.005, "min_itr60": 0.002}, base_sim)

# 5. Add limit quote-discipline (`ep <= mp + 0.25`) + tight ba60 (`<= 0.65`)
build_picks_and_run("P3a_quote_ceil_0.25_no_mom", {"score_type": "cs_over_vol", "quote_buf": 0.25, "max_ba": 0.65}, base_sim)
build_picks_and_run("P3b_quote_ceil_0.25_plus_mom", {"score_type": "carry_iss_mom", "min_t60": 0.005, "min_itr60": 0.002, "quote_buf": 0.25, "max_ba": 0.65}, base_sim)

# 6. Add dynamic capital-velocity profit/compression rotation (`tp_ret`, `max_hold`)
build_picks_and_run("P4a_hold180_tp0.05", {"score_type": "carry_iss_mom", "min_t60": 0.005, "min_itr60": 0.002, "quote_buf": 0.25, "max_ba": 0.65}, {**base_sim, "max_hold": 180, "tp_ret": 0.05})
build_picks_and_run("P4b_hold240_tp0.06", {"score_type": "carry_iss_mom", "min_t60": 0.005, "min_itr60": 0.002, "quote_buf": 0.25, "max_ba": 0.65}, {**base_sim, "max_hold": 240, "tp_ret": 0.06})

# 7. Add 2-day lagged FRED Macro Credit State Machine + Rate-Aware Maturity
build_picks_and_run("P5a_macro_simple_hy", {"score_type": "carry_iss_mom", "min_t60": 0.005, "min_itr60": 0.002, "quote_buf": 0.25, "max_ba": 0.65, "regime": "simple_hy"}, {**base_sim, "max_hold": 240, "tp_ret": 0.06})
build_picks_and_run("P5b_macro_state_snapback", {"score_type": "carry_iss_mom", "min_t60": 0.005, "min_itr60": 0.002, "quote_buf": 0.25, "max_ba": 0.65, "regime": "state_machine", "rate_aware_mat": True}, {**base_sim, "max_hold": 240, "tp_ret": 0.06})
