"""IS Experiment 2: Systematic Exploration of Corporate Bond Alpha Mechanisms on IS (2003-2015 ONLY).
Tests:
  M1: Healthy-Issuer Dislocation Mean Reversion (dipped bond inside healthy CUSIP6 complex)
  M2: High Carry + Pull-to-Par + Bond & Issuer Momentum (trending discounted/wide-spread credit)
  M3: Intra-Issuer Curve Relative Value (cheapest bond on its own CUSIP6 credit curve)
  M4: Quote-Limit Execution Overlay (`ep <= mp + buf`, including negative `buf` = buying ask below prior mid!)
  M5: Macro Credit Spread State Machine (sidestep widening cascades + aggressive post-peak snapback!)
  M6: Combined Unified Strategy across K, hold horizon, and impact models (`central` & `stress` & `bid-mark`).
"""
import os, pickle, sys, time
from pathlib import Path
import numpy as np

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


def eval_spec(label: str, spec: dict, sim_overrides: dict | None = None):
    t0 = time.time()
    idx_map = macro["idx_map"]
    m_days = macro["days"]
    hy = macro["hy"]
    hy_ma20 = macro["hy_ma20"]
    hy_ma60 = macro["hy_ma60"]
    hy_r60 = macro["hy_ratio60"]
    hy_c20 = macro["hy_chg20"]
    bbb_r60 = macro["bbb_ratio60"]
    dgs5_c60 = macro["dgs5_chg60"]

    reg = spec.get("regime", "none")
    if reg == "none":
        entry_ok = np.ones(len(m_days), dtype=bool)
        exit_m = np.zeros(len(m_days), dtype=bool)
    elif reg == "credit_cycle":
        # Risk-off ONLY when credit spreads are actively widening fast above trend;
        # Snapback ON as soon as HY OAS stops widening (`hy <= hy_ma20`)!
        widening = (hy > hy_ma20 * spec.get("widen_ma20", 1.01)) & (
            (hy_r60 > spec.get("hy_r_in", 1.12))
            | (hy_c20 > spec.get("hy_c20_in", 0.70))
            | (bbb_r60 > spec.get("bbb_r_in", 1.14))
        )
        entry_ok = ~widening
        if spec.get("use_macro_exit", True):
            exit_m = (hy_r60 >= spec.get("hy_r_out", 1.28)) & (hy > hy_ma20 * 1.03) & (hy >= spec.get("hy_min_out", 5.5))
        else:
            exit_m = np.zeros(len(m_days), dtype=bool)
    else:
        raise ValueError(reg)

    macro_exit_days = m_days[exit_m]

    min_amt = spec.get("min_amt", 250_000.0)
    min_n90 = spec.get("min_n90", 15.0)
    min_dv60 = spec.get("min_dv60", 0.25)
    max_ba = spec.get("max_ba", 0.85)
    min_mat = spec.get("min_mat", 2.3)
    max_mat0 = spec.get("max_mat", 12.0)
    rate_mat = spec.get("rate_mat", False)
    min_px = spec.get("min_px", 75.0)
    max_px = spec.get("max_px", 106.0)
    min_imin = spec.get("min_imin", 72.0)
    min_cs = spec.get("min_cs", 0.012)
    max_cs = spec.get("max_cs", 0.120)
    quote_buf = spec.get("quote_buf", 0.25)   # ep <= mp + quote_buf
    fam = spec.get("family", "carry_mom")
    top_day = spec.get("top_day", 20)

    daily_picks = {}
    for di, ed in enumerate(u_days):
        ed_i = int(ed)
        mi = idx_map.get(ed_i)
        if mi is None or not entry_ok[mi]:
            continue

        max_mat = max_mat0
        if rate_mat and dgs5_c60[mi] > 0.35:
            max_mat = min(max_mat0, 6.0)

        # In post-crisis snapback (`hy >= 6.5` and `hy <= hy_ma20`), widen credit cap & discount floor safely!
        snapback = (hy[mi] >= 6.5) and (hy[mi] <= hy_ma20[mi] * 1.01)
        cur_max_cs = max(max_cs, 0.18) if (snapback and spec.get("snap_boost", False)) else max_cs
        cur_min_px = min(min_px, 65.0) if (snapback and spec.get("snap_boost", False)) else min_px

        s, e = int(d_starts[di]), int(d_ends[di])
        sub = F[s:e]
        ep = sub[:, 0]; dv_ed = sub[:, 1]; mp = sub[:, 2]; yp = sub[:, 3]; cp = sub[:, 4]
        mfp = sub[:, 5]; agep = sub[:, 6]; cpn = sub[:, 7]; amt = sub[:, 8]; v90 = sub[:, 9]
        t20 = sub[:, 11]; t60 = sub[:, 12]; t120 = sub[:, 13]; dc60 = sub[:, 14]; ba = sub[:, 15]
        n90 = sub[:, 16]; dv60 = sub[:, 17]; imin_px = sub[:, 18]; itr60 = sub[:, 19]
        idc60 = sub[:, 20]; ics = sub[:, 21]; iobs = sub[:, 22]

        base_ok = (
            (amt >= min_amt)
            & (n90 >= min_n90)
            & (dv60 >= min_dv60)
            & (ba <= max_ba)
            & (mfp >= min_mat) & (mfp <= max_mat)
            & (mp >= cur_min_px) & (mp <= max_px)
            & (imin_px >= min_imin)
            & (cp >= min_cs) & (cp <= cur_max_cs)
            & (ep <= mp + quote_buf)
        )

        if fam == "carry_mom":
            ok = base_ok & (t60 >= spec.get("min_t60", 0.005)) & (itr60 >= spec.get("min_itr60", 0.002))
        elif fam == "healthy_dip":
            # Bond dipped short-term (`t20 <= -0.01` or `ep <= mp - 0.25`) while 120d & issuer complex stay healthy!
            ok = base_ok & (t20 <= spec.get("max_t20", -0.008)) & (itr60 >= spec.get("min_itr60", -0.005)) & (t120 >= spec.get("min_t120", -0.01))
        elif fam == "ask_disc_only":
            # Ask print on entry day is at or below prior mid (`ep <= mp + quote_buf` with negative/zero quote_buf) on healthy trend
            ok = base_ok & (t60 >= spec.get("min_t60", 0.0)) & (itr60 >= spec.get("min_itr60", 0.0))
        elif fam == "barbell_carry_plus_dip":
            # Either: (A) strong carry + positive complex momentum, OR (B) short-term dip inside positive complex
            ok_a = base_ok & (t60 >= spec.get("min_t60", 0.008)) & (itr60 >= spec.get("min_itr60", 0.004))
            ok_b = base_ok & (t20 <= -0.010) & (itr60 >= 0.002) & (imin_px >= 82.0) & (iobs >= 10)
            ok = ok_a | ok_b
        elif fam == "pull_to_par_carry":
            # Discounted bonds (`mp <= max_px`, e.g. <= 99) with high YTW + positive complex momentum
            ok = base_ok & (t60 >= spec.get("min_t60", 0.005)) & (itr60 >= spec.get("min_itr60", 0.002))
        else:
            raise ValueError(fam)

        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue

        cp_s = cp[idx]; yp_s = yp[idx]; mp_s = mp[idx]; mfp_s = mfp[idx]; cpn_s = cpn[idx]
        v90_s = v90[idx]; ba_s = ba[idx]; t20_s = t20[idx]; t60_s = t60[idx]; itr60_s = itr60[idx]; ics_s = ics[idx]

        cost_drag = (ba_s + 0.25) / np.maximum(mp_s, 50.0)
        risk = np.maximum(v90_s, 0.006) + spec.get("dur_pen", 0.0015) * mfp_s

        if fam == "healthy_dip":
            sc = (cp_s - cost_drag - 0.8 * t20_s + 0.3 * itr60_s) / risk
        elif fam == "pull_to_par_carry":
            disc_yield = np.maximum(100.0 - mp_s, 0.0) / np.maximum(mp_s * mfp_s, 50.0)
            sc = (yp_s + 0.5 * disc_yield - cost_drag + 0.35 * np.clip(t60_s, 0.0, 0.08) + 0.25 * np.clip(itr60_s, 0.0, 0.08)) / risk
        else:
            cs_rv = np.clip(cp_s - ics_s, -0.015, 0.025)
            sc = (
                cp_s
                - cost_drag
                + spec.get("w_t60", 0.35) * np.clip(t60_s, -0.03, 0.08)
                + spec.get("w_itr60", 0.25) * np.clip(itr60_s, -0.03, 0.08)
                + spec.get("w_rv", 0.25) * cs_rv
            ) / risk

        if len(idx) > top_day:
            pi = np.argpartition(-sc, top_day)[:top_day]
            oi = pi[np.argsort(-sc[pi])]
        else:
            oi = np.argsort(-sc)

        sel = idx[oi]
        b_sub = bid_arr[s:e][sel]
        w_mult = 1.25 if (snapback and spec.get("snap_boost", False)) else 1.0
        daily_picks[ed_i] = [
            (six_list[int(b_sub[k])], float(ep[sel[k]]), float(dv_ed[sel[k]]), float(ba[sel[k]]), w_mult)
            for k in range(len(sel))
        ]

    sim_cfg = {
        "aum0": 10_000_000.0,
        "K": 80,
        "max_part": 0.20,
        "min_lot_usd": 50_000.0,
        "h": 0.125,
        "impact": 0.35,      # institutional TRACE impact on top of realized s_px/p_px + 2*0.125
        "min_hold": 30,
        "max_hold": 365,
        "min_mat_roll": 1.25,
        "mode": "central",
    }
    if sim_overrides:
        sim_cfg.update(sim_overrides)

    res = ile.run_portfolio_sim(bonds, daily_picks, IS_LO, IS_HI, IS_HI, macro_exit_days, sim_cfg)
    sb = res["stats_bid"]
    sm = res["stats_mid"]
    s1 = sub_stats(res["days"], res["nav_bid"], IS_LO, IS_MID)
    s2 = sub_stats(res["days"], res["nav_bid"], IS2_LO, IS_HI)
    rets = np.array([tr["ret"] for tr in res["trades"]]) if res["trades"] else np.zeros(1)
    print(
        f"{label:<36s} | BID {sb['cagr']*100:6.2f}% ShM {sb['sharpe_m']:5.2f} ShG {sb['sharpe_geltner']:5.2f} DD {sb['maxdd']*100:6.2f}% "
        f"| MID {sm['cagr']*100:6.2f}%/{sm['sharpe_m']:4.2f} "
        f"| IS1 {s1['cagr']*100:5.2f}%/{s1['sharpe_m']:4.2f} IS2 {s2['cagr']*100:5.2f}%/{s2['sharpe_m']:4.2f} "
        f"| N={len(res['trades']):4d} win={(rets>0).mean()*100:4.1f}% exp={res['expo'].mean()*100:4.1f}% ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return res


print("=== EXP 2A: ALPHA FAMILIES ON K=80 ($125k slots on $10M AUM, 20% part, h=0.125 + 0.35*sqrt(q/V)) ===", flush=True)
eval_spec("F1_carry_mom_base", {"family": "carry_mom", "quote_buf": 0.25})
eval_spec("F2_healthy_dip", {"family": "healthy_dip", "quote_buf": 0.25})
eval_spec("F3_pull_to_par_disc100", {"family": "pull_to_par_carry", "max_px": 100.0, "quote_buf": 0.25})
eval_spec("F4_pull_to_par_disc97", {"family": "pull_to_par_carry", "max_px": 97.0, "min_cs": 0.018, "quote_buf": 0.25})
eval_spec("F5_barbell_carry_dip", {"family": "barbell_carry_plus_dip", "quote_buf": 0.25})

print("\n=== EXP 2B: QUOTE-DISCIPLINE (`ep <= mp + quote_buf`) SENSITIVITY ===", flush=True)
for qb in [99.0, 0.50, 0.25, 0.00, -0.15, -0.30]:
    eval_spec(f"QB_buf_{qb:+.2f}", {"family": "pull_to_par_carry", "max_px": 100.0, "min_cs": 0.018, "quote_buf": qb})

print("\n=== EXP 2C: CREDIT SPREAD & MOMENTUM THRESHOLDS ===", flush=True)
for mcs, xcs in [(0.015, 0.08), (0.020, 0.10), (0.025, 0.12), (0.030, 0.15)]:
    eval_spec(f"CS_{mcs:.3f}_{xcs:.2f}", {"family": "pull_to_par_carry", "max_px": 100.0, "min_cs": mcs, "max_cs": xcs, "quote_buf": 0.00})

for mt60 in [-0.01, 0.00, 0.008, 0.015, 0.025]:
    eval_spec(f"MOM_t60_{mt60:+.3f}", {"family": "pull_to_par_carry", "max_px": 100.0, "min_cs": 0.020, "max_cs": 0.12, "min_t60": mt60, "min_itr60": max(mt60*0.5, 0.0), "quote_buf": 0.00})

print("\n=== EXP 2D: MACRO CREDIT STATE MACHINE + SNAPBACK + RATE DURATION ===", flush=True)
base_s = {"family": "pull_to_par_carry", "max_px": 100.0, "min_cs": 0.020, "max_cs": 0.12, "min_t60": 0.010, "min_itr60": 0.004, "quote_buf": 0.00}
eval_spec("REG_none", base_s)
eval_spec("REG_entry_only", {**base_s, "regime": "credit_cycle", "use_macro_exit": False})
eval_spec("REG_entry_plus_exit", {**base_s, "regime": "credit_cycle", "use_macro_exit": True})
eval_spec("REG_full_snapback_rate", {**base_s, "regime": "credit_cycle", "use_macro_exit": True, "snap_boost": True, "rate_mat": True})

print("\n=== EXP 2E: HOLDING HORIZON & SLOT COUNT K ===", flush=True)
best_s = {**base_s, "regime": "credit_cycle", "use_macro_exit": True, "snap_boost": True, "rate_mat": True}
for mh in [180, 270, 365, 455]:
    eval_spec(f"HOLD_{mh}d", best_s, {"max_hold": mh})
for k_val in [40, 60, 80, 100, 120]:
    eval_spec(f"SLOTS_K_{k_val}", best_s, {"K": k_val, "min_lot_usd": 35_000.0})
