"""Pre-registered One-Shot Out-of-Sample Validation of GRANITE-Q (Quality Dislocation).

All strategy rules were designed strictly on IS (2003-2015) and frozen prior to
evaluating any 2016-2025 OOS data. Reuses the exact honest cash-ledger engine
(`live_sim.py` / `granite_v2_is_design.py` / `granite_v2_is_refine.py`) and
central conventions (`dflt_px=40, cpn_mode="after_breach", gone_mode="cap40",
h=0.125 pt/side, zero borrowing, 1 bond/issuer, idle cash in 3M T-bills DGS3MO`).

Pre-registered strategies:
  1. GRANITE-Q (Primary):
       qv90 >= $1M, g1_res <= 0.50, matf in [2, 30], disc >= 3.0, ep <= prior_mid + 0.25,
       daily rank by Expected Total Return (ETR), fixed 365d hold, equal-weight K=75.
  2. GRANITE-Q-Mid (Intermediate Duration):
       qv90 >= $1M, g1_res <= 0.50, matf in [2, 10], disc >= 2.5, ep <= prior_mid + 0.25,
       daily rank by ETR, fixed 365d hold, equal-weight K=60.
  3. GRANITE-Q-Short (Defensive Short-Duration IG):
       qv90 >= $1M, g1_res <= 0.25, matf in [2, 7], disc >= 2.0, ep <= prior_mid + 0.25,
       daily rank by ETR, fixed 365d hold, proportional cash sizing (K_cash=25, 0.5%-3%).

Baselines on identical dates & cash-ledger conventions:
  - BEDROCK-V (original G1>=0, mat<=5, recovery exit, K=50)
  - BEDROCK-V P3 (original G1>=0, mat<=5, fixed 365d hold, K=50)
  - LQD (iShares IG Corporate Bond ETF, total return)
  - AGG (iShares Core US Aggregate Bond ETF, total return)

Run:
  python corps/research/granite_q_validate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import engine2 as e2  # noqa: E402
import live_sim as ls  # noqa: E402
from bedrock_v import build_cs_median  # noqa: E402
from granite_v2_is_alpha import build_macro_lookup, build_cands_alpha  # noqa: E402
from granite_v2_is_design import simulate_v2, load_etf_daily  # noqa: E402
from granite_v2_is_refine import simulate_prop  # noqa: E402

IS_LO, IS_HI = e2.D("2003-01-01"), e2.D("2015-12-31")
OOS_LO, OOS_HI = e2.D("2016-01-01"), ls.PANEL_END - 455
FULL_LO, FULL_HI = IS_LO, OOS_HI

CENTRAL = dict(dflt_px=40.0, cpn_mode="after_breach", gone_mode="cap40", h=0.125)
LEGACY = dict(dflt_px=40.0, cpn_mode="legacy", gone_mode="legacy", h=0.125)
STRESS = dict(dflt_px=25.0, cpn_mode="none_if_breach", gone_mode="cap40", h=0.125)


def etf_stats(ticker: str, lo: int, hi: int) -> dict:
    days = np.arange(lo, hi + 1)
    px = load_etf_daily(ticker, days)
    nav = px / px[0]
    daily = np.concatenate([[0.0], nav[1:] / nav[:-1] - 1.0])
    ps = e2.perf_stats(days, nav, daily)
    return {
        "cagr": ps["cagr"],
        "sharpe_m": ps["sharpe_m"],
        "sharpe_a": ps["sharpe_a"],
        "maxdd": ps["maxdd"],
        "vol_m": ps.get("vol_m"),
        "days": days,
        "nav": nav,
        "daily": daily,
    }


def summarize(res: dict, label: str, lo: int | None = None, hi: int | None = None) -> dict:
    days, nav, daily = res["days"], res["nav"], res["daily"]
    m = np.ones(len(days), bool)
    if lo is not None:
        m &= days >= lo
    if hi is not None:
        m &= days <= hi
    dd_, nn = days[m], nav[m] / nav[m][0]
    ps = e2.perf_stats(dd_, nn, np.concatenate([[0.0], nn[1:] / nn[:-1] - 1.0]))
    fl = [p for p in res["fills"] if (lo is None or p.ed >= lo) and (hi is None or p.ed <= hi)]
    r = np.array([ls.trade_ret(p) for p in fl]) if fl else np.array([np.nan])
    kinds = pd.Series([p.kind for p in fl]).value_counts(normalize=True).round(3).to_dict() if fl else {}
    out = {
        "n": len(fl),
        "mean": float(np.nanmean(r)),
        "med": float(np.nanmedian(r)),
        "win": float(np.nanmean(r > 0)),
        "cagr": ps["cagr"],
        "sharpe_m": ps["sharpe_m"],
        "sharpe_a": ps["sharpe_a"],
        "maxdd": ps["maxdd"],
        "vol_m": ps.get("vol_m"),
        "avg_open": float(res["n_open"][m].mean()),
        "expo": float(res["expo"][m].mean()),
        "kinds": kinds,
        "skipped_cash": int(res.get("skipped_cash", 0)),
        "skipped_cap": int(res.get("skipped_cap", 0)),
    }
    print(
        f"  {label:40} n={out['n']:5d} mean={out['mean']*100:+6.2f}% win={out['win']*100:4.0f}% "
        f"cagr={out['cagr']*100:+6.2f}% sh_m={out['sharpe_m']:5.2f} sh_a={out['sharpe_a'] or 0:5.2f} "
        f"dd={out['maxdd']*100:6.1f}% open={out['avg_open']:5.0f} expo={out['expo']*100:4.0f}%",
        flush=True,
    )
    return out


def yearly_returns(days: np.ndarray, nav: np.ndarray) -> dict[str, float]:
    dt = pd.to_datetime(days, unit="D")
    s = pd.Series(nav, index=dt).resample("YE").last()
    r = s.pct_change().dropna()
    return {str(idx.year): float(val) for idx, val in r.items()}


def era_stats(days: np.ndarray, nav: np.ndarray, daily: np.ndarray) -> dict:
    eras = [
        ("2004-2007 Pre-GFC", "2004-01-01", "2007-12-31"),
        ("2008-2009 GFC", "2008-01-01", "2009-12-31"),
        ("2010-2015 Post-GFC", "2010-01-01", "2015-12-31"),
        ("2016-2019 OOS Pre-COVID", "2016-01-01", "2019-12-31"),
        ("2020 COVID", "2020-01-01", "2020-12-31"),
        ("2021-2024 Rate Shock & Recov", "2021-01-01", "2024-12-31"),
    ]
    out = {}
    for name, a, b in eras:
        lo, hi = e2.D(a), e2.D(b)
        m = (days >= lo) & (days <= hi)
        if m.sum() < 60:
            continue
        sub_d = days[m]
        sub_n = nav[m] / nav[m][0]
        sub_r = np.concatenate([[0.0], sub_n[1:] / sub_n[:-1] - 1.0])
        ps = e2.perf_stats(sub_d, sub_n, sub_r)
        out[name] = {
            "cagr": ps["cagr"],
            "sharpe_m": ps["sharpe_m"],
            "maxdd": ps["maxdd"],
            "tot_ret": float(sub_n[-1] - 1.0),
        }
    return out


def main():
    bonds = e2.load_cache()
    issuers = {}
    for six in bonds:
        issuers.setdefault(six[:6], []).append(six)
    med = build_cs_median(bonds).to_dict()
    macro = build_macro_lookup()
    results: dict = {}

    # ------------------------------------------------------------------
    # 1. Head-to-head IS / OOS / FULL comparison
    # ------------------------------------------------------------------
    print("\n================ [1] HEAD-TO-HEAD: IS (2003-15) vs OOS (2016-25) vs FULL (2003-25) ================", flush=True)
    windows = [
        ("IS", IS_LO, IS_HI),
        ("OOS", OOS_LO, OOS_HI),
        ("FULL", FULL_LO, FULL_HI),
    ]
    results["head_to_head"] = {}
    full_navs = {}

    for wname, lo, hi in windows:
        lo_s = pd.Timestamp(lo, unit="D").strftime("%Y-%m-%d")
        hi_s = pd.Timestamp(hi, unit="D").strftime("%Y-%m-%d")
        print(f"\n--- Window: {wname} (entries {lo_s} to {hi_s}) ---", flush=True)
        wres = {}

        # Baseline BEDROCK-V candidates (exact live_sim.py definition: disc=3, mat<=5, G1>=0, cusip sort)
        c_bv = ls.candidates(bonds, issuers, med, lo, hi, disc=3.0, maxmat=5, g1_off=0.0)
        c_q = build_cands_alpha(bonds, issuers, med, macro, lo, hi, disc=3.0, min_matf=2.0, max_matf=30.0, g1_max=0.5, rank_by="etr")
        c_mid = build_cands_alpha(bonds, issuers, med, macro, lo, hi, disc=2.5, min_matf=2.0, max_matf=10.0, g1_max=0.5, rank_by="etr")
        c_sh = build_cands_alpha(bonds, issuers, med, macro, lo, hi, disc=2.0, min_matf=2.0, max_matf=7.0, g1_max=0.25, rank_by="etr")

        r_bv = ls.simulate(bonds, c_bv, {**CENTRAL, "K": 50, "tgt_frac": 0.99, "minh": 30})
        r_bvp3 = simulate_v2(bonds, c_bv, {**CENTRAL, "K": 50, "hold_days": 365})
        r_q = simulate_v2(bonds, c_q, {**CENTRAL, "K": 75, "hold_days": 365})
        r_mid = simulate_v2(bonds, c_mid, {**CENTRAL, "K": 60, "hold_days": 365})
        r_sh = simulate_prop(bonds, c_sh, {**CENTRAL, "K_cash": 25.0, "min_pos_w": 0.005, "max_pos_w": 0.03, "hold_days": 365})

        d_lo, d_hi = int(r_q["days"][0]), int(r_q["days"][-1])
        r_lqd = etf_stats("LQD", d_lo, d_hi)
        agg_lo = max(d_lo, e2.D("2003-10-01"))
        r_agg = etf_stats("AGG", agg_lo, d_hi)

        for name, r in [
            ("BEDROCK-V (orig recov K=50)", r_bv),
            ("BEDROCK-V P3 (fixed 1y K=50)", r_bvp3),
            ("GRANITE-Q (Full Curve K=75)", r_q),
            ("GRANITE-Q-Mid (2-10y K=60)", r_mid),
            ("GRANITE-Q-Short (2-7y Prop)", r_sh),
        ]:
            wres[name] = summarize(r, name)

        print(
            f"  {'BENCH LQD (IG Corp ETF)':40} {'':29} cagr={r_lqd['cagr']*100:+6.2f}% "
            f"sh_m={r_lqd['sharpe_m']:5.2f} sh_a={r_lqd['sharpe_a'] or 0:5.2f} dd={r_lqd['maxdd']*100:6.1f}%",
            flush=True,
        )
        print(
            f"  {'BENCH AGG (US Agg ETF)':40} {'':29} cagr={r_agg['cagr']*100:+6.2f}% "
            f"sh_m={r_agg['sharpe_m']:5.2f} sh_a={r_agg['sharpe_a'] or 0:5.2f} dd={r_agg['maxdd']*100:6.1f}%",
            flush=True,
        )
        wres["LQD"] = {k: v for k, v in r_lqd.items() if k not in ("days", "nav", "daily")}
        wres["AGG"] = {k: v for k, v in r_agg.items() if k not in ("days", "nav", "daily")}
        results["head_to_head"][wname] = wres

        if wname == "FULL":
            full_navs["GRANITE-Q"] = r_q
            full_navs["GRANITE-Q-Mid"] = r_mid
            full_navs["GRANITE-Q-Short"] = r_sh
            full_navs["BEDROCK-V"] = r_bv
            full_navs["BEDROCK-V-P3"] = r_bvp3
            full_navs["LQD"] = r_lqd
            full_navs["AGG"] = r_agg
        if wname == "IS":
            is_q_fills = r_q["fills"]
        if wname == "OOS":
            oos_q_fills = r_q["fills"]
            oos_mid_fills = r_mid["fills"]
            oos_sh_fills = r_sh["fills"]
            c_q_oos = c_q

    # ------------------------------------------------------------------
    # 2. Entry-excess cluster bootstrap (IS & OOS, exact live_sim.excess_test)
    # ------------------------------------------------------------------
    print("\n================ [2] ENTRY-EXCESS CLUSTER BOOTSTRAP (vs Random Same-Bond) ================", flush=True)
    ex_res = {}
    for tag, fl, lo, hi in [
        ("GRANITE-Q IS", is_q_fills, IS_LO, IS_HI),
        ("GRANITE-Q OOS", oos_q_fills, OOS_LO, OOS_HI),
        ("GRANITE-Q-Mid OOS", oos_mid_fills, OOS_LO, OOS_HI),
        ("GRANITE-Q-Short OOS", oos_sh_fills, OOS_LO, OOS_HI),
    ]:
        e = ls.excess_test(bonds, fl, CENTRAL, lo, hi)
        ex_res[tag] = e
        print(
            f"  {tag:24} n={e['n']:5d} sig={e['mean']*100:+6.2f}% "
            f"rnd={e['ctl_mean']*100:+6.2f}% excess={e['excess']*100:+6.2f}% p={e['p']:.4f}",
            flush=True,
        )
    results["entry_excess"] = ex_res

    # ------------------------------------------------------------------
    # 3. Default-convention, Slippage, and Capacity stress on OOS (GRANITE-Q)
    # ------------------------------------------------------------------
    print("\n================ [3] OOS STRESS TESTS (GRANITE-Q, 2016-2025) ================", flush=True)
    stress_res = {}

    print("  -- Default conventions --", flush=True)
    for tag, conv in [
        ("Legacy (optimistic)", LEGACY),
        ("Central (baseline)", CENTRAL),
        ("Harsh stress (25 rec, 0 cpn)", STRESS),
    ]:
        r = simulate_v2(bonds, c_q_oos, {**conv, "K": 75, "hold_days": 365})
        stress_res[f"default_{tag}"] = summarize(r, tag)

    print("  -- Slippage & execution --", flush=True)
    for tag, kw in [
        ("h=0.000 pt (mid)", dict(h=0.0)),
        ("h=0.125 pt (central)", dict(h=0.125)),
        ("h=0.250 pt (2x)", dict(h=0.25)),
        ("h=0.500 pt (4x harsh)", dict(h=0.50)),
    ]:
        r = simulate_v2(bonds, c_q_oos, {**CENTRAL, **kw, "K": 75, "hold_days": 365})
        stress_res[f"slip_{tag}"] = summarize(r, tag)

    print("  -- Capacity (20% daily TRACE volume cap) --", flush=True)
    for aum in [5e6, 25e6, 100e6, 250e6]:
        r = simulate_v2(bonds, c_q_oos, {**CENTRAL, "K": 75, "hold_days": 365, "aum": aum, "mpart": 0.20})
        tag = f"AUM=${int(aum/1e6)}M (20% ADV)"
        stress_res[f"cap_{int(aum/1e6)}M"] = summarize(r, tag)
    results["oos_stress"] = stress_res

    # ------------------------------------------------------------------
    # 4. Parameter-perturbation stability grid (OOS 2016-2025)
    # ------------------------------------------------------------------
    print("\n================ [4] PARAMETER STABILITY GRID (GRANITE-Q, OOS 2016-2025) ================", flush=True)
    stab = {}
    for g1m in [0.25, 0.40, 0.50, 0.60]:
        for disc in [2.5, 3.0, 3.5]:
            c_oos = build_cands_alpha(bonds, issuers, med, macro, OOS_LO, OOS_HI, disc=disc, min_matf=2.0, max_matf=30.0, g1_max=g1m, rank_by="etr")
            r = simulate_v2(bonds, c_oos, {**CENTRAL, "K": 75, "hold_days": 365})
            key = f"g1<={g1m:.2f}_d>={disc:.1f}"
            stab[key] = summarize(r, key)
    for K in [50, 75, 100]:
        r = simulate_v2(bonds, c_q_oos, {**CENTRAL, "K": K, "hold_days": 365})
        key = f"K={K}"
        stab[key] = summarize(r, key)
    results["oos_stability"] = stab

    # ------------------------------------------------------------------
    # 5. Era-by-era & Year-by-year breakdown (FULL 2003-2025)
    # ------------------------------------------------------------------
    print("\n================ [5] ERA-BY-ERA BREAKDOWN (FULL 2003-2025) ================", flush=True)
    eras_out = {}
    yearly_out = {}
    for name in ["GRANITE-Q", "GRANITE-Q-Mid", "GRANITE-Q-Short", "BEDROCK-V", "BEDROCK-V-P3", "LQD", "AGG"]:
        r = full_navs[name]
        eras_out[name] = era_stats(r["days"], r["nav"], r["daily"])
        yearly_out[name] = yearly_returns(r["days"], r["nav"])
    results["eras"] = eras_out
    results["yearly"] = yearly_out

    for era_name in eras_out["GRANITE-Q"]:
        row = f"  {era_name:30}"
        for sname in ["GRANITE-Q", "GRANITE-Q-Mid", "GRANITE-Q-Short", "BEDROCK-V-P3", "LQD"]:
            e = eras_out[sname].get(era_name, {})
            row += f" | {sname[:8]:8}:{e.get('cagr',0)*100:+5.1f}%({e.get('sharpe_m',0):+.2f})"
        print(row, flush=True)

    # ------------------------------------------------------------------
    # 6. Export weekly NAV series for web visualization
    # ------------------------------------------------------------------
    q_days = full_navs["GRANITE-Q"]["days"]
    dt = pd.to_datetime(q_days, unit="D")
    nav_df = pd.DataFrame({"date": dt, "GRANITE_Q": full_navs["GRANITE-Q"]["nav"]})
    for sname, col in [
        ("GRANITE-Q-Mid", "GRANITE_Q_MID"),
        ("GRANITE-Q-Short", "GRANITE_Q_SHORT"),
        ("BEDROCK-V", "BEDROCK_V"),
        ("BEDROCK-V-P3", "BEDROCK_V_P3"),
        ("LQD", "LQD"),
        ("AGG", "AGG"),
    ]:
        sr = full_navs[sname]
        idx = np.searchsorted(sr["days"], q_days, side="right") - 1
        vals = sr["nav"][np.clip(idx, 0, len(sr["nav"]) - 1)]
        nav_df[col] = vals / vals[0]
    weekly = nav_df.set_index("date").resample("W-FRI").last().dropna()
    results["weekly_nav"] = {
        "dates": [d.strftime("%Y-%m-%d") for d in weekly.index],
        **{col: [round(float(v), 5) for v in weekly[col].values] for col in weekly.columns},
    }

    p = ROOT / "research" / "granite_q_validation.json"
    p.write_text(json.dumps(results, default=float, indent=1))
    print(f"\nWrote {p}", flush=True)


if __name__ == "__main__":
    main()
