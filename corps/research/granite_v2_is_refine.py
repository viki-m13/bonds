"""Strictly In-Sample (2003-2015) refinement of the Quality Dislocation
cash-ledger strategy (GRANITE-Q):
  [1] Proportional cash sizing with strict minimum position size (min_pos_w >= 0.5% NAV,
      zero dust positions, zero leverage, T-bills on idle cash)
  [2] Quality x Maturity frontier with proportional cash sizing
  [3] Signal refinements: dislocation threshold, entry edge, issuer-curve G4, ETR ranking
  [4] Treasury-duration hedge test (short IEF, 2005-2015 IS)

ZERO OOS (2016+) data is touched.

Run:
  python corps/research/granite_v2_is_refine.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "research"))
import engine2 as e2  # noqa: E402
import live_sim as ls  # noqa: E402
from bedrock_v import build_cs_median  # noqa: E402
from granite_v2_is_alpha import build_macro_lookup, build_cands_alpha  # noqa: E402

IS_LO = e2.D("2003-01-01")
IS_HI = e2.D("2015-12-31")
IS1_HI = e2.D("2009-12-31")
IS2_LO = e2.D("2010-01-01")

CENTRAL = {
    "dflt_px": 40.0,
    "cpn_mode": "after_breach",
    "gone_mode": "cap40",
    "h": 0.125,
}


def load_repo_etf(ticker: str, days: np.ndarray) -> np.ndarray:
    p = REPO / "data" / "etfs" / f"{ticker}.csv"
    df = pd.read_csv(p)
    d = pd.to_datetime(df["Date"]).values.astype("datetime64[D]").astype(np.int64)
    px = df["Close"].to_numpy(dtype=np.float64)
    idx = np.clip(np.searchsorted(d, days, side="right") - 1, 0, len(px) - 1)
    return px[idx]


def simulate_prop(bonds, cands, cfg):
    """Honest cash-ledger simulator with proportional cash sizing:
      size = clip(cash / K_cash, min_pos_w * nav_prev, max_pos_w * nav_prev)
      skip if cash < min_pos_w * nav_prev (strictly zero dust positions, zero borrow).
    Also supports optional Treasury ETF duration hedge (e.g. short IEF scaled by
    portfolio weighted duration / 7.5).
    """
    K_cash = cfg.get("K_cash", 35.0)
    min_pos_w = cfg.get("min_pos_w", 0.005)
    max_pos_w = cfg.get("max_pos_w", 0.03)
    h = cfg.get("h", 0.125)
    fill = cfg.get("fill", "ask")
    dflt = cfg.get("dflt_px", 40.0)
    aum = cfg.get("aum")
    mpart = cfg.get("max_part", 0.2)
    hold_days = cfg.get("hold_days", 365)
    exit_mode = cfg.get("exit", "fixed")
    max_per_day = cfg.get("max_per_day", None)
    hedge_ticker = cfg.get("hedge_ticker", None)
    hedge_ratio = cfg.get("hedge_ratio", 0.0)  # fraction of duration-matched notional
    borrow_bps = cfg.get("borrow_bps", 25.0)
    hedge_tc_bps = cfg.get("hedge_tc_bps", 3.0)
    etf_dur = cfg.get("etf_dur", 7.5)

    if not cands:
        return None
    d0 = cfg.get("start_day", cands[0][0])
    d1 = min(max(c[0] for c in cands) + max(hold_days, 455) + 5, ls.PANEL_END + 455)
    days = np.arange(d0, d1 + 1)
    rf = e2.load_rf(days) / 365.0

    etf_px = load_repo_etf(hedge_ticker, days) if hedge_ticker else None
    etf_ret = np.concatenate([[0.0], etf_px[1:] / etf_px[:-1] - 1.0]) if etf_px is not None else None

    by_day = {}
    for c in cands:
        if c[0] >= d0:
            by_day.setdefault(c[0], []).append(c)

    cash = 1.0
    nav_prev = 1.0
    open_pos = []  # (Pos, path, start_day, est_dur)
    open_by_iss = {}
    last_exit_bond = {}
    nav = np.zeros(len(days))
    n_open = np.zeros(len(days), dtype=int)
    expo = np.zeros(len(days))
    fills = []
    skipped_cash = skipped_cap = 0
    prev_hedge_notional = 0.0

    for t_i, t in enumerate(days):
        cash *= (1.0 + rf[t_i])

        if etf_ret is not None and prev_hedge_notional > 0.0:
            cash += prev_hedge_notional * (-etf_ret[t_i] + rf[t_i] - (borrow_bps / 10000.0) / 365.0)

        still = []
        for p, path, s, dur in open_pos:
            if p.xd <= t:
                cash += p.units * path[-1]
            else:
                still.append((p, path, s, dur))
        open_pos = still

        entered_today = 0
        for ed, six, ep, lim, ii in by_day.get(t, []):
            if max_per_day is not None and entered_today >= max_per_day:
                break
            if ed - last_exit_bond.get(six, -10**9) < 30:
                continue
            b = bonds[six]
            iss = six[:6]
            cur = [x for x in open_by_iss.get(iss, []) if x > ed]
            open_by_iss[iss] = cur
            if cur:
                continue
            min_sz = nav_prev * min_pos_w
            if cash < min_sz:
                skipped_cash += 1
                continue
            raw_sz = cash / K_cash
            size = float(np.clip(raw_sz, min_sz, nav_prev * max_pos_w))
            if size > cash + 1e-12:
                size = cash
            if size < min_sz - 1e-12:
                skipped_cash += 1
                continue
            if aum is not None:
                dvi = np.searchsorted(b["day"], ed)
                dv = float(b["dv"][dvi]) if "dv" in b and dvi < len(b["day"]) and np.isfinite(b["dv"][dvi]) else 0.0
                if size * aum > mpart * dv * 1e6:
                    skipped_cap += 1
                    continue
            if exit_mode == "fixed":
                ex = ls.fixed_exit(b, ed, cfg, hold=hold_days)
            else:
                ex = ls.plan_exit(b, ed, cfg)
            if ex is None:
                continue
            xd, xp, kind, bday = ex
            px_in = (lim if fill == "limit" else ep) + h
            xp = max(xp - h, 0.01)
            cpn = float(b.get("cpn_true", b.get("coupon_inv", b["coupon"])))
            cmode = cfg.get("cpn_mode", "after_breach")
            cstop = 10**9
            if dflt > 0 and bday < 10**9:
                cstop = ed if cmode == "none_if_breach" else bday
            mf = float(b["matf"][ii]) if "matf" in b and np.isfinite(b["matf"][ii]) else float(b["mat"][ii])
            est_dur = min(max(mf, 1.0), 18.0) * 0.78
            p = ls.Pos(six, ed, px_in, xd, xp, cpn, kind, size / nav_prev, cstop=cstop)
            p.units = size / px_in
            cash -= size
            path = ls.value_path(b, p, ed, xd)
            open_pos.append((p, path, ed, est_dur))
            fills.append(p)
            entered_today += 1
            cur.append(xd)
            open_by_iss[iss] = cur
            last_exit_bond[six] = xd

        bond_val = 0.0
        dur_notional = 0.0
        for p, path, s, dur in open_pos:
            pv = p.units * path[t - s]
            bond_val += pv
            dur_notional += pv * dur
        v = cash + bond_val

        if etf_ret is not None and hedge_ratio > 0.0:
            target_hedge = min((dur_notional / etf_dur) * hedge_ratio, v * 1.5)
            if t_i % 5 == 0 or abs(target_hedge - prev_hedge_notional) > 0.05 * max(v, 1e-6):
                delta = abs(target_hedge - prev_hedge_notional)
                cash -= delta * (hedge_tc_bps / 10000.0)
                v = cash + bond_val
                prev_hedge_notional = target_hedge

        nav[t_i] = v
        n_open[t_i] = len(open_pos)
        nav_prev = v
        expo[t_i] = bond_val / v if v > 0 else 0.0

    daily = np.concatenate([[0.0], nav[1:] / nav[:-1] - 1.0])
    return {
        "days": days, "nav": nav, "daily": daily, "n_open": n_open,
        "fills": fills, "expo": expo, "skipped_cash": skipped_cash, "skipped_cap": skipped_cap,
    }


def eval_prop(bonds, cands, cfg, label, lo=IS_LO, hi=IS_HI + 455):
    r = simulate_prop(bonds, cands, {**CENTRAL, **cfg})
    if r is None:
        print(f"  {label:46} EMPTY", flush=True)
        return None
    full = ls.report(r, label, lo, hi)
    days, nav = r["days"], r["nav"]
    sub = {}
    for tag, a, z in (("IS1", lo, IS1_HI), ("IS2", IS2_LO, IS_HI + 365)):
        m = (days >= a) & (days <= z)
        if m.sum() > 60:
            dd_, nn = days[m], nav[m] / nav[m][0]
            ps = e2.perf_stats(dd_, nn, np.concatenate([[0.0], nn[1:] / nn[:-1] - 1]))
            sub[tag] = {"cagr": ps["cagr"], "sharpe_m": ps["sharpe_m"], "maxdd": ps["maxdd"]}
    print(f"      -> IS1: {sub.get('IS1',{}).get('cagr',0)*100:+5.2f}% sh={sub.get('IS1',{}).get('sharpe_m',0):4.2f} dd={sub.get('IS1',{}).get('maxdd',0)*100:5.1f}% | "
          f"IS2: {sub.get('IS2',{}).get('cagr',0)*100:+5.2f}% sh={sub.get('IS2',{}).get('sharpe_m',0):4.2f} dd={sub.get('IS2',{}).get('maxdd',0)*100:5.1f}%", flush=True)
    full["sub"] = sub
    return full


def main():
    bonds = e2.load_cache()
    issuers = {}
    for six in bonds:
        issuers.setdefault(six[:6], []).append(six)
    med = build_cs_median(bonds).to_dict()
    macro = build_macro_lookup()
    out = {}

    print("\n=== [1] Proportional Cash Sizing (min_pos>=0.5%, zero dust) on g1<=0.5 mat2-30 ETR ===", flush=True)
    c_q50 = build_cands_alpha(bonds, issuers, med, macro, IS_LO, IS_HI, disc=3.0, g1_max=0.5, rank_by="etr")
    for tag, cfg in [
        ("K_cash=25 min=0.5% max=3%", {"K_cash": 25, "min_pos_w": 0.005, "max_pos_w": 0.03}),
        ("K_cash=35 min=0.5% max=3%", {"K_cash": 35, "min_pos_w": 0.005, "max_pos_w": 0.03}),
        ("K_cash=50 min=0.5% max=3%", {"K_cash": 50, "min_pos_w": 0.005, "max_pos_w": 0.03}),
        ("K_cash=35 min=0.5% max=2%", {"K_cash": 35, "min_pos_w": 0.005, "max_pos_w": 0.02}),
        ("K_cash=35 min=0.75% max=3%", {"K_cash": 35, "min_pos_w": 0.0075, "max_pos_w": 0.03}),
        ("K_cash=35 min=0.5% max=3% cap3/d", {"K_cash": 35, "min_pos_w": 0.005, "max_pos_w": 0.03, "max_per_day": 3}),
        ("K_cash=35 min=0.5% max=3% cap5/d", {"K_cash": 35, "min_pos_w": 0.005, "max_pos_w": 0.03, "max_per_day": 5}),
    ]:
        out["1_" + tag] = eval_prop(bonds, c_q50, cfg, tag)

    print("\n=== [2] Quality x Maturity Frontier with Proportional Sizing (K_cash=35, min=0.5%, max=3%) ===", flush=True)
    prop_cfg = {"K_cash": 35, "min_pos_w": 0.005, "max_pos_w": 0.03}
    for tag, g1_max, max_matf, disc in [
        ("g1<=0.0 mat2-5 d>=2", 0.0, 5.0, 2.0),
        ("g1<=0.25 mat2-5 d>=2", 0.25, 5.0, 2.0),
        ("g1<=0.25 mat2-10 d>=2.5", 0.25, 10.0, 2.5),
        ("g1<=0.5 mat2-10 d>=2.5", 0.5, 10.0, 2.5),
        ("g1<=0.5 mat2-15 d>=3", 0.5, 15.0, 3.0),
        ("g1<=0.5 mat2-30 d>=3", 0.5, 30.0, 3.0),
        ("g1<=0.4 mat2-30 d>=3", 0.4, 30.0, 3.0),
        ("g1<=0.6 mat2-30 d>=3", 0.6, 30.0, 3.0),
        ("g1<=0.25 mat2-30 d>=3", 0.25, 30.0, 3.0),
    ]:
        cc = build_cands_alpha(bonds, issuers, med, macro, IS_LO, IS_HI, disc=disc, min_matf=2.0, max_matf=max_matf, g1_max=g1_max, rank_by="etr")
        out["2_" + tag] = eval_prop(bonds, cc, prop_cfg, tag)

    print("\n=== [3] Entry Edge & Dislocation Depth with Proportional Sizing (g1<=0.5 mat2-30) ===", flush=True)
    for tag, disc, min_edge in [
        ("d>=2.0 edge>=0.0", 2.0, 0.0),
        ("d>=2.5 edge>=0.0", 2.5, 0.0),
        ("d>=3.0 edge>=0.0", 3.0, 0.0),
        ("d>=3.0 edge>=0.5", 3.0, 0.5),
        ("d>=3.5 edge>=0.0", 3.5, 0.0),
        ("d>=4.0 edge>=0.0", 4.0, 0.0),
    ]:
        cc = build_cands_alpha(bonds, issuers, med, macro, IS_LO, IS_HI, disc=disc, min_matf=2.0, max_matf=30.0, g1_max=0.5, min_edge=min_edge, rank_by="etr")
        out["3_" + tag] = eval_prop(bonds, cc, prop_cfg, tag)

    print("\n=== [4] Treasury Duration Hedge (short IEF, 25bp borrow + 3bp TC, 2005-2015 IS) ===", flush=True)
    IS_05 = e2.D("2005-01-03")
    c_05 = [c for c in c_q50 if c[0] >= IS_05]
    for hr in (0.0, 0.35, 0.5, 0.75, 1.0):
        out[f"4_ief_h{hr}"] = eval_prop(
            bonds, c_05,
            {**prop_cfg, "start_day": IS_05, "hedge_ticker": "IEF", "hedge_ratio": hr, "borrow_bps": 25.0},
            f"g1<=0.5 mat2-30 + {hr:.2f}x dur-IEF hedge",
            lo=IS_05, hi=IS_HI + 455
        )

    p = ROOT / "research" / "granite_v2_is_refine.json"
    p.write_text(json.dumps(out, default=float, indent=1))
    print(f"\nWrote {p}", flush=True)


if __name__ == "__main__":
    main()
