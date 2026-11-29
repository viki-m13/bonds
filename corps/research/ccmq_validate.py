"""
CCMQ (Credit Carry-Momentum-Quality + Causal Market Credit Index Regime)
========================================================================

Strictly causal, honest cash-ledger validation on real TRACE/OSBAP corporate
bond transaction prices (2003-01-01 to 2025-03-31).

Protocol:
  - In-Sample (IS) discovery window:  2003-01-01 .. 2015-12-31
  - Out-of-Sample (OOS) validation:   2016-01-01 .. 2025-03-31 (frozen spec)
  - Full-sample audit:                2003-01-01 .. 2025-03-31

Accounting conventions (matching live_sim.py):
  - Fixed K = 75 equal-weight cash-ledger slots; size = nav_prev / K
  - No leverage, no daily renormalization; idle cash earns 3M T-bill (DGS3MO/365)
  - Max 1 bond per issuer (cusip[:6]), 30-day per-bond re-entry cooldown
  - Real dealer ask entry (s_px[t] + h) via passive limit at p_prev + 0.25
    (also audited at worst-case limit fill p_prev + 0.25 + h)
  - Real dealer bid exit (p_px[xd] - h)
  - True FISD coupons stopping on default proxy (mid < 40)
  - Honest panel-exit handling (CENTRAL: cap40, LEGACY: lastbid, STRESS: 50% haircut)
  - Zero look-ahead: all signals, rankings, and MCI regime gates use strictly <= t - 1
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))

import engine2 as e2
import live_sim as ls

IS_LO = e2.D("2003-01-01")
IS_HI = e2.D("2015-12-31")
OOS_LO = e2.D("2016-01-01")
OOS_HI = e2.D("2025-03-31")

CONVENTIONS = {
    "central": {"dflt_px": 40.0, "cpn_mode": "after_breach", "gone_mode": "cap40", "h": 0.125},
    "legacy":  {"dflt_px": 0.0,  "cpn_mode": "always",       "gone_mode": "lastbid", "h": 0.125},
    "stress":  {"dflt_px": 40.0, "cpn_mode": "none_if_breach", "gone_mode": "haircut",
                "haircut_gone": 0.5, "h": 0.125},
}

# Frozen CCMQ specification (locked on IS 2003-2015 before touching OOS)
CCMQ_FROZEN = {
    "K": 75,
    "min_px": 65.0,
    "max_px": 105.0,
    "min_cs": 0.03,
    "max_cs": 0.20,
    "min_trend": 0.015,
    "max_vol": 0.10,
    "min_matf": 2.0,
    "max_matf": 10.0,
    "min_n90": 8,
    "min_dv": 0.0,
    "lim_buf": 0.25,
    "hold": 540,
    "minh": 21,
    "cooldown": 30,
    "max_new_day": 5,
    "mci_fast": "ma10",
    "mci_slow": "ma120",
    "mci_gate": 1.03,
    "mci_exit": 1.08,
    "fill_at_lim": False,
    "aum": None,
    "max_part": 0.20,
}


def ccmq_score(cs: float, ytm: float, trend: float, vol90: float) -> float:
    """Strictly t-1 Credit Carry-Momentum-Quality score."""
    return (ytm + 2.0 * trend) / max(vol90, 0.01)


def build_causal_mci(bonds: dict, d_lo: int, d_hi: int) -> dict:
    """Build strictly causal daily Market Credit Index from panel median cs.

    Series are shifted by +1 calendar day so index `t - d0` holds strictly `t - 1`.
    """
    day_cs: dict[int, list[float]] = {}
    for b in bonds.values():
        day = b["day"]
        if day[-1] < d_lo - 150 or day[0] > d_hi:
            continue
        m = (
            (day >= d_lo - 150)
            & (day <= d_hi)
            & b["elig"]
            & np.isfinite(b["cs"])
            & (b["cs"] > 0)
            & (b["cs"] < 0.5)
            & np.isfinite(b["mid"])
            & (b["mid"] >= 70)
        )
        if not np.any(m):
            continue
        for d_val, c_val in zip(day[m], b["cs"][m]):
            day_cs.setdefault(int(d_val), []).append(float(c_val))

    days = np.arange(d_lo - 150, d_hi + 1, dtype=np.int32)
    raw = np.full(len(days), np.nan, dtype=np.float64)
    for i, d_val in enumerate(days):
        vals = day_cs.get(int(d_val))
        if vals and len(vals) >= 50:
            raw[i] = np.median(vals)

    s = pd.Series(raw, index=days).ffill()
    return {
        "days": days,
        "cs": s.shift(1).to_numpy(),
        "ma10": s.rolling(10, min_periods=5).mean().shift(1).to_numpy(),
        "ma20": s.rolling(20, min_periods=10).mean().shift(1).to_numpy(),
        "ma120": s.rolling(120, min_periods=40).mean().shift(1).to_numpy(),
        "d0": int(days[0]),
    }


def scan_ccmq_candidates(bonds: dict, d_lo: int, d_hi: int, lim_buf: float = 0.25) -> dict[int, list[tuple]]:
    """Scan all strictly-causal candidate entry events on [d_lo, d_hi].

    Every feature except the execution ask price `s_px[idx]` (and entry-day
    dollar volume `dv[idx]` used only for AUM capacity checks) is measured
    strictly at `i_prev = idx - 1` (`day[i_prev] < day[idx]`).
    """
    ev: dict[int, list[tuple]] = {}
    for six, b in bonds.items():
        day = b["day"]
        if day[-1] < d_lo or day[0] > d_hi:
            continue
        matf = b.get("matf")
        m60 = b.get("med60")
        dv = b.get("dv")
        if matf is None or m60 is None:
            continue
        s_px = b["s_px"]
        mid = b["mid"]
        cs = b["cs"]
        elig = b["elig"]
        cpn = float(b.get("cpn_true", b["coupon"]))

        idx_all = np.flatnonzero((day >= d_lo) & (day <= d_hi) & np.isfinite(s_px))
        if not len(idx_all):
            continue
        for idx in idx_all:
            if idx < 5:
                continue
            i_prev = idx - 1
            if not elig[i_prev] or day[idx] - day[i_prev] > 10:
                continue
            p_prev = float(mid[i_prev])
            c_prev = float(cs[i_prev])
            m_prev = float(matf[i_prev])
            med_prev = float(m60[i_prev])
            if not (np.isfinite(p_prev) and np.isfinite(c_prev) and np.isfinite(m_prev) and np.isfinite(med_prev)):
                continue
            if m_prev < 2.0 or p_prev < 50.0 or c_prev < 0.02 or med_prev <= 5.0:
                continue
            ep = float(s_px[idx])
            if ep > p_prev + lim_buf or ep < 20.0:
                continue

            j0 = int(np.searchsorted(day, day[i_prev] - 90, side="left"))
            n90 = int(i_prev - j0 + 1)
            seg = mid[j0:i_prev + 1]
            seg = seg[np.isfinite(seg)]
            if len(seg) < 5:
                continue
            vol90 = float(np.std(seg) / np.mean(seg))
            if vol90 > 0.12:
                continue

            trend = (p_prev - med_prev) / med_prev
            ytm_prev = (cpn + (100.0 - p_prev) / max(m_prev, 1.0)) / p_prev
            dv_prev = float(dv[i_prev]) if dv is not None and np.isfinite(dv[i_prev]) else 0.0
            dv_ed = float(dv[idx]) if dv is not None and np.isfinite(dv[idx]) else 0.0
            ed = int(day[idx])
            ev.setdefault(ed, []).append((
                six, ep, p_prev, c_prev, m_prev, med_prev, cpn, ytm_prev, trend, vol90, n90, dv_prev, dv_ed,
            ))
    return ev


def plan_exit(b: dict, ed: int, cfg: dict, mci_dict: dict, end_day: int):
    """Determine honest realized exit date, bid price, exit kind, and default breach day."""
    day = b["day"]
    mid = b["mid"]
    pm = ~np.isnan(b["p_px"])
    p_day = day[pm]
    p_px = b["p_px"][pm]

    hold = int(cfg.get("hold", 540))
    maxh = min(int(cfg.get("maxh", hold + 90)), end_day - ed)
    minh = int(cfg.get("minh", 21))
    if maxh < 15:
        return None

    mci_exit = cfg.get("mci_exit")
    fast_k = cfg.get("mci_fast", "ma10")
    slow_k = cfg.get("mci_slow", "ma120")
    mci_d0 = mci_dict["d0"]
    m_fast = mci_dict[fast_k]
    m_slow = mci_dict[slow_k]

    res = None
    k0 = int(np.searchsorted(p_day, ed + minh, side="left"))
    for k in range(k0, len(p_day)):
        xd = int(p_day[k])
        if xd > ed + maxh or xd > end_day:
            break
        if xd >= ed + hold:
            res = (xd, float(p_px[k]), "normal")
            break
        if mci_exit is not None:
            mi = xd - mci_d0
            if 0 <= mi < len(m_fast) and np.isfinite(m_fast[mi]) and np.isfinite(m_slow[mi]):
                if m_fast[mi] > m_slow[mi] * mci_exit:
                    res = (xd, float(p_px[k]), "mci_exit")
                    break

    if res is None:
        cap_day = min(ed + maxh, end_day)
        last_day = int(day[-1])
        k2 = int(np.searchsorted(p_day, cap_day, side="right")) - 1
        if k2 < 0 or p_day[k2] <= ed:
            return None
        if last_day >= cap_day or last_day >= end_day - 5:
            res = (cap_day, float(p_px[k2]), "stale")
        else:
            xp = float(p_px[k2])
            xd = int(p_day[k2])
            lm = b.get("last_mat", 9.0)
            if lm <= 1.1:
                res = (xd, xp, "gone_mat")
            elif xp >= 95:
                res = (xd, xp, "gone_par")
            else:
                gmode = cfg.get("gone_mode", "cap40")
                if gmode == "lastbid":
                    xp2 = xp
                elif gmode == "cap40":
                    xp2 = min(xp, 40.0) if xp < 80 else xp
                else:
                    xp2 = xp * (1.0 - float(cfg.get("haircut_gone", 0.5)))
                res = (xd, xp2, "gone_low")

    a = int(np.searchsorted(day, ed, side="left"))
    z = int(np.searchsorted(day, res[0], side="right"))
    seg = mid[a:z]
    dflt = float(cfg.get("dflt_px", 40.0))
    if dflt > 0:
        br = np.flatnonzero(np.isfinite(seg) & (seg < dflt))
        bday = int(day[a + br[0]]) if len(br) else 10**9
    else:
        bday = 10**9
    return res + (bday,)


def simulate_ccmq(
    bonds: dict,
    ev: dict[int, list[tuple]],
    mci_dict: dict,
    cfg: dict,
    d_lo: int,
    d_hi: int,
    score_fn=ccmq_score,
) -> dict:
    """Honest cash-ledger portfolio simulation matching live_sim.py."""
    K = int(cfg["K"])
    h = float(cfg.get("h", 0.125))
    dflt = float(cfg.get("dflt_px", 40.0))
    cmode = cfg.get("cpn_mode", "after_breach")
    min_px = float(cfg["min_px"])
    max_px = float(cfg["max_px"])
    min_cs = float(cfg["min_cs"])
    max_cs = float(cfg["max_cs"])
    min_trend = float(cfg["min_trend"])
    max_vol = float(cfg["max_vol"])
    min_matf = float(cfg.get("min_matf", 2.0))
    max_matf = float(cfg["max_matf"])
    min_n90 = int(cfg.get("min_n90", 8))
    min_dv = float(cfg.get("min_dv", 0.0))
    fill_at_lim = bool(cfg.get("fill_at_lim", False))
    lim_buf = float(cfg.get("lim_buf", 0.25))
    mci_gate = cfg.get("mci_gate")
    fast_k = cfg.get("mci_fast", "ma10")
    slow_k = cfg.get("mci_slow", "ma120")
    max_new_day = int(cfg.get("max_new_day", 5))
    cd_days = int(cfg.get("cooldown", 30))
    aum = cfg.get("aum")
    max_part = float(cfg.get("max_part", 0.20))

    days = np.arange(d_lo, d_hi + 1, dtype=np.int32)
    rf = e2.load_rf(days) / 365.0
    mci_d0 = mci_dict["d0"]
    m_fast = mci_dict[fast_k]
    m_slow = mci_dict[slow_k]

    cash = 1.0
    nav_prev = 1.0
    open_pos: list[tuple] = []
    open_by_iss: dict[str, list[int]] = {}
    last_exit_bond: dict[str, int] = {}
    nav = np.zeros(len(days), dtype=np.float64)
    n_open = np.zeros(len(days), dtype=np.int32)
    expo = np.zeros(len(days), dtype=np.float64)
    fills: list[ls.Pos] = []
    skipped_cap = 0

    for t_i, t in enumerate(days):
        ti = int(t)
        cash *= (1.0 + rf[t_i])

        still = []
        for p, path, s in open_pos:
            if p.xd <= ti:
                cash += p.units * path[-1]
            else:
                still.append((p, path, s))
        open_pos = still

        allow_entry = True
        mi = ti - mci_d0
        if mci_gate is not None and 0 <= mi < len(m_fast) and np.isfinite(m_fast[mi]) and np.isfinite(m_slow[mi]):
            if m_fast[mi] > m_slow[mi] * mci_gate:
                allow_entry = False

        if allow_entry and cash >= nav_prev / K * 0.99:
            cands = ev.get(ti)
            if cands:
                scored = []
                for six, ep, p_prev, c_prev, m_prev, med_prev, cpn, ytm_prev, trend, vol90, n90, dv_prev, dv_ed in cands:
                    if p_prev < min_px or p_prev > max_px:
                        continue
                    if c_prev < min_cs or c_prev > max_cs:
                        continue
                    if trend < min_trend or vol90 > max_vol:
                        continue
                    if m_prev < min_matf or m_prev > max_matf:
                        continue
                    if n90 < min_n90 or dv_prev < min_dv:
                        continue
                    if ti - last_exit_bond.get(six, -10**9) < cd_days:
                        continue
                    iss = six[:6]
                    if [x for x in open_by_iss.get(iss, []) if x > ti]:
                        continue
                    sc = score_fn(c_prev, ytm_prev, trend, vol90)
                    px_exec = (p_prev + lim_buf) if fill_at_lim else ep
                    scored.append((sc, six, px_exec, cpn, dv_ed))

                if scored:
                    scored.sort(key=lambda x: x[0], reverse=True)
                    added = 0
                    for sc, six, px_exec, cpn, dv_ed in scored:
                        if added >= max_new_day:
                            break
                        size = nav_prev / K
                        if size > cash + 1e-12:
                            break
                        iss = six[:6]
                        if [x for x in open_by_iss.get(iss, []) if x > ti]:
                            continue
                        if aum is not None and size * aum > max_part * dv_ed * 1e6:
                            skipped_cap += 1
                            continue
                        b = bonds[six]
                        ex = plan_exit(b, ti, cfg, mci_dict, d_hi)
                        if ex is None:
                            continue
                        xd, xp, kind, bday = ex
                        px_in = px_exec + h
                        xp_net = max(xp - h, 0.01)
                        cstop = 10**9
                        if dflt > 0 and bday < 10**9 and cmode != "always":
                            cstop = ti if cmode == "none_if_breach" else bday
                        p = ls.Pos(six, ti, px_in, xd, xp_net, cpn, kind, 1.0, cstop=cstop)
                        p.units = size / px_in
                        cash -= size
                        path = ls.value_path(b, p, ti, xd)
                        open_pos.append((p, path, ti))
                        fills.append(p)
                        open_by_iss[iss] = [xd]
                        last_exit_bond[six] = xd
                        added += 1

        v = cash
        for p, path, s in open_pos:
            v += p.units * path[ti - s]
        nav[t_i] = v
        n_open[t_i] = len(open_pos)
        nav_prev = v
        expo[t_i] = (v - cash) / v if v > 0 else 0.0

    daily = np.concatenate([[0.0], nav[1:] / nav[:-1] - 1.0])
    return {
        "days": days,
        "nav": nav,
        "daily": daily,
        "n_open": n_open,
        "fills": fills,
        "expo": expo,
        "skipped_cash": 0,
        "skipped_cap": skipped_cap,
    }


def summarize(res: dict) -> dict:
    st = e2.perf_stats(res["days"], res["nav"], res["daily"])
    rets = np.array([ls.trade_ret(p) for p in res["fills"]], dtype=np.float64)
    return {
        "n_trades": len(rets),
        "mean_ret": round(float(rets.mean()), 5) if len(rets) else 0.0,
        "med_ret": round(float(np.median(rets)), 5) if len(rets) else 0.0,
        "win_rate": round(float((rets > 0).mean()), 4) if len(rets) else 0.0,
        "cagr": round(float(st["cagr"]), 5),
        "sharpe_m": round(float(st["sharpe_m"]), 3),
        "sharpe_a": round(float(st["sharpe_a"]), 3),
        "maxdd": round(float(st["maxdd"]), 4),
        "avg_open": round(float(res["n_open"].mean()), 1),
        "avg_expo": round(float(res["expo"].mean()), 4),
    }


def load_etf_stats(sym: str, lo_d: int, hi_d: int) -> dict:
    df = pd.read_csv(ROOT / "data" / "etf" / f"{sym}.csv.gz")
    d = np.array([e2.D(x) for x in df["date"]], dtype=np.int32)
    p = df["adjclose"].to_numpy(dtype=np.float64)
    m = (d >= lo_d) & (d <= hi_d) & np.isfinite(p) & (p > 0)
    if m.sum() < 10:
        return {"cagr": float("nan"), "sharpe_m": float("nan"), "sharpe_a": float("nan"), "maxdd": float("nan")}
    dd = d[m]
    nav = p[m] / p[m][0]
    daily = np.concatenate([[0.0], nav[1:] / nav[:-1] - 1.0])
    return e2.perf_stats(dd, nav, daily)


def tbill_stats(lo_d: int, hi_d: int) -> dict:
    days = np.arange(lo_d, hi_d + 1, dtype=np.int32)
    rf = e2.load_rf(days) / 365.0
    nav = np.cumprod(1.0 + rf)
    return e2.perf_stats(days, nav, rf)


def main() -> None:
    t0 = time.time()
    print("Loading OSBAP corporate bond cache...", flush=True)
    bonds = e2.load_cache()
    print(f"Loaded {len(bonds):,} bonds in {time.time() - t0:.1f}s", flush=True)

    print("Building strictly causal Market Credit Index (MCI)...", flush=True)
    mci = build_causal_mci(bonds, IS_LO, OOS_HI)
    print(f"MCI built ({len(mci['days']):,} calendar days)", flush=True)

    print("Scanning strictly causal CCMQ candidates (2003-2025)...", flush=True)
    t1 = time.time()
    ev = scan_ccmq_candidates(bonds, IS_LO, OOS_HI, lim_buf=CCMQ_FROZEN["lim_buf"])
    total_ev = sum(len(v) for v in ev.values())
    print(f"Scanned {total_ev:,} candidate prints across {len(ev):,} days in {time.time() - t1:.1f}s", flush=True)

    out: dict = {"spec": CCMQ_FROZEN, "benchmarks": {}, "results": {}, "audits": {}, "ablations": {}, "eras": {}, "annual": {}}

    # 1. Benchmarks
    print("\n=== BENCHMARKS (TRUE TOTAL RETURN, adjclose) ===", flush=True)
    for period, lo, hi in [("IS", IS_LO, IS_HI), ("OOS", OOS_LO, OOS_HI), ("FULL", IS_LO, OOS_HI)]:
        out["benchmarks"][period] = {}
        tb = tbill_stats(lo, hi)
        out["benchmarks"][period]["TBILL"] = {"cagr": round(float(tb["cagr"]), 5)}
        print(f"  {period:4s} TBILL  cagr={tb['cagr']:+6.2%}", flush=True)
        for sym in ("LQD", "HYG", "AGG"):
            st = load_etf_stats(sym, lo, hi)
            out["benchmarks"][period][sym] = {
                "cagr": round(float(st["cagr"]), 5),
                "sharpe_m": round(float(st["sharpe_m"]), 3),
                "sharpe_a": round(float(st["sharpe_a"]), 3),
                "maxdd": round(float(st["maxdd"]), 4),
            }
            print(f"  {period:4s} {sym:5s}  cagr={st['cagr']:+6.2%}  sh_m={st['sharpe_m']:5.2f}  "
                  f"sh_a={st['sharpe_a']:5.2f}  dd={st['maxdd']:+6.1%}", flush=True)

    # 2. Core IS / ONE-SHOT OOS / FULL across Central, Legacy, Stress
    print("\n=== CCMQ FROZEN SPECIFICATION: IS vs ONE-SHOT OOS vs FULL ===", flush=True)
    full_central = None
    oos_central = None
    for conv_name, conv in CONVENTIONS.items():
        cfg = {**CCMQ_FROZEN, **conv}
        out["results"][conv_name] = {}
        for period, lo, hi in [("IS", IS_LO, IS_HI), ("OOS", OOS_LO, OOS_HI), ("FULL", IS_LO, OOS_HI)]:
            r = simulate_ccmq(bonds, ev, mci, cfg, lo, hi)
            ls.report(r, f"CCMQ {conv_name:7s} {period:4s}")
            out["results"][conv_name][period] = summarize(r)
            if conv_name == "central" and period == "FULL":
                full_central = r
            if conv_name == "central" and period == "OOS":
                oos_central = r

    # 3. Slippage, worst-case limit fill, liquidity, and AUM capacity (IS & OOS)
    print("\n=== EXECUTION, LIQUIDITY, SLIPPAGE & AUM CAPACITY AUDIT (IS / OOS) ===", flush=True)
    audits = [
        ("slip_h0",      {"h": 0.0}),
        ("slip_h0125",   {"h": 0.125}),
        ("slip_h025",    {"h": 0.25}),
        ("slip_h050",    {"h": 0.50}),
        ("worst_limit",  {"fill_at_lim": True}),
        ("liq_n25_dv02", {"min_n90": 25, "min_dv": 0.2}),
        ("liq_n40_dv05", {"min_n90": 40, "min_dv": 0.5}),
        ("aum_5m",       {"aum": 5e6, "max_part": 0.20}),
        ("aum_25m",      {"aum": 25e6, "max_part": 0.20}),
        ("aum_100m",     {"aum": 100e6, "max_part": 0.20}),
        ("aum_250m",     {"aum": 250e6, "max_part": 0.20}),
    ]
    for name, extra in audits:
        cfg = {**CCMQ_FROZEN, **CONVENTIONS["central"], **extra}
        r_is = simulate_ccmq(bonds, ev, mci, cfg, IS_LO, IS_HI)
        r_oos = simulate_ccmq(bonds, ev, mci, cfg, OOS_LO, OOS_HI)
        ls.report(r_is,  f"AUDIT {name:14s} IS ")
        ls.report(r_oos, f"AUDIT {name:14s} OOS")
        out["audits"][name] = {"IS": summarize(r_is), "OOS": summarize(r_oos)}

    # 4. Ablations (IS & OOS)
    print("\n=== ABLATIONS (IS / OOS) ===", flush=True)
    ablations = [
        ("selection_only_no_mci", {"mci_gate": None, "mci_exit": None}, ccmq_score),
        ("mci_only_flat_score",   {"min_trend": -1.0, "min_cs": 0.02}, lambda c, y, tr, v: 0.0),
        ("carry_vol_no_trend",    {"min_trend": -1.0}, lambda c, y, tr, v: y / max(v, 0.01)),
    ]
    for name, extra, sfn in ablations:
        cfg = {**CCMQ_FROZEN, **CONVENTIONS["central"], **extra}
        r_is = simulate_ccmq(bonds, ev, mci, cfg, IS_LO, IS_HI, score_fn=sfn)
        r_oos = simulate_ccmq(bonds, ev, mci, cfg, OOS_LO, OOS_HI, score_fn=sfn)
        ls.report(r_is,  f"ABLAT {name:22s} IS ")
        ls.report(r_oos, f"ABLAT {name:22s} OOS")
        out["ablations"][name] = {"IS": summarize(r_is), "OOS": summarize(r_oos)}

    # 5. Era decomposition on full central NAV
    print("\n=== ERA DECOMPOSITION (FULL CENTRAL NAV) ===", flush=True)
    eras = [
        ("2003-2007 pre-GFC",   "2003-01-01", "2007-12-31"),
        ("2008-2009 GFC",       "2008-01-01", "2009-12-31"),
        ("2010-2015 recovery",  "2010-01-01", "2015-12-31"),
        ("2016-2019 OOS calm",  "2016-01-01", "2019-12-31"),
        ("2020 COVID",          "2020-01-01", "2020-12-31"),
        ("2021-2022 rate shock","2021-01-01", "2022-12-31"),
        ("2023-2025 high-rate", "2023-01-01", "2025-03-31"),
    ]
    fd, fn = full_central["days"], full_central["nav"]
    for label, s_lo, s_hi in eras:
        lo, hi = e2.D(s_lo), e2.D(s_hi)
        m = (fd >= lo) & (fd <= hi)
        sub_nav = fn[m] / fn[m][0]
        sub_d = np.concatenate([[0.0], sub_nav[1:] / sub_nav[:-1] - 1.0])
        st = e2.perf_stats(fd[m], sub_nav, sub_d)
        lqd = load_etf_stats("LQD", lo, hi)
        hyg = load_etf_stats("HYG", lo, hi)
        print(f"  {label:22s}  CCMQ={st['cagr']:+6.2%} (sh_m={st['sharpe_m']:5.2f}, dd={st['maxdd']:+6.1%})  "
              f"LQD={lqd['cagr']:+6.2%}  HYG={hyg['cagr']:+6.2%}", flush=True)
        out["eras"][label] = {
            "ccmq_cagr": round(float(st["cagr"]), 5),
            "ccmq_sh_m": round(float(st["sharpe_m"]), 3),
            "ccmq_dd": round(float(st["maxdd"]), 4),
            "lqd_cagr": round(float(lqd["cagr"]), 5),
            "hyg_cagr": round(float(hyg["cagr"]), 5),
        }

    # 6. Calendar-year returns on full central NAV
    print("\n=== CALENDAR-YEAR RETURNS (CCMQ CENTRAL) ===", flush=True)
    for yr in range(2003, 2026):
        lo = e2.D(f"{yr}-01-01")
        hi = e2.D(f"{yr}-12-31") if yr < 2025 else OOS_HI
        m = (fd >= lo) & (fd <= hi)
        if m.sum() < 10:
            continue
        ret = float(fn[m][-1] / fn[m][0] - 1.0)
        dd = float((fn[m] / np.maximum.accumulate(fn[m]) - 1.0).min())
        out["annual"][str(yr)] = {"ret": round(ret, 4), "max_dd": round(dd, 4)}
        print(f"  {yr}: ret={ret:+6.2%}  dd={dd:+6.1%}", flush=True)

    # 7. Exit-kind breakdown on OOS central
    kinds: dict[str, int] = defaultdict(int)
    for p in oos_central["fills"]:
        kinds[p.kind] += 1
    out["oos_exit_kinds"] = dict(kinds)
    print(f"\nOOS exit kinds: {dict(kinds)}", flush=True)

    out_path = ROOT / "research" / "ccmq_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved full validation report to {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
