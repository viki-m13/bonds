"""CCMQ live-faithful engine (see CCMQ_LIVE_PLAN.md §1).

Same strategy logic as ccmq_validate.py; adds fixed AUM, participation caps on
entry and exit, square-root price impact, multi-day exits, bid-price NAV marks,
a FRED regime with a publication lag, and the pre-registered I1-I3 options.

  python corps/research/ccmq_live.py is      # IS screen (LF-0 vs I1, I2, I3)
  python corps/research/ccmq_live.py oos '{"stage":true}'   # single OOS look
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "research"))
import engine2 as e2  # noqa: E402
import live_sim as ls  # noqa: E402
import ccmq_validate as C  # noqa: E402

IS_LO, IS_HI = C.IS_LO, C.IS_HI
OOS_LO, OOS_HI = C.OOS_LO, C.OOS_HI
EV_CACHE = ROOT / "data" / "_ccmq_ev.pkl"

LF0 = {**C.CCMQ_FROZEN, **C.CONVENTIONS["central"],
       "aum0": 10e6, "part": 0.20, "impact": 1.0, "max_exit_prints": 20,
       "mark": "bid", "regime": "fred_hy", "stage": False, "rate_overlay": False,
       "invvol": False}


def fred_series(name, lo, hi, lag=2):
    df = pd.read_csv(REPO / "data" / "fred" / f"{name}.csv")
    df.iloc[:, 1] = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    df = df.dropna()
    d = np.array([e2.D(str(x)[:10]) for x in df.iloc[:, 0]])
    v = df.iloc[:, 1].to_numpy(float)
    days = np.arange(lo - 200, hi + 1)
    s = pd.Series(np.nan, index=days)
    m = (d >= days[0]) & (d <= days[-1])
    s.loc[d[m]] = v[m]
    s = s.ffill()
    return {"days": days, "d0": int(days[0]),
            "ma10": s.rolling(10, min_periods=5).mean().shift(lag).to_numpy(),
            "ma120": s.rolling(120, min_periods=40).mean().shift(lag).to_numpy()}


def load_ev(bonds):
    if EV_CACHE.exists():
        return pickle.load(open(EV_CACHE, "rb"))
    ev = C.scan_ccmq_candidates(bonds, IS_LO, OOS_HI)
    pickle.dump(ev, open(EV_CACHE, "wb"))
    return ev


def exit_plan(b, ed, cfg, reg, end_day, thr, size_usd):
    """Signal day + execution across bid prints with participation cap and
    impact. Returns (xd, xp_net, kind, breach_day) or None."""
    c2 = dict(cfg)
    c2["mci_exit"] = thr
    c2["mci_fast"], c2["mci_slow"] = "ma10", "ma120"
    ex = C.plan_exit(b, ed, c2, reg, end_day)
    if ex is None:
        return None
    xd, xp, kind, bday = ex
    h = cfg["h"]
    if kind not in ("normal", "mci_exit"):
        return xd, max(xp - h, 0.01), kind, bday          # stale / gone: no impact model
    day = b["day"]
    pm = ~np.isnan(b["p_px"])
    p_day = day[pm]; p_px = b["p_px"][pm]
    dv = b.get("dv")
    k = int(np.searchsorted(p_day, xd))
    left = size_usd; proceeds_pts = 0.0; sold = 0.0; last = xd
    for n in range(cfg["max_exit_prints"]):
        if k + n >= len(p_day) or p_day[k + n] > end_day:
            break
        di = int(np.searchsorted(day, p_day[k + n]))
        vol = float(dv[di]) * 1e6 if dv is not None and di < len(day) and np.isfinite(dv[di]) else 0.0
        q = left if n == cfg["max_exit_prints"] - 1 else min(left, cfg["part"] * vol)
        if q <= 0:
            continue
        imp = cfg["impact"] * np.sqrt(q / vol) if vol > 0 else cfg["impact"]
        px = max(float(p_px[k + n]) - h - imp, 0.01)
        proceeds_pts += px * q; sold += q; left -= q; last = int(p_day[k + n])
        if left <= 1e-6:
            break
    if left > 1e-6:                                      # remainder at last price seen
        px = max(float(p_px[min(k + cfg["max_exit_prints"] - 1, len(p_px) - 1)]) - h - cfg["impact"], 0.01)
        proceeds_pts += px * left; sold += left
    return last, proceeds_pts / sold, kind, bday


def simulate(bonds, ev, reg, rate, cfg, d_lo, d_hi):
    K = int(cfg["K"]); h = cfg["h"]; dflt = cfg["dflt_px"]; cmode = cfg["cpn_mode"]
    days = np.arange(d_lo, d_hi + 1, dtype=np.int32)
    rf = e2.load_rf(days) / 365.0
    r0, rf_ = reg["d0"], reg
    cash = 1.0; nav_prev = 1.0
    open_pos = []; open_by_iss = {}; last_exit_bond = {}
    nav = np.zeros(len(days)); expo = np.zeros(len(days)); fills = []
    thrs = (1.06, 1.10) if cfg["stage"] else (cfg["mci_exit"],)
    for t_i, t in enumerate(days):
        ti = int(t)
        cash *= 1.0 + rf[t_i]
        still = []
        for p, path, s in open_pos:
            if p.xd <= ti:
                cash += p.units * path[-1]
            else:
                still.append((p, path, s))
        open_pos = still
        mi = ti - r0
        ratio = rf_["ma10"][mi] / rf_["ma120"][mi] if 0 <= mi < len(rf_["ma10"]) else np.nan
        allow = not (np.isfinite(ratio) and ratio > cfg["mci_gate"])
        max_mat = cfg["max_matf"]
        if cfg["rate_overlay"]:
            ri = ti - rate["d0"]
            if 0 <= ri < len(rate["ma10"]) and np.isfinite(rate["ma10"][ri]) and rate["ma10"][ri] - rate["ma120"][ri] > 0.30:
                max_mat = min(max_mat, 5.0)
        if allow and cash >= nav_prev / K * 0.5:
            cands = ev.get(ti)
            if cands:
                scored = []
                for (six, ep, p_prev, c_prev, m_prev, med_prev, cpn, ytm_prev, trend, vol90,
                     n90, dv_prev, dv_ed) in cands:
                    if not (cfg["min_px"] <= p_prev <= cfg["max_px"] and cfg["min_cs"] <= c_prev <= cfg["max_cs"]):
                        continue
                    if trend < cfg["min_trend"] or vol90 > cfg["max_vol"]:
                        continue
                    if not (cfg["min_matf"] <= m_prev <= max_mat) or n90 < cfg["min_n90"]:
                        continue
                    if ti - last_exit_bond.get(six, -10**9) < cfg["cooldown"]:
                        continue
                    if [x for x in open_by_iss.get(six[:6], []) if x > ti]:
                        continue
                    scored.append((C.ccmq_score(c_prev, ytm_prev, trend, vol90), six, ep, cpn, dv_ed, vol90))
                scored.sort(key=lambda x: x[0], reverse=True)
                added = 0
                for sc, six, ep, cpn, dv_ed, vol90 in scored:
                    if added >= cfg["max_new_day"]:
                        break
                    w = float(np.clip(0.03 / max(vol90, 1e-4), 0.5, 2.0)) if cfg["invvol"] else 1.0
                    size = min(nav_prev / K * w, cash)
                    if size < nav_prev / K * 0.25:
                        break
                    iss = six[:6]
                    if [x for x in open_by_iss.get(iss, []) if x > ti]:
                        continue
                    size_usd = size * cfg["aum0"]
                    vol_usd = dv_ed * 1e6
                    capped = cfg["part"] < 1e8
                    if capped and (vol_usd <= 0 or size_usd > cfg["part"] * vol_usd):
                        continue
                    b = bonds[six]
                    px_in = ep + h + (cfg["impact"] * np.sqrt(size_usd / vol_usd) if vol_usd > 0 else 0.0)
                    lots = []
                    for thr in thrs:
                        frac = 1.0 / len(thrs)
                        ex = exit_plan(b, ti, cfg, reg, d_hi, thr, size_usd * frac)
                        if ex is None:
                            lots = None
                            break
                        lots.append((frac, ex))
                    if not lots:
                        continue
                    mark_b = {"day": b["day"], "mid": b["p_px"] if cfg["mark"] == "bid" else b["mid"]}
                    last_x = 0
                    for frac, (xd, xp, kind, bday) in lots:
                        cstop = 10**9
                        if dflt > 0 and bday < 10**9:
                            cstop = ti if cmode == "none_if_breach" else bday
                        p = ls.Pos(six, ti, px_in, xd, xp, cpn, kind, w, cstop=cstop)
                        p.units = size * frac / px_in
                        path = ls.value_path(mark_b, p, ti, xd)
                        open_pos.append((p, path, ti)); fills.append(p)
                        last_x = max(last_x, xd)
                    cash -= size
                    open_by_iss[iss] = [last_x]
                    last_exit_bond[six] = last_x
                    added += 1
        v = cash + sum(p.units * path[ti - s] for p, path, s in open_pos)
        nav[t_i] = v; nav_prev = v
        expo[t_i] = (v - cash) / v if v > 0 else 0.0
    return {"days": days, "nav": nav, "expo": expo, "fills": fills}


def stats(res, lo=None, hi=None):
    d, n = res["days"], res["nav"]
    m = np.ones(len(d), bool)
    if lo is not None:
        m &= d >= lo
    if hi is not None:
        m &= d <= hi
    d, n = d[m], n[m] / n[m][0]
    ps = e2.perf_stats(d, n, np.concatenate([[0.0], n[1:] / n[:-1] - 1]))
    mr = pd.Series(n, pd.to_datetime(d, unit="D")).resample("ME").last().pct_change().dropna()
    rho = float(mr.autocorr(1)) if len(mr) > 12 else 0.0
    un = ((mr - rho * mr.shift(1)) / (1 - rho)).dropna()
    rfm = pd.Series(e2.load_rf(d) / 365, pd.to_datetime(d, unit="D"))
    rfm = ((1 + rfm).resample("ME").prod() - 1).reindex(un.index)
    ps["sharpe_unsmoothed"] = float(((un - rfm).mean() / (un - rfm).std()) * np.sqrt(12))
    ps["autocorr1"] = rho
    ps["expo"] = float(res["expo"][m].mean())
    fl = [p for p in res["fills"] if (lo is None or p.ed >= lo) and (hi is None or p.ed <= hi)]
    ps["n_lots"] = len(fl)
    ps["kinds"] = pd.Series([p.kind for p in fl]).value_counts().to_dict() if fl else {}
    return ps


def line(tag, ps):
    print(f"  {tag:34} cagr={ps['cagr']*100:+6.2f}% sh_m={ps['sharpe_m']:5.2f} sh_unsm={ps['sharpe_unsmoothed']:5.2f} "
          f"sh_a={ps['sharpe_a'] or 0:5.2f} dd={ps['maxdd']*100:6.1f}% expo={ps['expo']*100:3.0f}% lots={ps['n_lots']}", flush=True)


def setup():
    bonds = e2.load_cache()
    ev = load_ev(bonds)
    reg = {"fred_hy": fred_series("BAMLH0A0HYM2", IS_LO, OOS_HI),
           "panel": C.build_causal_mci(bonds, IS_LO, OOS_HI)}
    rate = fred_series("DGS10", IS_LO, OOS_HI)
    return bonds, ev, reg, rate


def run(bonds, ev, reg, rate, cfg, lo, hi):
    return simulate(bonds, ev, reg[cfg["regime"]], rate, cfg, lo, hi)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "is"
    bonds, ev, reg, rate = setup()
    out = {}
    if mode == "is":
        IS1 = (IS_LO, e2.D("2009-12-31")); IS2 = (e2.D("2010-01-01"), IS_HI)
        print("\n[engine walk, IS] old backtest -> live-faithful", flush=True)
        walk = [("old engine (panel regime, mid marks, no caps)", dict(regime="panel", mark="mid", part=1e9, impact=0.0, aum0=1.0)),
                ("+ FRED regime", dict(mark="mid", part=1e9, impact=0.0, aum0=1.0)),
                ("+ bid marks", dict(part=1e9, impact=0.0, aum0=1.0)),
                ("+ $10M, 20% caps, impact 1.0 (= LF-0)", {})]
        for tag, kw in walk:
            r = run(bonds, ev, reg, rate, {**LF0, **kw}, IS_LO, IS_HI)
            out[f"walk:{tag}"] = stats(r); line(tag, out[f"walk:{tag}"])
        print("\n[IS screen vs LF-0]", flush=True)
        for tag, kw in (("LF-0", {}), ("I1 staged exit", {"stage": True}),
                        ("I2 rate overlay", {"rate_overlay": True}), ("I3 inverse-vol", {"invvol": True})):
            r = run(bonds, ev, reg, rate, {**LF0, **kw}, IS_LO, IS_HI)
            o = {"IS": stats(r), "IS1": stats(r, *IS1), "IS2": stats(r, *IS2)}
            out[tag] = o
            line(tag + " IS", o["IS"]); line("   IS1 2003-09", o["IS1"]); line("   IS2 2010-15", o["IS2"])
        b0 = out["LF-0"]
        adm = []
        for tag in ("I1 staged exit", "I2 rate overlay", "I3 inverse-vol"):
            o = out[tag]
            ok = (o["IS"]["cagr"] > b0["IS"]["cagr"] and o["IS"]["sharpe_m"] > b0["IS"]["sharpe_m"]
                  and o["IS1"]["sharpe_m"] >= b0["IS1"]["sharpe_m"] and o["IS2"]["sharpe_m"] >= b0["IS2"]["sharpe_m"])
            print(f"  ADMIT {tag}: {ok}", flush=True)
            if ok:
                adm.append(tag)
        out["admitted"] = adm
        (ROOT / "research" / "ccmq_live_is.json").write_text(json.dumps(out, indent=1, default=float))
    else:
        combo = json.loads(sys.argv[2])
        print("\n[ONE-SHOT OOS]", flush=True)
        for tag, kw in (("LF-0", {}), ("combo " + json.dumps(combo), combo)):
            r = run(bonds, ev, reg, rate, {**LF0, **kw}, OOS_LO, OOS_HI)
            out[tag] = stats(r); line(tag, out[tag])
        print("\n[impact sensitivity, OOS, combo]", flush=True)
        for imp in (0.5, 2.0):
            r = run(bonds, ev, reg, rate, {**LF0, **combo, "impact": imp}, OOS_LO, OOS_HI)
            out[f"impact={imp}"] = stats(r); line(f"impact={imp}", out[f"impact={imp}"])
        print("\n[AUM, OOS, combo]", flush=True)
        for aum in (25e6, 100e6):
            r = run(bonds, ev, reg, rate, {**LF0, **combo, "aum0": aum}, OOS_LO, OOS_HI)
            out[f"aum={aum/1e6:.0f}m"] = stats(r); line(f"AUM ${aum/1e6:.0f}M", out[f"aum={aum/1e6:.0f}m"])
        (ROOT / "research" / "ccmq_live_oos.json").write_text(json.dumps(out, indent=1, default=float))
