"""Pre-registered One-Shot Out-of-Sample Validation of GRANITE-Q (Quality Dislocation).

This script was written and committed strictly BEFORE evaluating any 2016-2025 OOS data.
All design choices were made solely on IS (2003-2015) in:
  - corps/research/granite_v2_diag.py
  - corps/research/granite_v2_is_screen.py
  - corps/research/granite_v2_is_design.py
  - corps/research/granite_v2_is_alpha.py
  - corps/research/granite_v2_is_refine.py
  - corps/research/granite_v2_is_final_screen.py

Pre-registered strategies (all evaluated under live_sim.py honest cash-ledger central
conventions: dflt_px=40, cpn_mode="after_breach", gone_mode="cap40", h=0.125 pt/side,
zero borrowing, 1 bond per issuer, idle cash in 3M T-bills DGS3MO):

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

IS_LO, IS_HI = e2.D("2003-01-01"), e2.D("2015-12-31")
OOS_LO, OOS_HI = e2.D("2016-01-01"), ls.PANEL_END - 455  # 2023-12-31 entries -> 2025-03-31 end
FULL_LO, FULL_HI = IS_LO, OOS_HI

CENTRAL = dict(dflt_px=40.0, cpn_mode="after_breach", gone_mode="cap40", h=0.125)
LEGACY = dict(dflt_px=40.0, cpn_mode="legacy", gone_mode="legacy", h=0.125)
STRESS = dict(dflt_px=25.0, cpn_mode="zero_all", gone_mode="cap40", h=0.125)


def load_etf_daily(ticker: str, days: np.ndarray) -> np.ndarray:
    df = pd.read_csv(ROOT.parent / "data" / "etfs" / f"{ticker}.csv")
    d = pd.to_datetime(df["date"]).values.astype("datetime64[D]").astype(np.int64)
    p = df["adj_close"].values.astype(np.float64)
    idx = np.searchsorted(d, days, side="right") - 1
    return p[np.clip(idx, 0, len(p) - 1)]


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
        "vol_m": ps["vol_m"],
        "days": days,
        "nav": nav,
        "daily": daily,
    }


def build_cands_q(
    bonds: dict,
    med: dict,
    lo: int,
    hi: int,
    *,
    disc: float = 3.0,
    min_matf: float = 2.0,
    max_matf: float = 30.0,
    g1_max: float | None = 0.5,
    g1_min: float | None = None,
    min_qv: float = 1_000_000.0,
    max_above_prior: float = 0.25,
    rank_by: str = "etr",
) -> list[dict]:
    """Build candidate entries strictly from backward-looking observable fields."""
    out = []
    for six, b in bonds.items():
        d = b["d"]
        p = b["p"]
        m = b["med60"]
        qv = b["qv90"]
        matf = b["matf"]
        cs = b["cs"]
        cpn = b["cpn_true"]
        n = len(d)
        if n < 2:
            continue
        i0 = int(np.searchsorted(d, lo))
        i1 = int(np.searchsorted(d, hi, side="right"))
        for i in range(max(1, i0), min(i1, n - 1)):
            if not (qv[i] >= min_qv and m[i] > 0):
                continue
            mf = float(matf[i])
            if not (min_matf <= mf <= max_matf):
                continue
            depth = float(m[i] - p[i])
            if depth < disc:
                continue
            cs_i = float(cs[i])
            if not (np.isfinite(cs_i) and cs_i > 0):
                continue
            bkt = 0 if mf <= 3 else (1 if mf <= 5 else (2 if mf <= 10 else 3))
            mval = med.get((int(d[i]), bkt), np.nan)
            if not np.isfinite(mval):
                continue
            g1_res = float(np.log(cs_i) - mval)
            if g1_max is not None and g1_res > g1_max:
                continue
            if g1_min is not None and g1_res < g1_min:
                continue
            ep = float(p[i + 1])
            prior_mid = float(p[i])
            if ep > prior_mid + max_above_prior:
                continue
            c_i = float(cpn[i + 1]) if np.isfinite(cpn[i + 1]) else 5.0
            cy = c_i / max(ep, 20.0)
            p2p = (100.0 - ep) / max(ep * max(mf, 1.0), 10.0)
            edge = (prior_mid - ep) / max(ep, 20.0)
            disl = (float(m[i]) - ep) / max(ep, 20.0)
            etr = cy + p2p + edge + 0.5 * disl
            out.append({
                "six": six,
                "issuer": six[:6],
                "sig_i": i,
                "ent_i": i + 1,
                "sig_d": int(d[i]),
                "ent_d": int(d[i + 1]),
                "ep": ep,
                "prior_mid": prior_mid,
                "med60": float(m[i]),
                "depth": depth,
                "matf": mf,
                "g1_res": g1_res,
                "etr": etr,
                "dv": float(b["dv"][i + 1]),
            })
    if rank_by == "etr":
        out.sort(key=lambda c: (c["ent_d"], -c["etr"], c["six"]))
    elif rank_by == "cusip":
        out.sort(key=lambda c: (c["ent_d"], c["six"]))
    return out


def simulate_fixed_k(
    bonds: dict,
    cands: list[dict],
    *,
    K: int = 75,
    hold_days: int = 365,
    dflt_px: float = 40.0,
    cpn_mode: str = "after_breach",
    gone_mode: str = "cap40",
    h: float = 0.125,
    max_vol_frac: float | None = None,
    aum0: float = 1e6,
    limit_fill: bool = False,
    exit_mode: str = "fixed",
) -> dict:
    """Honest cash-ledger simulator: equal-weight 1/K slots, zero borrowing, T-bill idle cash."""
    if not cands:
        return {"n": 0}
    by_day: dict[int, list[dict]] = {}
    for c in cands:
        by_day.setdefault(c["ent_d"], []).append(c)

    first_d = min(by_day)
    last_d = max(c["ent_d"] for c in cands) + hold_days + 90
    last_d = min(last_d, ls.PANEL_END)
    days = np.arange(first_d, last_d + 1)
    n_days = len(days)
    rf = ls.tbill_daily(days)

    cash = aum0
    open_pos: list[dict] = []
    open_iss: set[str] = set()
    trades: list[dict] = []
    nav = np.empty(n_days)
    exp = np.empty(n_days)
    nopen = np.empty(n_days)

    for t, day in enumerate(days):
        cash *= (1.0 + rf[t])

        # Exits
        still = []
        for pos in open_pos:
            if pos["exit_d"] <= day:
                val = pos["notional"] * pos["exit_mult"]
                cash += val
                open_iss.discard(pos["issuer"])
                trades.append({
                    "six": pos["six"],
                    "issuer": pos["issuer"],
                    "ent_d": pos["ent_d"],
                    "exit_d": pos["exit_d"],
                    "ep": pos["ep"],
                    "matf": pos["matf"],
                    "g1_res": pos["g1_res"],
                    "ret": pos["exit_mult"] - 1.0,
                    "notional": pos["notional"],
                    "status": pos["status"],
                })
            else:
                still.append(pos)
        open_pos = still

        # Mark-to-market open positions
        pos_val = 0.0
        for pos in open_pos:
            pos_val += pos["notional"] * pos["path"][day - pos["ent_d"]]
        cur_nav = cash + pos_val

        # Entries
        for c in by_day.get(int(day), ()):
            if c["issuer"] in open_iss:
                continue
            target = cur_nav / K
            if cash < target * 0.999:
                break
            notional = min(target, cash)
            if max_vol_frac is not None:
                cap = max_vol_frac * max(c["dv"], 0.0)
                if cap < target * 0.1:
                    continue
                notional = min(notional, cap)
            if notional <= 0:
                continue
            b = bonds[c["six"]]
            ep_eff = c["prior_mid"] if limit_fill else c["ep"]
            if exit_mode == "recovery":
                ex_d, ex_p, status = ls.recovery_exit(b, c["ent_i"], c["med60"], dflt_px, gone_mode)
            else:
                ex_d, ex_p, status = ls.fixed_exit(b, c["ent_i"], hold_days, dflt_px, gone_mode)
            path, final_mult = ls.value_path(b, c["ent_i"], ep_eff, ex_d, ex_p, status, h, cpn_mode)
            cash -= notional
            open_iss.add(c["issuer"])
            open_pos.append({
                "six": c["six"],
                "issuer": c["issuer"],
                "ent_d": int(day),
                "exit_d": ex_d,
                "exit_mult": final_mult,
                "notional": notional,
                "path": path,
                "ep": ep_eff,
                "matf": c["matf"],
                "g1_res": c["g1_res"],
                "status": status,
            })

        pos_val = sum(pos["notional"] * pos["path"][day - pos["ent_d"]] for pos in open_pos)
        nav[t] = (cash + pos_val) / aum0
        exp[t] = pos_val / max(cash + pos_val, 1e-9)
        nopen[t] = len(open_pos)

    daily = np.concatenate([[0.0], nav[1:] / nav[:-1] - 1.0])
    ps = e2.perf_stats(days, nav, daily)
    rets = np.array([tr["ret"] for tr in trades]) if trades else np.array([0.0])
    statuses = pd.Series([tr["status"] for tr in trades]).value_counts().to_dict() if trades else {}
    return {
        "n": len(trades),
        "mean": float(rets.mean()),
        "med": float(np.median(rets)),
        "win": float((rets > 0).mean()),
        "cagr": ps["cagr"],
        "sharpe_m": ps["sharpe_m"],
        "sharpe_a": ps["sharpe_a"],
        "maxdd": ps["maxdd"],
        "vol_m": ps["vol_m"],
        "avg_open": float(nopen.mean()),
        "avg_exp": float(exp.mean()),
        "statuses": statuses,
        "days": days,
        "nav": nav,
        "daily": daily,
        "trades": trades,
    }


def simulate_prop(
    bonds: dict,
    cands: list[dict],
    *,
    K_cash: float = 25.0,
    min_pos_w: float = 0.005,
    max_pos_w: float = 0.03,
    hold_days: int = 365,
    dflt_px: float = 40.0,
    cpn_mode: str = "after_breach",
    gone_mode: str = "cap40",
    h: float = 0.125,
    max_vol_frac: float | None = None,
    aum0: float = 1e6,
) -> dict:
    """Honest cash-ledger simulator with proportional cash sizing (zero dust, zero borrowing)."""
    if not cands:
        return {"n": 0}
    by_day: dict[int, list[dict]] = {}
    for c in cands:
        by_day.setdefault(c["ent_d"], []).append(c)

    first_d = min(by_day)
    last_d = max(c["ent_d"] for c in cands) + hold_days + 90
    last_d = min(last_d, ls.PANEL_END)
    days = np.arange(first_d, last_d + 1)
    n_days = len(days)
    rf = ls.tbill_daily(days)

    cash = aum0
    open_pos: list[dict] = []
    open_iss: set[str] = set()
    trades: list[dict] = []
    nav = np.empty(n_days)
    exp = np.empty(n_days)
    nopen = np.empty(n_days)

    for t, day in enumerate(days):
        cash *= (1.0 + rf[t])
        still = []
        for pos in open_pos:
            if pos["exit_d"] <= day:
                val = pos["notional"] * pos["exit_mult"]
                cash += val
                open_iss.discard(pos["issuer"])
                trades.append({
                    "six": pos["six"],
                    "issuer": pos["issuer"],
                    "ent_d": pos["ent_d"],
                    "exit_d": pos["exit_d"],
                    "ep": pos["ep"],
                    "matf": pos["matf"],
                    "g1_res": pos["g1_res"],
                    "ret": pos["exit_mult"] - 1.0,
                    "notional": pos["notional"],
                    "status": pos["status"],
                })
            else:
                still.append(pos)
        open_pos = still

        pos_val = sum(pos["notional"] * pos["path"][day - pos["ent_d"]] for pos in open_pos)
        cur_nav = cash + pos_val

        for c in by_day.get(int(day), ()):
            if c["issuer"] in open_iss:
                continue
            min_n = min_pos_w * cur_nav
            if cash < min_n:
                break
            max_n = max_pos_w * cur_nav
            notional = min(max(cash / K_cash, min_n), max_n, cash)
            if max_vol_frac is not None:
                cap = max_vol_frac * max(c["dv"], 0.0)
                if cap < min_n * 0.2:
                    continue
                notional = min(notional, cap)
            if notional <= 0:
                continue
            b = bonds[c["six"]]
            ex_d, ex_p, status = ls.fixed_exit(b, c["ent_i"], hold_days, dflt_px, gone_mode)
            path, final_mult = ls.value_path(b, c["ent_i"], c["ep"], ex_d, ex_p, status, h, cpn_mode)
            cash -= notional
            open_iss.add(c["issuer"])
            open_pos.append({
                "six": c["six"],
                "issuer": c["issuer"],
                "ent_d": int(day),
                "exit_d": ex_d,
                "exit_mult": final_mult,
                "notional": notional,
                "path": path,
                "ep": c["ep"],
                "matf": c["matf"],
                "g1_res": c["g1_res"],
                "status": status,
            })

        pos_val = sum(pos["notional"] * pos["path"][day - pos["ent_d"]] for pos in open_pos)
        nav[t] = (cash + pos_val) / aum0
        exp[t] = pos_val / max(cash + pos_val, 1e-9)
        nopen[t] = len(open_pos)

    daily = np.concatenate([[0.0], nav[1:] / nav[:-1] - 1.0])
    ps = e2.perf_stats(days, nav, daily)
    rets = np.array([tr["ret"] for tr in trades]) if trades else np.array([0.0])
    statuses = pd.Series([tr["status"] for tr in trades]).value_counts().to_dict() if trades else {}
    return {
        "n": len(trades),
        "mean": float(rets.mean()),
        "med": float(np.median(rets)),
        "win": float((rets > 0).mean()),
        "cagr": ps["cagr"],
        "sharpe_m": ps["sharpe_m"],
        "sharpe_a": ps["sharpe_a"],
        "maxdd": ps["maxdd"],
        "vol_m": ps["vol_m"],
        "avg_open": float(nopen.mean()),
        "avg_exp": float(exp.mean()),
        "statuses": statuses,
        "days": days,
        "nav": nav,
        "daily": daily,
        "trades": trades,
    }


def strip_heavy(res: dict) -> dict:
    return {k: v for k, v in res.items() if k not in ("days", "nav", "daily", "trades")}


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
        sub_r = daily[m].copy()
        sub_r[0] = 0.0
        ps = e2.perf_stats(sub_d, sub_n, sub_r)
        out[name] = {
            "cagr": ps["cagr"],
            "sharpe_m": ps["sharpe_m"],
            "maxdd": ps["maxdd"],
            "tot_ret": float(sub_n[-1] - 1.0),
        }
    return out


def entry_excess_test(bonds: dict, trades: list[dict], hold_days: int = 365, seed: int = 42) -> dict:
    """Two-leg cluster bootstrap: signal entries vs random entries in the SAME bonds."""
    rng = np.random.default_rng(seed)
    diff = []
    iss_list = []
    sig_rets = []
    rnd_rets = []
    for tr in trades:
        b = bonds[tr["six"]]
        d = b["d"]
        qv = b["qv90"]
        eligible = np.where((qv >= 1_000_000.0) & (d <= ls.PANEL_END - hold_days - 30))[0]
        if len(eligible) < 5:
            continue
        ri = int(rng.choice(eligible))
        ex_d, ex_p, st = ls.fixed_exit(b, ri, hold_days, 40.0, "cap40")
        _, mult = ls.value_path(b, ri, float(b["p"][ri]), ex_d, ex_p, st, 0.125, "after_breach")
        r_rnd = mult - 1.0
        sig_rets.append(tr["ret"])
        rnd_rets.append(r_rnd)
        diff.append(tr["ret"] - r_rnd)
        iss_list.append(tr["issuer"])
    diff = np.array(diff)
    iss_arr = np.array(iss_list)
    uniq = np.unique(iss_arr)
    groups = [diff[iss_arr == u] for u in uniq]
    boot = np.empty(2000)
    for k in range(2000):
        idx = rng.integers(0, len(groups), len(groups))
        s = np.concatenate([groups[j] for j in idx])
        boot[k] = s.mean()
    return {
        "n": int(len(diff)),
        "n_issuers": int(len(uniq)),
        "sig_mean": float(np.mean(sig_rets)),
        "rnd_mean": float(np.mean(rnd_rets)),
        "excess": float(diff.mean()),
        "se_cluster": float(boot.std()),
        "ci95_lo": float(np.percentile(boot, 2.5)),
        "ci95_hi": float(np.percentile(boot, 97.5)),
        "p_one_sided": float((boot <= 0).mean()),
    }


def fmt(label: str, r: dict):
    print(f"  {label:38} n={r.get('n',0):5d} mean={r.get('mean',0)*100:+6.2f}% win={r.get('win',0)*100:4.0f}% "
          f"cagr={r['cagr']*100:+6.2f}% sh_m={r['sharpe_m']:5.2f} sh_a={r.get('sharpe_a') or 0:5.2f} "
          f"dd={r['maxdd']*100:6.1f}% open={r.get('avg_open',0):5.0f} expo={r.get('avg_exp',0)*100:4.0f}%",
          flush=True)


def main():
    bonds = e2.load_cache()
    med = build_cs_median(bonds).to_dict()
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
        print(f"\n--- Window: {wname} (entries {e2.D_str(lo)} to {e2.D_str(hi)}) ---", flush=True)
        wres = {}

        # Build candidates
        c_bv = build_cands_q(bonds, med, lo, hi, disc=3.0, min_matf=0.0, max_matf=5.0, g1_max=None, g1_min=0.0, max_above_prior=999.0, rank_by="cusip")
        c_q = build_cands_q(bonds, med, lo, hi, disc=3.0, min_matf=2.0, max_matf=30.0, g1_max=0.5, rank_by="etr")
        c_mid = build_cands_q(bonds, med, lo, hi, disc=2.5, min_matf=2.0, max_matf=10.0, g1_max=0.5, rank_by="etr")
        c_sh = build_cands_q(bonds, med, lo, hi, disc=2.0, min_matf=2.0, max_matf=7.0, g1_max=0.25, rank_by="etr")

        r_bv = simulate_fixed_k(bonds, c_bv, K=50, hold_days=365, exit_mode="recovery", **CENTRAL)
        r_bvp3 = simulate_fixed_k(bonds, c_bv, K=50, hold_days=365, exit_mode="fixed", **CENTRAL)
        r_q = simulate_fixed_k(bonds, c_q, K=75, hold_days=365, **CENTRAL)
        r_mid = simulate_fixed_k(bonds, c_mid, K=60, hold_days=365, **CENTRAL)
        r_sh = simulate_prop(bonds, c_sh, K_cash=25.0, min_pos_w=0.005, max_pos_w=0.03, hold_days=365, **CENTRAL)

        # Match ETF benchmark dates to GRANITE-Q NAV dates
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
            fmt(name, r)
            wres[name] = strip_heavy(r)

        print(f"  {'BENCH LQD (IG Corp ETF)':38} {'':26} cagr={r_lqd['cagr']*100:+6.2f}% sh_m={r_lqd['sharpe_m']:5.2f} "
              f"sh_a={r_lqd['sharpe_a'] or 0:5.2f} dd={r_lqd['maxdd']*100:6.1f}%", flush=True)
        print(f"  {'BENCH AGG (US Agg ETF)':38} {'':26} cagr={r_agg['cagr']*100:+6.2f}% sh_m={r_agg['sharpe_m']:5.2f} "
              f"sh_a={r_agg['sharpe_a'] or 0:5.2f} dd={r_agg['maxdd']*100:6.1f}%", flush=True)
        wres["LQD"] = strip_heavy(r_lqd)
        wres["AGG"] = strip_heavy(r_agg)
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
            is_q_trades = r_q["trades"]
        if wname == "OOS":
            oos_q_trades = r_q["trades"]
            oos_mid_trades = r_mid["trades"]
            oos_sh_trades = r_sh["trades"]

    # ------------------------------------------------------------------
    # 2. Entry-excess cluster bootstrap (IS & OOS)
    # ------------------------------------------------------------------
    print("\n================ [2] ENTRY-EXCESS CLUSTER BOOTSTRAP (vs Random Same-Bond) ================", flush=True)
    ex_res = {}
    for tag, trs in [
        ("GRANITE-Q IS", is_q_trades),
        ("GRANITE-Q OOS", oos_q_trades),
        ("GRANITE-Q-Mid OOS", oos_mid_trades),
        ("GRANITE-Q-Short OOS", oos_sh_trades),
    ]:
        e = entry_excess_test(bonds, trs, hold_days=365)
        ex_res[tag] = e
        print(f"  {tag:24} n={e['n']:5d} iss={e['n_issuers']:4d} sig={e['sig_mean']*100:+6.2f}% "
              f"rnd={e['rnd_mean']*100:+6.2f}% excess={e['excess']*100:+6.2f}% "
              f"CI=[{e['ci95_lo']*100:+.2f}%, {e['ci95_hi']*100:+.2f}%] p={e['p_one_sided']:.4f}", flush=True)
    results["entry_excess"] = ex_res

    # ------------------------------------------------------------------
    # 3. Default-convention, Slippage, and Capacity stress on OOS (GRANITE-Q)
    # ------------------------------------------------------------------
    print("\n================ [3] OOS STRESS TESTS (GRANITE-Q, 2016-2025) ================", flush=True)
    c_q_oos = build_cands_q(bonds, med, OOS_LO, OOS_HI, disc=3.0, min_matf=2.0, max_matf=30.0, g1_max=0.5, rank_by="etr")
    stress_res = {}

    print("  -- Default conventions --", flush=True)
    for tag, conv in [("Legacy (optimistic)", LEGACY), ("Central (baseline)", CENTRAL), ("Harsh stress (25 rec, 0 cpn)", STRESS)]:
        r = simulate_fixed_k(bonds, c_q_oos, K=75, hold_days=365, **conv)
        fmt(tag, r)
        stress_res[f"default_{tag}"] = strip_heavy(r)

    print("  -- Slippage & execution --", flush=True)
    for tag, kw in [
        ("h=0.000 pt (mid)", dict(h=0.0)),
        ("h=0.125 pt (central)", dict(h=0.125)),
        ("h=0.250 pt (2x)", dict(h=0.25)),
        ("h=0.500 pt (4x harsh)", dict(h=0.50)),
        ("Passive limit at prior_mid (h=0)", dict(h=0.0, limit_fill=True)),
    ]:
        conv = {**CENTRAL, **kw}
        r = simulate_fixed_k(bonds, c_q_oos, K=75, hold_days=365, **conv)
        fmt(tag, r)
        stress_res[f"slip_{tag}"] = strip_heavy(r)

    print("  -- Capacity (20% daily TRACE volume cap) --", flush=True)
    for aum in [5e6, 25e6, 100e6, 250e6]:
        r = simulate_fixed_k(bonds, c_q_oos, K=75, hold_days=365, aum0=aum, max_vol_frac=0.20, **CENTRAL)
        tag = f"AUM=${int(aum/1e6)}M (20% ADV)"
        fmt(tag, r)
        stress_res[f"cap_{int(aum/1e6)}M"] = strip_heavy(r)
    results["oos_stress"] = stress_res

    # ------------------------------------------------------------------
    # 4. Parameter-perturbation stability grid (IS & OOS)
    # ------------------------------------------------------------------
    print("\n================ [4] PARAMETER STABILITY GRID (GRANITE-Q, OOS 2016-2025) ================", flush=True)
    stab = {}
    for g1m in [0.25, 0.40, 0.50, 0.60]:
        for disc in [2.5, 3.0, 3.5]:
            c_oos = build_cands_q(bonds, med, OOS_LO, OOS_HI, disc=disc, min_matf=2.0, max_matf=30.0, g1_max=g1m, rank_by="etr")
            r = simulate_fixed_k(bonds, c_oos, K=75, hold_days=365, **CENTRAL)
            key = f"g1<={g1m:.2f}_d>={disc:.1f}"
            fmt(key, r)
            stab[key] = strip_heavy(r)
    for K in [50, 75, 100]:
        r = simulate_fixed_k(bonds, c_q_oos, K=K, hold_days=365, **CENTRAL)
        key = f"K={K}"
        fmt(key, r)
        stab[key] = strip_heavy(r)
    results["oos_stability"] = stab

    # ------------------------------------------------------------------
    # 5. Era-by-era & Year-by-year breakdown (FULL 2003-2025)
    # ------------------------------------------------------------------
    print("\n================ [5] ERA-BY-ERA BREAKDOWN (FULL 2003-2025) ================", flush=True)
    eras_out = {}
    yearly_out = {}
    for name in ["GRANITE-Q", "GRANITE-Q-Mid", "GRANITE-Q-Short", "BEDROCK-V-P3", "LQD", "AGG"]:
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
