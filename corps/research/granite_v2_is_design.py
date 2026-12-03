"""Strictly In-Sample (2003-2015) deep strategy design & testing:
  1. Duration-normalized / spread-jump dislocation vs raw price dislocation
  2. Short-IG / Quality-capped pools with matched K (capital utilization)
  3. Daily candidate ranking (signal quality vs alphabetical CUSIP)
  4. Hold horizon sweep (90d, 180d, 252d, 365d, 455d)
  5. Entry edge (prior_mid - ask) & limit-discount capture
  6. Hedged Relative-Value (Long dislocated bonds + Short LQD/AGG hedge with borrow cost)

All evaluations use the HONEST cash-ledger simulator (central conventions:
cpn_true, coupon stops at first mid<40, unexplained low exits capped at 40,
h=0.125 pt per side, T-bills on idle cash).

ZERO OOS (2016+) data is touched.

Run:
  python corps/research/granite_v2_is_design.py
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


def load_etf_daily(ticker: str, days: np.ndarray) -> np.ndarray:
    """Load daily total-return (adjclose) index aligned to `days` (forward-filled)."""
    p = ROOT / "data" / "etf" / f"{ticker}.csv.gz"
    df = pd.read_csv(p)
    d = pd.to_datetime(df["date"]).values.astype("datetime64[D]").astype(np.int64)
    px = df["adjclose"].to_numpy(dtype=np.float64)
    # align to days via searchsorted (most recent close <= day)
    idx = np.clip(np.searchsorted(d, days, side="right") - 1, 0, len(px) - 1)
    return px[idx]


def build_cands_v2(
    bonds, issuers, med, lo, hi,
    disc=3.0,
    disc_type="pts",       # "pts" | "dur" (pts / sqrt(matf)) | "yield" (pts / matf)
    min_matf=1.5, max_matf=30.0,
    g1_max=0.5, g1_min=None,
    cs_max=None,
    min_ep=0.0,
    min_edge=-0.25,
    max_lim_off=0.25,
    g4_gap=None,
    rank_by="cusip",       # "cusip" | "edge" | "depth_dur" | "depth" | "quality" | "score"
):
    """Point-in-time candidate generator with optional daily ranking."""
    out = []
    for six, b in bonds.items():
        m60 = b.get("med60")
        if m60 is None:
            continue
        day = b["day"]
        matf = b.get("matf")
        if matf is None:
            matf = b["mat"].astype(np.float32)
        gate = b["elig"] & (matf >= min_matf) & (matf <= max_matf) & (day >= lo - 10) & (day <= hi)
        raw_drop = m60 - b["s_px"]
        if disc_type == "pts":
            sig = raw_drop >= disc
        elif disc_type == "yield":
            # approx duration ~ min(matf, 12) * 0.85; drop / dur >= disc (in % yield equiv)
            dur = np.clip(matf, 1.0, 15.0) * 0.85
            sig = (raw_drop / dur) >= disc
        elif disc_type == "dur":
            sig = (raw_drop / np.sqrt(np.clip(matf, 1.0, 30.0))) >= disc
        else:
            raise ValueError(disc_type)
        idx = np.flatnonzero(sig & gate)
        if not len(idx):
            continue
        sm = ~np.isnan(b["s_px"]); s_day = day[sm]; s_px = b["s_px"][sm]
        seen = set()
        sib_list = issuers.get(six[:6], []) if g4_gap is not None else None
        for i in idx:
            sd = int(day[i])
            j = np.searchsorted(s_day, sd, side="right")
            if j >= len(s_day) or s_day[j] - sd > 7:
                continue
            ed = int(s_day[j]); ep = float(s_px[j])
            if ed < lo or ed > hi or ed in seen:
                continue
            seen.add(ed)
            if ep < min_ep:
                continue
            ii = np.searchsorted(day, ed, side="left") - 1
            if ii < 0 or not np.isfinite(b["mid"][ii]) or not np.isfinite(m60[ii]):
                continue
            prior_mid = float(b["mid"][ii])
            lim = prior_mid + max_lim_off
            if ep > lim:
                continue
            edge = prior_mid - ep
            if edge < min_edge:
                continue
            mf_ii = float(matf[ii]) if np.isfinite(matf[ii]) else float(b["mat"][ii])
            if mf_ii < min_matf or mf_ii > max_matf:
                continue
            cs = float(b["cs"][ii]) if np.isfinite(b["cs"][ii]) else np.nan
            if cs_max is not None and not (np.isfinite(cs) and cs <= cs_max):
                continue
            g1_res = np.nan
            if g1_max is not None or g1_min is not None or rank_by in ("quality", "score"):
                if not (np.isfinite(cs) and cs > 0):
                    continue
                key = (int(day[ii]), int(np.clip(b["mat"][ii], 0, 10)))
                m_cs = med.get(key)
                if m_cs is None or not np.isfinite(m_cs):
                    continue
                g1_res = float(np.log(cs) - m_cs)
                if g1_max is not None and g1_res > g1_max:
                    continue
                if g1_min is not None and g1_res < g1_min:
                    continue
            if g4_gap is not None:
                own = prior_mid - float(m60[ii])
                sd_ii = int(day[ii])
                sibs = []
                for s6 in sib_list:
                    if s6 == six:
                        continue
                    sb = bonds[s6]
                    sj = np.searchsorted(sb["day"], sd_ii, side="right") - 1
                    if sj < 0 or sd_ii - sb["day"][sj] > 10:
                        continue
                    if np.isfinite(sb["mid"][sj]) and np.isfinite(sb["med60"][sj]):
                        sibs.append(float(sb["mid"][sj] - sb["med60"][sj]))
                if len(sibs) >= 2 and own > float(np.median(sibs)) - g4_gap:
                    continue
            depth = float(m60[ii]) - ep
            dur_ii = min(max(mf_ii, 1.0), 15.0) * 0.85
            if rank_by == "cusip":
                rk = 0.0
            elif rank_by == "edge":
                rk = -edge
            elif rank_by == "depth":
                rk = -depth
            elif rank_by == "depth_dur":
                rk = -(depth / dur_ii)
            elif rank_by == "quality":
                rk = g1_res
            elif rank_by == "score":
                # combine immediate entry edge + duration-normalized depth - credit risk
                rk = -(edge + 0.5 * (depth / dur_ii) - 1.5 * max(g1_res, 0.0))
            else:
                rk = 0.0
            out.append((ed, rk, six, ep, lim, ii))
    out.sort()
    return [(ed, six, ep, lim, ii) for ed, rk, six, ep, lim, ii in out]


def simulate_v2(bonds, cands, cfg):
    """Extended honest cash-ledger simulator supporting:
      - arbitrary fixed hold days (`hold_days`, default 365)
      - optional dynamic sizing (`size_mode`: 'fixed_K' or 'avail_slot' where
        avail_slot deploys cash/max(K - n_open, 1) capped at max_pos_w)
      - optional ETF hedge (`hedge_ticker`: e.g. 'LQD', `hedge_beta`: float,
        `borrow_bps`: annual short borrow cost in bps, e.g. 50)
    Every cash flow, T-bill accrual, default stop, panel exit, and slippage
    convention is IDENTICAL to live_sim.py.
    """
    K = cfg.get("K", 50)
    h = cfg.get("h", 0.125)
    fill = cfg.get("fill", "ask")
    dflt = cfg.get("dflt_px", 40.0)
    aum = cfg.get("aum")
    mpart = cfg.get("max_part", 0.2)
    use_w = cfg.get("depth_w", False)
    hold_days = cfg.get("hold_days", 365)
    exit_mode = cfg.get("exit", "fixed")
    max_pos_w = cfg.get("max_pos_w", 1.0 / K * 2.0)
    size_mode = cfg.get("size_mode", "fixed_K")
    hedge_ticker = cfg.get("hedge_ticker", None)
    hedge_beta = cfg.get("hedge_beta", 0.0)
    borrow_bps = cfg.get("borrow_bps", 50.0)
    hedge_tc_bps = cfg.get("hedge_tc_bps", 5.0)
    idle_etf = cfg.get("idle_etf", None)

    if not cands:
        return None
    d0 = cands[0][0]
    d1 = min(max(c[0] for c in cands) + max(hold_days, 455) + 5, ls.PANEL_END + 455)
    days = np.arange(d0, d1 + 1)
    rf = e2.load_rf(days) / 365.0

    etf_px = load_etf_daily(hedge_ticker, days) if hedge_ticker else None
    etf_ret = np.concatenate([[0.0], etf_px[1:] / etf_px[:-1] - 1.0]) if etf_px is not None else None
    idle_px = load_etf_daily(idle_etf, days) if idle_etf else None
    idle_ret = np.concatenate([[0.0], idle_px[1:] / idle_px[:-1] - 1.0]) if idle_px is not None else None

    by_day = {}
    for c in cands:
        by_day.setdefault(c[0], []).append(c)

    cash = 1.0
    nav_prev = 1.0
    open_pos = []
    open_by_iss = {}
    last_exit_bond = {}
    nav = np.zeros(len(days))
    n_open = np.zeros(len(days), dtype=int)
    expo = np.zeros(len(days))
    fills = []
    skipped_cash = skipped_cap = 0
    recent_entries = []
    prev_hedge_notional = 0.0

    for t_i, t in enumerate(days):
        # 1. Idle cash return (T-bill or idle ETF)
        if idle_ret is not None:
            cash *= (1.0 + idle_ret[t_i])
        else:
            cash *= (1.0 + rf[t_i])

        # 2. Short ETF hedge PnL from yesterday's hedge notional (strictly causal)
        if etf_ret is not None and prev_hedge_notional > 0.0:
            # Short ETF earns -etf_ret + rf (short proceeds rebate) - borrow_fee
            # Note: since cash ledger didn't add short proceeds to `cash`,
            # short PnL = prev_hedge_notional * (-etf_ret[t_i] + rf[t_i] - borrow_bps/1e4/365.0)
            hedge_pnl = prev_hedge_notional * (-etf_ret[t_i] + rf[t_i] - (borrow_bps / 10000.0) / 365.0)
            cash += hedge_pnl

        # 3. Exits first
        still = []
        for p, path, s in open_pos:
            if p.xd <= t:
                cash += p.units * path[-1]
            else:
                still.append((p, path, s))
        open_pos = still

        # 4. New entries
        for ed, six, ep, lim, ii in by_day.get(t, []):
            if ed - last_exit_bond.get(six, -10**9) < 30:
                continue
            b = bonds[six]
            pace = cfg.get("pace")
            if pace is not None:
                recent = [x for x in recent_entries if x > ed - 30]
                recent_entries[:] = recent
                if len(recent) >= pace:
                    continue
            iss = six[:6]
            cur = [x for x in open_by_iss.get(iss, []) if x > ed]
            open_by_iss[iss] = cur
            if cur:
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
            m60 = float(b["med60"][ii])
            w = float(np.clip((m60 - ep) / 3.0, 0.5, 2.0)) if (use_w and np.isfinite(m60)) else 1.0
            if size_mode == "fixed_K":
                size = nav_prev / K * w
            elif size_mode == "avail_slot":
                rem_slots = max(K - len(open_pos), 1)
                size = min(cash / rem_slots, nav_prev * max_pos_w)
            else:
                size = nav_prev / K * w
            if aum is not None:
                dvi = np.searchsorted(b["day"], ed)
                dv = float(b["dv"][dvi]) if "dv" in b and dvi < len(b["day"]) and np.isfinite(b["dv"][dvi]) else 0.0
                if size * aum > mpart * dv * 1e6:
                    skipped_cap += 1
                    continue
            if size > cash + 1e-12:
                skipped_cash += 1
                continue
            p = ls.Pos(six, ed, px_in, xd, xp, cpn, kind, w, cstop=cstop)
            p.units = size / px_in
            cash -= size
            path = ls.value_path(b, p, ed, xd)
            open_pos.append((p, path, ed))
            fills.append(p)
            recent_entries.append(ed)
            cur.append(xd)
            open_by_iss[iss] = cur
            last_exit_bond[six] = xd

        # 5. End-of-day mark-to-market
        bond_val = 0.0
        for p, path, s in open_pos:
            bond_val += p.units * path[t - s]
        v = cash + bond_val

        # 6. Rebalance hedge notional at end of day (weekly or >5% drift) with TC
        if etf_ret is not None and hedge_beta > 0.0:
            target_hedge = bond_val * hedge_beta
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


def eval_is(bonds, cands, cfg, label):
    r = simulate_v2(bonds, cands, {**CENTRAL, **cfg})
    if r is None:
        print(f"  {label:44} EMPTY", flush=True)
        return None
    full = ls.report(r, label, IS_LO, IS_HI + 455)
    days, nav = r["days"], r["nav"]
    sub = {}
    for tag, a, z in (("IS1", IS_LO, IS1_HI), ("IS2", IS2_LO, IS_HI + 365)):
        m = (days >= a) & (days <= z)
        if m.sum() > 60:
            dd_, nn = days[m], nav[m] / nav[m][0]
            ps = e2.perf_stats(dd_, nn, np.concatenate([[0.0], nn[1:] / nn[:-1] - 1]))
            sub[tag] = {"cagr": ps["cagr"], "sharpe_m": ps["sharpe_m"], "maxdd": ps["maxdd"]}
    print(f"      -> IS1(03-09): {sub.get('IS1',{}).get('cagr',0)*100:+5.2f}% sh={sub.get('IS1',{}).get('sharpe_m',0):4.2f} dd={sub.get('IS1',{}).get('maxdd',0)*100:5.1f}% | "
          f"IS2(10-15): {sub.get('IS2',{}).get('cagr',0)*100:+5.2f}% sh={sub.get('IS2',{}).get('sharpe_m',0):4.2f} dd={sub.get('IS2',{}).get('maxdd',0)*100:5.1f}%", flush=True)
    full["sub"] = sub
    return full


def main():
    bonds = e2.load_cache()
    issuers = {}
    for six in bonds:
        issuers.setdefault(six[:6], []).append(six)
    med = build_cs_median(bonds).to_dict()
    out = {}

    print("\n=== [1] Short-Duration IG/Quality with matched K (capital utilization!) ===", flush=True)
    for tag, g1_max, max_matf, disc, K in [
        ("g1<=0.0 mat<=5 d>=3 K=25", 0.0, 5.0, 3.0, 25),
        ("g1<=0.0 mat<=5 d>=3 K=35", 0.0, 5.0, 3.0, 35),
        ("g1<=0.0 mat<=5 d>=2 K=35", 0.0, 5.0, 2.0, 35),
        ("g1<=0.25 mat<=5 d>=2 K=40", 0.25, 5.0, 2.0, 40),
        ("g1<=0.25 mat<=7 d>=2.5 K=50", 0.25, 7.0, 2.5, 50),
        ("g1<=0.5 mat<=7 d>=3 K=50", 0.5, 7.0, 3.0, 50),
        ("g1<=0.5 mat<=10 d>=3 K=60", 0.5, 10.0, 3.0, 60),
    ]:
        c = build_cands_v2(bonds, issuers, med, IS_LO, IS_HI, disc=disc, min_matf=2.0, max_matf=max_matf, g1_max=g1_max)
        out["1_" + tag] = eval_is(bonds, c, {"K": K, "hold_days": 365}, tag)

    print("\n=== [2] Duration-Normalized Dislocation (pts/dur = yield jump) across full curve ===", flush=True)
    for tag, dt, disc, g1_max, K in [
        ("yield>=0.6% g1<=0.5 mat2-30 K=60", "yield", 0.6, 0.5, 60),
        ("yield>=0.8% g1<=0.5 mat2-30 K=50", "yield", 0.8, 0.5, 50),
        ("yield>=1.0% g1<=0.5 mat2-30 K=40", "yield", 1.0, 0.5, 40),
        ("yield>=0.8% g1<=0.25 mat2-30 K=40", "yield", 0.8, 0.25, 40),
        ("dur>=1.2 g1<=0.5 mat2-30 K=60", "dur", 1.2, 0.5, 60),
        ("dur>=1.5 g1<=0.5 mat2-30 K=50", "dur", 1.5, 0.5, 50),
        ("dur>=1.5 g1<=0.25 mat2-30 K=40", "dur", 1.5, 0.25, 40),
    ]:
        c = build_cands_v2(bonds, issuers, med, IS_LO, IS_HI, disc=disc, disc_type=dt, min_matf=2.0, max_matf=30.0, g1_max=g1_max)
        out["2_" + tag] = eval_is(bonds, c, {"K": K, "hold_days": 365}, tag)

    print("\n=== [3] Hold Period Sweep on Quality (g1<=0.5, mat 2-30, disc>=3, K=75) ===", flush=True)
    c_base = build_cands_v2(bonds, issuers, med, IS_LO, IS_HI, disc=3.0, min_matf=2.0, max_matf=30.0, g1_max=0.5)
    for hd in (90, 126, 180, 252, 365, 455):
        out[f"3_hold{hd}"] = eval_is(bonds, c_base, {"K": 75, "hold_days": hd}, f"hold={hd}d (K=75)")

    print("\n=== [4] Daily Candidate Ranking (vs alphabetical CUSIP) on Quality (g1<=0.5, mat 2-30, K=75, 365d) ===", flush=True)
    for rk in ("cusip", "edge", "depth", "depth_dur", "quality", "score"):
        c_rk = build_cands_v2(bonds, issuers, med, IS_LO, IS_HI, disc=3.0, min_matf=2.0, max_matf=30.0, g1_max=0.5, rank_by=rk)
        out[f"4_rk_{rk}"] = eval_is(bonds, c_rk, {"K": 75, "hold_days": 365}, f"rank_by={rk}")

    print("\n=== [5] Credit/Rate Beta Hedging with Short LQD (50bp borrow + 5bp TC) ===", flush=True)
    c_score = build_cands_v2(bonds, issuers, med, IS_LO, IS_HI, disc=3.0, min_matf=2.0, max_matf=30.0, g1_max=0.5, rank_by="depth_dur")
    for beta in (0.0, 0.5, 0.75, 1.0):
        out[f"5_lqd_b{beta}"] = eval_is(
            bonds, c_score,
            {"K": 75, "hold_days": 365, "hedge_ticker": "LQD", "hedge_beta": beta, "borrow_bps": 50.0},
            f"Quality mat2-30 + short {beta:.2f}x LQD"
        )
    # Also test short-IG (mat 2-10, g1<=0.25) with short LQD!
    c_ig = build_cands_v2(bonds, issuers, med, IS_LO, IS_HI, disc=1.2, disc_type="dur", min_matf=2.0, max_matf=15.0, g1_max=0.25, rank_by="depth_dur")
    for beta in (0.0, 0.5, 0.75, 1.0):
        out[f"5_ig_lqd_b{beta}"] = eval_is(
            bonds, c_ig,
            {"K": 50, "hold_days": 365, "hedge_ticker": "LQD", "hedge_beta": beta, "borrow_bps": 50.0},
            f"Dur-norm IG + short {beta:.2f}x LQD"
        )

    p = ROOT / "research" / "granite_v2_is_design.json"
    p.write_text(json.dumps(out, default=float, indent=1))
    print(f"\nWrote {p}", flush=True)


if __name__ == "__main__":
    main()
