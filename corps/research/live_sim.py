"""BEDROCK-V live simulator — a cash-ledger book that trades the way a live
desk would, with every convention the earlier engines left implicit made
explicit and switchable (2026-11 live audit, see BEDROCK_LIVE_AUDIT.md).

Differences from engine2.mtm_nav / bedrock_v_final.live_replay:

  CAPITAL   Fixed-slot cash ledger. Target K concurrent positions; a new
            entry is sized at NAV(t-1)/K x depth weight (clipped [0.5, 2])
            and is only taken if CASH covers it (no daily renormalization,
            no free rebalancing at mid, no implicit leverage when few
            positions are open). Idle cash earns the 3M T-bill. Positions
            drift with their own marks.
  PANEL     OSBAP drops bond-days with <=1y to maturity and bonds whose
  EXITS     rating disappears. If a holding leaves the panel before its exit:
              * last_mat <= 1.1y (maturity truncation — known in advance):
                sell at the last bid print (exit day = that print, not
                entry+455; coupon stops there).
              * otherwise (call / tender / default+withdrawal / exchange —
                NOT knowable in advance): exit at the last bid print times
                (1 - haircut_gone) when that print is < 95 (distress),
                unhaircut when >= 95 (call/tender at or above par).
  COUPON    True FISD coupon (cpn_true). Default-aware: if the bond's mid
            falls below `dflt_px` at any point during the hold, NO coupon is
            credited for the hold (defaulted bonds trade flat).
  FILLS     fill="ask": the day's customer-buy VWAP (+h). fill="limit": a
            passive limit at prior-mid + 0.25 is assumed to fill AT the limit
            (worst case for a limit order; only when the ask VWAP <= limit).
            Exits at the bid VWAP (-h).
  CAPACITY  With AUM, a position's $ size is compared with the entry day's
            total TRACE dollar volume; part > max_part is skipped.

Everything else (signals, G1+G4 gates, limit filter, position-based issuer
lockout, 30d bond cooldown, lagged-mid recovery exit) is identical to
bedrock_v_final.live_replay.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import engine2 as e2  # noqa: E402
from bedrock_v_final import gates_pass  # noqa: E402

MAXH = 455
PANEL_END = e2.D("2025-03-31")


@dataclass
class Pos:
    six: str
    ed: int
    ep: float
    xd: int
    xp: float
    cpn: float
    kind: str          # normal | stale | gone_mat | gone_par | gone_low
    w: float
    units: float = 0.0
    cstop: int = 10**9     # coupon stops accruing from this day (default proxy)


def candidates(bonds, issuers, med, lo, hi, disc=3.0, maxmat=5, g1_off=0.0,
               g4_gap=2.0, min_matf=0.0, gates=True):
    """Chronological gated candidates (ed, six, ask, limit, sig_row)."""
    out = []
    for six, b in bonds.items():
        m60 = b.get("med60")
        if m60 is None:
            continue
        gate = b["elig"] & (b["mat"] <= maxmat)
        if min_matf > 0 and "matf" in b:
            gate = gate & (np.nan_to_num(b["matf"], nan=0) >= min_matf)
        idx = np.flatnonzero(((b["s_px"] - m60) <= -disc) & gate)
        if not len(idx):
            continue
        day = b["day"]
        sm = ~np.isnan(b["s_px"]); s_day = day[sm]; s_px = b["s_px"][sm]
        seen = set()
        for i in idx:
            sd = day[i]
            j = np.searchsorted(s_day, sd, side="right")
            if j >= len(s_day) or s_day[j] - sd > 7:
                continue
            ed = int(s_day[j]); ep = float(s_px[j])
            if ed < lo or ed > hi or ed in seen:
                continue
            seen.add(ed)
            ii = np.searchsorted(day, ed, side="left") - 1
            if ii < 0 or not np.isfinite(b["mid"][ii]):
                continue
            lim = float(b["mid"][ii]) + 0.25
            if ep > lim:
                continue
            if gates and not gates_pass(bonds, issuers, med, six, ii, g1_off, g4_gap):
                continue
            out.append((ed, six, ep, lim, ii))
    out.sort()
    return out


def plan_exit(b, ed, cfg):
    """Exit for an entry on day ed under the live conventions.
    Returns (xd, xp, kind, min_mid_during_hold) or None."""
    day = b["day"]; mid = b["mid"]; med60 = b["med60"]
    i0 = np.searchsorted(day, ed, side="left") - 1
    if i0 < 0 or not np.isfinite(med60[i0]):
        return None
    tgt = float(med60[i0]) * cfg.get("tgt_frac", 1.0) + \
        float(b["mid"][i0]) * (1 - cfg.get("tgt_frac", 1.0)) if cfg.get("tgt_frac", 1.0) != 1.0 \
        else float(med60[i0])
    pm = ~np.isnan(b["p_px"]); p_day = day[pm]; p_px = b["p_px"][pm]
    maxh = cfg.get("maxh", MAXH)
    k0 = np.searchsorted(p_day, ed + cfg.get("minh", 21), side="left")
    res = None
    for k in range(k0, len(p_day)):
        if p_day[k] > ed + maxh:
            break
        di = np.searchsorted(day, p_day[k], side="left") - 1
        if di >= 0 and np.isfinite(mid[di]) and mid[di] >= tgt:
            res = (int(p_day[k]), float(p_px[k]), "normal")
            break
    if res is None:
        last_day = int(day[-1])
        k2 = np.searchsorted(p_day, ed + maxh, side="right") - 1
        if k2 < 0 or p_day[k2] <= ed:
            return None
        if last_day >= ed + maxh or last_day >= PANEL_END - 5:
            res = (ed + maxh, float(p_px[k2]), "stale")
        else:
            xp = float(p_px[k2]); xd = int(p_day[k2])
            lm = b.get("last_mat", 9.0)
            if lm <= 1.1:
                res = (xd, xp, "gone_mat")
            elif xp >= 95:
                res = (xd, xp, "gone_par")
            else:
                gm = cfg.get("gone_mode", "haircut")
                if gm == "cap40":
                    xp2 = min(xp, 40.0) if xp < 80 else xp
                else:
                    xp2 = xp * (1 - cfg.get("haircut_gone", 0.0))
                res = (xd, xp2, "gone_low")
    a = np.searchsorted(day, ed, side="left"); z = np.searchsorted(day, res[0], side="right")
    seg = mid[a:z]
    br = np.flatnonzero(np.isfinite(seg) & (seg < cfg.get("dflt_px", 40.0)))
    bday = int(day[a + br[0]]) if len(br) else 10**9
    return res + (bday,)


def value_path(b, p, d0, d1):
    """Per-unit (per 100 face) value for days d0..d1 inclusive: mark + accrued
    coupon since entry. Mark = entry fill on entry day, then latest mid,
    exit fill on exit day."""
    n = d1 - d0 + 1
    day = b["day"]; mid = b["mid"]
    a = np.searchsorted(day, p.ed, side="right"); z = np.searchsorted(day, p.xd, side="left")
    marks = np.full(n, np.nan)
    marks[0] = p.ep
    dd = day[a:z]; mm = mid[a:z]
    ok = np.isfinite(mm)
    marks[(dd[ok] - d0).astype(int)] = mm[ok]
    marks = pd.Series(marks).ffill().to_numpy(copy=True)
    marks[-1] = p.xp
    acc = p.cpn / 365.0 * np.minimum(np.arange(n), max(p.cstop - p.ed, 0))
    return marks + acc


def simulate(bonds, cands, cfg):
    """Cash-ledger simulation. cfg keys: K, h, fill, dflt_px, haircut_gone,
    aum (None = no capacity check), max_part, lock ('position')."""
    K = cfg.get("K", 200); h = cfg.get("h", 0.0); fill = cfg.get("fill", "ask")
    dflt = cfg.get("dflt_px", 40.0); aum = cfg.get("aum"); mpart = cfg.get("max_part", 0.2)
    use_w = cfg.get("depth_w", True)
    if not cands:
        return None
    d0 = cands[0][0]; d1 = min(max(c[0] for c in cands) + MAXH + 5, PANEL_END + MAXH)
    days = np.arange(d0, d1 + 1)
    rf = e2.load_rf(days) / 365.0
    by_day = {}
    for c in cands:
        by_day.setdefault(c[0], []).append(c)
    cash = 1.0; nav_prev = 1.0
    open_pos = []          # (Pos, path, start_day)
    open_by_iss = {}; last_exit_bond = {}
    nav = np.zeros(len(days)); n_open = np.zeros(len(days), dtype=int)
    expo = np.zeros(len(days))
    fills = []; skipped_cash = skipped_cap = 0
    recent_entries = []
    for t_i, t in enumerate(days):
        cash *= (1 + rf[t_i])
        # exits first (proceeds available same day)
        still = []
        for p, path, s in open_pos:
            if p.xd <= t:
                cash += p.units * path[-1]
            else:
                still.append((p, path, s))
        open_pos = still
        for ed, six, ep, lim, ii in by_day.get(t, []):
            if ed - last_exit_bond.get(six, -10**9) < 30:
                continue
            b = bonds[six]
            if ep < cfg.get("min_ep", 0) or float(b["med60"][ii]) - ep < cfg.get("min_depth", 0):
                continue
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
            ex = fixed_exit(b, ed, cfg) if cfg.get("exit") == "fixed" else plan_exit(b, ed, cfg)
            if ex is None:
                continue
            xd, xp, kind, bday = ex
            px_in = (lim if fill == "limit" else ep) + h
            xp = max(xp - h, 0.01)
            cpn = float(b.get("cpn_true", b.get("coupon_inv", b["coupon"])))
            cmode = cfg.get("cpn_mode", "none_if_breach")
            cstop = 10**9
            if dflt > 0 and bday < 10**9:
                cstop = ed if cmode == "none_if_breach" else bday
            m60 = float(b["med60"][ii])
            w = float(np.clip((m60 - ep) / 3.0, 0.5, 2.0)) if (use_w and np.isfinite(m60)) else 1.0
            size = nav_prev / K * w
            if aum is not None:
                dvi = np.searchsorted(b["day"], ed)
                dv = float(b["dv"][dvi]) if "dv" in b and dvi < len(b["day"]) and np.isfinite(b["dv"][dvi]) else 0.0
                if size * aum > mpart * dv * 1e6:
                    skipped_cap += 1
                    continue
            if size > cash + 1e-12 and not cfg.get("allow_borrow", False):
                skipped_cash += 1
                continue
            p = Pos(six, ed, px_in, xd, xp, cpn, kind, w, cstop=cstop)
            p.units = size / px_in
            cash -= size
            path = value_path(b, p, ed, xd)
            open_pos.append((p, path, ed))
            fills.append(p)
            recent_entries.append(ed)
            cur.append(xd); open_by_iss[iss] = cur
            last_exit_bond[six] = xd
        v = cash
        for p, path, s in open_pos:
            v += p.units * path[t - s]
        nav[t_i] = v; n_open[t_i] = len(open_pos); nav_prev = v
        expo[t_i] = (v - cash) / v if v > 0 else 0.0
    daily = np.concatenate([[0.0], nav[1:] / nav[:-1] - 1])
    return {"days": days, "nav": nav, "daily": daily, "n_open": n_open, "fills": fills, "expo": expo,
            "skipped_cash": skipped_cash, "skipped_cap": skipped_cap}


def eff_cpn(p):
    hold = max(p.xd - p.ed, 1)
    return p.cpn * min(max(p.cstop - p.ed, 0), hold) / hold


def trade_ret(p):
    hold = p.xd - p.ed
    return (p.xp - p.ep + eff_cpn(p) / 365.0 * hold) / p.ep


def report(res, label, lo=None, hi=None):
    days, nav, daily = res["days"], res["nav"], res["daily"]
    m = np.ones(len(days), bool)
    if lo is not None:
        m &= days >= lo
    if hi is not None:
        m &= days <= hi
    dd_, nn = days[m], nav[m] / nav[m][0]
    ps = e2.perf_stats(dd_, nn, np.concatenate([[0.0], nn[1:] / nn[:-1] - 1]))
    fl = [p for p in res["fills"] if (lo is None or p.ed >= lo) and (hi is None or p.ed <= hi)]
    r = np.array([trade_ret(p) for p in fl]) if fl else np.array([np.nan])
    kinds = pd.Series([p.kind for p in fl]).value_counts(normalize=True).round(3).to_dict()
    ps.update({"n": len(fl), "mean": float(np.nanmean(r)), "win": float(np.nanmean(r > 0)),
               "avg_open": float(res["n_open"][m].mean()), "expo": float(res["expo"][m].mean()), "kinds": kinds,
               "skipped_cash": res["skipped_cash"], "skipped_cap": res["skipped_cap"]})
    print(f"  {label:44} n={ps['n']:5} mean={ps['mean']*100:+6.2f}% win={ps['win']*100:3.0f}% "
          f"cagr={ps['cagr']*100:+6.2f}% sh_m={ps['sharpe_m']:5.2f} sh_a={ps['sharpe_a'] or 0:5.2f} "
          f"dd={ps['maxdd']*100:6.1f}% open={ps['avg_open']:5.0f} expo={ps['expo']*100:4.0f}%", flush=True)
    return ps


def fixed_exit(b, ed, cfg, hold=365):
    """Hold-matched 1y exit (first bid >= ed+hold, <= ed+455) under the same
    panel-exit / default conventions as plan_exit."""
    c2 = dict(cfg); c2["minh"] = hold; c2["tgt_frac"] = None
    day = b["day"]
    pm = ~np.isnan(b["p_px"]); p_day = day[pm]; p_px = b["p_px"][pm]
    k = np.searchsorted(p_day, ed + hold, side="left")
    if k < len(p_day) and p_day[k] <= ed + MAXH:
        res = (int(p_day[k]), float(p_px[k]), "normal")
        a = np.searchsorted(day, ed); z = np.searchsorted(day, res[0], side="right")
        seg = b["mid"][a:z]
        br = np.flatnonzero(np.isfinite(seg) & (seg < cfg.get("dflt_px", 40.0)))
        return res + ((int(day[a + br[0]]) if len(br) else 10**9),)
    # no qualifying bid: reuse plan_exit's stale/gone logic with an
    # unreachable target
    c3 = dict(cfg); c3["minh"] = 10**6
    return plan_exit(b, ed, c3)


def entry_ret(b, ed, ep, cfg, hold=365):
    ex = fixed_exit(b, ed, cfg, hold)
    if ex is None:
        return None
    xd, xp, kind, bday = ex
    cpn = float(b.get("cpn_true", b.get("coupon_inv", b["coupon"])))
    dflt = cfg.get("dflt_px", 40.0)
    days_acc = xd - ed
    if dflt > 0 and bday < 10**9:
        days_acc = 0 if cfg.get("cpn_mode", "none_if_breach") == "none_if_breach" else max(bday - ed, 0)
    h = cfg.get("h", 0.0)
    return (max(xp - h, 0.01) - (ep + h) + cpn / 365.0 * min(days_acc, xd - ed)) / (ep + h)


def excess_test(bonds, fills, cfg, lo, hi, k=10, seed=5, n_boot=2000):
    """Strategy entries vs random limit-filtered entries in the SAME bonds
    (same window, same 1y hold, same conventions). Two-leg cluster bootstrap."""
    rng = np.random.default_rng(seed)
    fl = [p for p in fills if lo <= p.ed <= hi]
    s_by, c_all = {}, []
    for p in fl:
        b = bonds[p.six]
        r = entry_ret(b, p.ed, p.ep - cfg.get("h", 0.0), cfg)
        if r is None:
            continue
        s_by.setdefault(p.six, []).append(r)
        day = b["day"]
        pool = np.flatnonzero(b["elig"] & (b["mat"] <= 5) & (day >= lo) & (day <= hi))
        if not len(pool):
            continue
        sm = ~np.isnan(b["s_px"]); s_day = day[sm]; s_px = b["s_px"][sm]
        for i in rng.choice(pool, size=k):
            t = day[i]
            j = np.searchsorted(s_day, t, side="right")
            if j >= len(s_day) or s_day[j] - t > 7:
                continue
            ed = int(s_day[j]); ep = float(s_px[j])
            ii = np.searchsorted(day, ed) - 1
            if ii < 0 or not np.isfinite(b["mid"][ii]) or ep > b["mid"][ii] + 0.25:
                continue
            r = entry_ret(b, ed, ep, cfg)
            if r is not None:
                c_all.append(r)
    s_all = np.concatenate([np.asarray(v) for v in s_by.values()])
    c_all = np.asarray(c_all)
    keys = list(s_by); boots = []
    for _ in range(n_boot):
        ks = rng.choice(len(keys), size=len(keys))
        sm = np.concatenate([np.asarray(s_by[keys[q]]) for q in ks]).mean()
        boots.append(sm - rng.choice(c_all, size=len(c_all)).mean())
    return {"n": len(s_all), "mean": float(s_all.mean()), "ctl_mean": float(c_all.mean()),
            "excess": float(s_all.mean() - c_all.mean()), "p": float((np.array(boots) <= 0).mean())}
