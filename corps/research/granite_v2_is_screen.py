"""Strictly In-Sample (2003-2015) systematic strategy design & ablation screen
on the HONEST cash-ledger simulator (live_sim.py conventions: central default
rules, cpn_true, coupon stops at first mid<40, unexplained low exits capped at
40, h=0.125 pt per side, T-bills on idle cash, no daily renormalization).

Also checks internal walk-forward consistency across IS1 (2003-2009) and
IS2 (2010-2015) so no single crisis/era drives selection.

ZERO OOS (2016+) data is loaded or evaluated here.

Run:
  python corps/research/granite_v2_is_screen.py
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


def build_candidates_flex(
    bonds, issuers, med, lo, hi,
    disc=3.0, disc_mode="pts",
    min_matf=1.5, max_matf=5.0,
    g1_max=None, g1_min=None,
    g4_gap=None,
    cs_max=None,
    min_ep=0.0,
    min_edge=-0.25,
    max_lim_off=0.25,
    min_dv=0.0,
):
    """Flexible strictly point-in-time candidate generator.
    All filters use data strictly at or before ii (prior to entry day ed).
    """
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
        if disc_mode == "pts":
            sig = (b["s_px"] - m60) <= -disc
        else:
            # percentage dislocation: (s_px - m60) / m60 <= -disc/100
            sig = ((b["s_px"] - m60) / np.where(m60 > 1.0, m60, np.nan)) <= -(disc / 100.0)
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
            if (prior_mid - ep) < min_edge:
                continue
            # Maturity check at ii
            mf_ii = float(matf[ii]) if np.isfinite(matf[ii]) else float(b["mat"][ii])
            if mf_ii < min_matf or mf_ii > max_matf:
                continue
            # Credit spread / G1 check at ii
            cs = float(b["cs"][ii]) if np.isfinite(b["cs"][ii]) else np.nan
            if cs_max is not None:
                if not (np.isfinite(cs) and cs <= cs_max):
                    continue
            if g1_max is not None or g1_min is not None:
                if not (np.isfinite(cs) and cs > 0):
                    continue
                key = (int(day[ii]), int(np.clip(b["mat"][ii], 0, 10)))
                m_cs = med.get(key)
                if m_cs is None or not np.isfinite(m_cs):
                    continue
                g1_res = np.log(cs) - m_cs
                if g1_max is not None and g1_res > g1_max:
                    continue
                if g1_min is not None and g1_res < g1_min:
                    continue
            # G4 issuer-curve check at ii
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
            if min_dv > 0 and "dv" in b:
                dvi = np.searchsorted(day, ed)
                if dvi >= len(day) or not np.isfinite(b["dv"][dvi]) or b["dv"][dvi] < min_dv:
                    continue
            out.append((ed, six, ep, lim, ii))
    out.sort()
    return out


def eval_is(bonds, cands, cfg, label):
    """Simulate on IS and report full IS, IS1 (2003-09), IS2 (2010-15)."""
    r = ls.simulate(bonds, cands, {**CENTRAL, **cfg})
    if r is None:
        print(f"  {label:42} EMPTY", flush=True)
        return None
    full = ls.report(r, label, IS_LO, IS_HI + 455)
    # Sub-period stats from the same NAV path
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

    print("\n=== [A] Quality Gate (G1 upper cap vs lower cap) at fixed 1y hold, K=100, equal weight ===", flush=True)
    for tag, g1_min, g1_max, max_matf in [
        ("BEDROCK-V (g1>=0, mat<=5)", 0.0, None, 5.0),
        ("No G1 (all spreads, mat<=5)", None, None, 5.0),
        ("Quality g1<=0.5 (mat<=5)", None, 0.5, 5.0),
        ("Quality g1<=0.25 (mat<=5)", None, 0.25, 5.0),
        ("Quality g1<=0.0 (mat<=5)", None, 0.0, 5.0),
        ("Quality g1<=0.5 (mat 2-10)", None, 0.5, 10.0),
        ("Quality g1<=0.5 (mat 2-30)", None, 0.5, 30.0),
        ("Quality g1<=0.25 (mat 2-30)", None, 0.25, 30.0),
        ("Quality g1<=0.0 (mat 2-30)", None, 0.0, 30.0),
    ]:
        cands = build_candidates_flex(
            bonds, issuers, med, IS_LO, IS_HI,
            disc=3.0, min_matf=2.0, max_matf=max_matf,
            g1_min=g1_min, g1_max=g1_max,
        )
        out[tag] = eval_is(bonds, cands, {"K": 100, "exit": "fixed", "depth_w": False}, tag)

    print("\n=== [B] Hold Period & Exit Rule on Quality (g1<=0.5, mat 2-30, K=100, eq-wt) ===", flush=True)
    c_q = build_candidates_flex(
        bonds, issuers, med, IS_LO, IS_HI,
        disc=3.0, min_matf=2.0, max_matf=30.0, g1_max=0.5,
    )
    for tag, cfg in [
        ("recovery exit (21..455d)", {"K": 100, "depth_w": False}),
        ("recovery exit (minh=5d)", {"K": 100, "minh": 5, "depth_w": False}),
        ("fixed 365d hold", {"K": 100, "exit": "fixed", "depth_w": False}),
        ("recovery exit + depth_w", {"K": 100, "depth_w": True}),
        ("fixed 365d + depth_w", {"K": 100, "exit": "fixed", "depth_w": True}),
    ]:
        out["B_" + tag] = eval_is(bonds, c_q, cfg, "B: " + tag)

    print("\n=== [C] Portfolio Concentration K & Pacing on Quality (g1<=0.5, mat 2-30, fixed 1y) ===", flush=True)
    for K in (30, 50, 75, 100, 150):
        out[f"C_K{K}"] = eval_is(bonds, c_q, {"K": K, "exit": "fixed", "depth_w": False}, f"C: K={K} eq-wt")
    for K, pace in [(50, 10), (50, 15), (75, 15), (100, 20)]:
        out[f"C_K{K}_p{pace}"] = eval_is(
            bonds, c_q, {"K": K, "pace": pace, "exit": "fixed", "depth_w": False}, f"C: K={K} pace={pace}/30d"
        )

    print("\n=== [D] Dislocation Depth & Entry Edge on Quality (g1<=0.5, mat 2-30, K=50) ===", flush=True)
    for disc, min_edge in [(2.0, 0.0), (3.0, 0.0), (3.0, 0.5), (4.0, 0.0), (4.0, 0.5), (5.0, 0.0)]:
        cc = build_candidates_flex(
            bonds, issuers, med, IS_LO, IS_HI,
            disc=disc, min_matf=2.0, max_matf=30.0, g1_max=0.5, min_edge=min_edge,
        )
        tag = f"D_d{disc}_e{min_edge}"
        out[tag] = eval_is(bonds, cc, {"K": 50, "exit": "fixed", "depth_w": False}, f"D: disc>={disc} edge>={min_edge}")

    p = ROOT / "research" / "granite_v2_is_screen.json"
    p.write_text(json.dumps(out, default=float, indent=1))
    print(f"\nWrote {p}", flush=True)


if __name__ == "__main__":
    main()
