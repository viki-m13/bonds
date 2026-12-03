"""Strictly In-Sample (2003-2015) alpha discovery on the HONEST cash-ledger
simulator (live_sim.py central conventions: cpn_true, coupon stops at first
mid<40, unexplained low exits capped at 40, h=0.125 pt per side, T-bills on
idle cash).

Tests economically grounded hypotheses:
  [1] Credit-spread widening confirmation (cs > cs_med60) to filter out pure
      Treasury-rate selloffs
  [2] Total Expected Return (Carry + Pull-to-Par + Entry Edge + Dislocation)
      ranking & quality-bounded sweet spot (BBB / BB crossover vs IG vs HY)
  [3] Position weighting (equal vs entry-edge vs carry vs depth)
  [4] Macro Regime Overlay (strictly lagged FRED HY OAS & DGS10):
      - Rate-hike duration cap (avoid long-duration rate bear markets)
      - Credit-blowout falling-knife pacing
  [5] Two-sleeve combination (Short-IG high-Sharpe core + Crossover/Full-curve
      high-carry dislocation)

ZERO OOS (2016+) data is loaded or evaluated.

Run:
  python corps/research/granite_v2_is_alpha.py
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
from granite_v2_is_design import simulate_v2, eval_is, IS_LO, IS_HI, IS1_HI, IS2_LO, CENTRAL  # noqa: E402


def load_fred_series(name: str) -> tuple[np.ndarray, np.ndarray]:
    p = REPO / "data" / "fred" / f"{name}.csv"
    df = pd.read_csv(p)
    dcol = df.columns[0]
    vcol = df.columns[1]
    df[vcol] = pd.to_numeric(df[vcol], errors="coerce")
    df = df.dropna(subset=[vcol])
    d = pd.to_datetime(df[dcol]).values.astype("datetime64[D]").astype(np.int64)
    v = df[vcol].to_numpy(dtype=np.float64)
    return d, v


def build_macro_lookup():
    """Strictly causal (t-1) daily macro state lookup from FRED."""
    d_hy, v_hy = load_fred_series("BAMLH0A0HYM2")
    d_10, v_10 = load_fred_series("DGS10")
    s_hy = pd.Series(v_hy, index=d_hy)
    s_10 = pd.Series(v_10, index=d_10)
    # Rolling stats strictly up to day t
    hy_ma20 = s_hy.rolling(20, min_periods=5).mean()
    hy_min60 = s_hy.rolling(60, min_periods=10).min()
    d10_ma120 = s_10.rolling(120, min_periods=20).mean()
    d10_chg60 = s_10 - s_10.shift(60)
    return {
        "hy_d": d_hy, "hy": v_hy, "hy_ma20": hy_ma20.to_numpy(), "hy_min60": hy_min60.to_numpy(),
        "d10_d": d_10, "d10": v_10, "d10_ma120": d10_ma120.to_numpy(), "d10_chg60": d10_chg60.to_numpy(),
    }


def macro_at(macro, day_int):
    """Return strictly prior-day (< day_int) macro indicators."""
    i_hy = np.searchsorted(macro["hy_d"], day_int, side="left") - 1
    i_10 = np.searchsorted(macro["d10_d"], day_int, side="left") - 1
    hy = float(macro["hy"][i_hy]) if i_hy >= 0 else np.nan
    hy_ma20 = float(macro["hy_ma20"][i_hy]) if i_hy >= 0 else np.nan
    hy_min60 = float(macro["hy_min60"][i_hy]) if i_hy >= 0 else np.nan
    d10 = float(macro["d10"][i_10]) if i_10 >= 0 else np.nan
    d10_ma120 = float(macro["d10_ma120"][i_10]) if i_10 >= 0 else np.nan
    d10_chg60 = float(macro["d10_chg60"][i_10]) if i_10 >= 0 else np.nan
    return hy, hy_ma20, hy_min60, d10, d10_ma120, d10_chg60


def precompute_cs_med60(bonds):
    """Attach strictly point-in-time trailing 60-obs median credit spread (shifted by 1)."""
    for six, b in bonds.items():
        if "cs_med60" in b:
            continue
        cs = b["cs"]
        if len(cs) < 5:
            b["cs_med60"] = np.full(len(cs), np.nan, dtype=np.float32)
            continue
        s = pd.Series(cs).shift(1).rolling(60, min_periods=5).median().to_numpy(dtype=np.float32)
        b["cs_med60"] = s


def build_cands_alpha(
    bonds, issuers, med, macro, lo, hi,
    disc=3.0,
    min_matf=2.0, max_matf=30.0,
    g1_max=0.5, g1_min=None,
    cs_max=None, cs_min=None,
    min_ep=0.0, max_ep=200.0,
    min_edge=-0.25,
    cs_widen_min=None,      # require cs[ii] - cs_med60[ii] >= cs_widen_min (e.g. 0.002 = 20bp)
    min_cpn=0.0,
    min_carry=0.0,          # cpn_true / ep >= min_carry
    rate_cap_mat=None,      # if DGS10 > DGS10_ma120 + 0.35, cap max_matf to rate_cap_mat
    credit_guard=False,     # if HY OAS > 1.35 * min60 and > ma20, require g1_res <= 0.0
    rank_by="etr",          # "etr" | "carry" | "depth" | "edge" | "cusip" | "etr_q"
):
    """Point-in-time candidate generator with credit-spread widening, carry,
    macro regime guards, and total-expected-return ranking."""
    out = []
    # Cache macro by day for speed
    macro_cache = {}
    for six, b in bonds.items():
        m60 = b.get("med60")
        if m60 is None:
            continue
        day = b["day"]
        matf = b.get("matf")
        if matf is None:
            matf = b["mat"].astype(np.float32)
        cpn = float(b.get("cpn_true", b.get("coupon_inv", b["coupon"])))
        if cpn < min_cpn:
            continue
        gate = b["elig"] & (matf >= min_matf) & (matf <= max_matf) & (day >= lo - 10) & (day <= hi)
        idx = np.flatnonzero(((m60 - b["s_px"]) >= disc) & gate)
        if not len(idx):
            continue
        sm = ~np.isnan(b["s_px"]); s_day = day[sm]; s_px = b["s_px"][sm]
        seen = set()
        cs_m60 = b.get("cs_med60")
        for i in idx:
            sd = int(day[i])
            j = np.searchsorted(s_day, sd, side="right")
            if j >= len(s_day) or s_day[j] - sd > 7:
                continue
            ed = int(s_day[j]); ep = float(s_px[j])
            if ed < lo or ed > hi or ed in seen:
                continue
            seen.add(ed)
            if ep < min_ep or ep > max_ep:
                continue
            ii = np.searchsorted(day, ed, side="left") - 1
            if ii < 0 or not np.isfinite(b["mid"][ii]) or not np.isfinite(m60[ii]):
                continue
            prior_mid = float(b["mid"][ii])
            lim = prior_mid + 0.25
            if ep > lim:
                continue
            edge = prior_mid - ep
            if edge < min_edge:
                continue
            mf_ii = float(matf[ii]) if np.isfinite(matf[ii]) else float(b["mat"][ii])
            if mf_ii < min_matf or mf_ii > max_matf:
                continue
            carry = cpn / ep
            if carry < min_carry:
                continue
            cs = float(b["cs"][ii]) if np.isfinite(b["cs"][ii]) else np.nan
            if cs_max is not None and not (np.isfinite(cs) and cs <= cs_max):
                continue
            if cs_min is not None and not (np.isfinite(cs) and cs >= cs_min):
                continue
            if cs_widen_min is not None:
                if cs_m60 is None or not (np.isfinite(cs) and np.isfinite(cs_m60[ii])):
                    continue
                if (cs - float(cs_m60[ii])) < cs_widen_min:
                    continue
            # G1 check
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
            # Macro guards (strictly prior-day)
            if rate_cap_mat is not None or credit_guard:
                mc = macro_cache.get(ed)
                if mc is None:
                    mc = macro_at(macro, ed)
                    macro_cache[ed] = mc
                hy, hy_ma20, hy_min60, d10, d10_ma120, d10_chg60 = mc
                if rate_cap_mat is not None and np.isfinite(d10) and np.isfinite(d10_ma120):
                    if (d10 - d10_ma120) > 0.35 and mf_ii > rate_cap_mat:
                        continue
                if credit_guard and np.isfinite(hy) and np.isfinite(hy_min60) and np.isfinite(hy_ma20):
                    if hy > hy_min60 * 1.35 and hy > hy_ma20 and g1_res > 0.0:
                        continue

            depth = float(m60[ii]) - ep
            pull_par = (100.0 - ep) / (ep * max(mf_ii, 1.0))
            edge_pct = edge / ep
            depth_pct = depth / ep
            if rank_by == "etr":
                # Expected 1y return proxy: carry + pull-to-par + immediate entry edge + 0.5*reversion
                score = carry + pull_par + edge_pct + 0.5 * depth_pct
                rk = -score
            elif rank_by == "etr_q":
                # Risk-adjusted expected return (penalize spread residual)
                score = (carry + pull_par + edge_pct + 0.5 * depth_pct) / (1.0 + max(g1_res, 0.0))
                rk = -score
            elif rank_by == "carry":
                rk = -(carry + pull_par)
            elif rank_by == "depth":
                rk = -depth
            elif rank_by == "edge":
                rk = -edge
            else:
                rk = 0.0
            out.append((ed, rk, six, ep, lim, ii))
    out.sort()
    return [(ed, six, ep, lim, ii) for ed, rk, six, ep, lim, ii in out]


def main():
    bonds = e2.load_cache()
    print(f"Loaded {len(bonds)} bonds. Precomputing trailing 60-obs cs median...", flush=True)
    precompute_cs_med60(bonds)
    issuers = {}
    for six in bonds:
        issuers.setdefault(six[:6], []).append(six)
    med = build_cs_median(bonds).to_dict()
    macro = build_macro_lookup()
    out = {}

    print("\n=== [1] Credit-Spread Widening Confirmation (cs - cs_med60 >= X) ===", flush=True)
    for tag, csw in [
        ("no cs_widen (baseline q<=0.5)", None),
        ("cs_widen >= 0bp", 0.0),
        ("cs_widen >= 15bp", 0.0015),
        ("cs_widen >= 30bp", 0.0030),
        ("cs_widen >= 50bp", 0.0050),
    ]:
        c = build_cands_alpha(bonds, issuers, med, macro, IS_LO, IS_HI, disc=3.0, g1_max=0.5, cs_widen_min=csw, rank_by="etr")
        out["1_" + tag] = eval_is(bonds, c, {"K": 75, "hold_days": 365}, tag)

    print("\n=== [2] Quality-Carry Sweet Spot (g1_max x min_ep x cs_max x rank_by) ===", flush=True)
    for tag, kw, K in [
        ("g1<=0.5 ep>=80 rank=etr K=75", dict(g1_max=0.5, min_ep=80, rank_by="etr"), 75),
        ("g1<=0.75 ep>=80 rank=etr K=75", dict(g1_max=0.75, min_ep=80, rank_by="etr"), 75),
        ("g1<=1.0 ep>=80 rank=etr K=75", dict(g1_max=1.0, min_ep=80, rank_by="etr"), 75),
        ("g1<=0.75 ep>=85 rank=etr K=75", dict(g1_max=0.75, min_ep=85, rank_by="etr"), 75),
        ("g1<=0.5 ep>=85 rank=etr_q K=75", dict(g1_max=0.5, min_ep=85, rank_by="etr_q"), 75),
        ("g1<=0.75 cs<=6% ep>=80 rank=etr K=75", dict(g1_max=0.75, cs_max=0.06, min_ep=80, rank_by="etr"), 75),
        ("g1<=1.0 cs<=8% ep>=80 rank=etr K=75", dict(g1_max=1.0, cs_max=0.08, min_ep=80, rank_by="etr"), 75),
        ("g1<=0.75 ep>=80 carry>=5% rank=etr K=60", dict(g1_max=0.75, min_ep=80, min_carry=0.05, rank_by="etr"), 60),
        ("g1<=0.75 ep>=80 carry>=6% rank=etr K=50", dict(g1_max=0.75, min_ep=80, min_carry=0.06, rank_by="etr"), 50),
        ("g1<=1.0 ep>=75 carry>=6% rank=etr K=60", dict(g1_max=1.0, min_ep=75, min_carry=0.06, rank_by="etr"), 60),
    ]:
        c = build_cands_alpha(bonds, issuers, med, macro, IS_LO, IS_HI, disc=3.0, **kw)
        out["2_" + tag] = eval_is(bonds, c, {"K": K, "hold_days": 365}, tag)

    print("\n=== [3] Macro Regime Guards (rate_cap_mat + credit_guard) + cs_widen ===", flush=True)
    for tag, kw, K in [
        ("g1<=0.75 ep>=80 + rate_cap<=7y", dict(g1_max=0.75, min_ep=80, rate_cap_mat=7.0, rank_by="etr"), 75),
        ("g1<=0.75 ep>=80 + credit_guard", dict(g1_max=0.75, min_ep=80, credit_guard=True, rank_by="etr"), 75),
        ("g1<=0.75 ep>=80 + both guards", dict(g1_max=0.75, min_ep=80, rate_cap_mat=7.0, credit_guard=True, rank_by="etr"), 75),
        ("g1<=0.75 ep>=80 + cs_widen>=15bp + both", dict(g1_max=0.75, min_ep=80, cs_widen_min=0.0015, rate_cap_mat=7.0, credit_guard=True, rank_by="etr"), 60),
        ("g1<=0.5 ep>=80 + cs_widen>=15bp + both", dict(g1_max=0.5, min_ep=80, cs_widen_min=0.0015, rate_cap_mat=7.0, credit_guard=True, rank_by="etr"), 60),
        ("g1<=0.75 ep>=80 carry>=5% + both guards", dict(g1_max=0.75, min_ep=80, min_carry=0.05, rate_cap_mat=7.0, credit_guard=True, rank_by="etr"), 60),
    ]:
        c = build_cands_alpha(bonds, issuers, med, macro, IS_LO, IS_HI, disc=3.0, **kw)
        out["3_" + tag] = eval_is(bonds, c, {"K": K, "hold_days": 365}, tag)

    print("\n=== [4] Dynamic Sizing & Depth Weighting on top IS candidate ===", flush=True)
    c_top = build_cands_alpha(bonds, issuers, med, macro, IS_LO, IS_HI, disc=3.0, g1_max=0.75, min_ep=80, rank_by="etr")
    for tag, cfg in [
        ("K=75 fixed_K eq-wt", {"K": 75, "hold_days": 365, "depth_w": False}),
        ("K=75 fixed_K depth_w", {"K": 75, "hold_days": 365, "depth_w": True}),
        ("K=60 fixed_K depth_w", {"K": 60, "hold_days": 365, "depth_w": True}),
        ("K=50 fixed_K depth_w", {"K": 50, "hold_days": 365, "depth_w": True}),
        ("K=75 avail_slot max3%", {"K": 75, "hold_days": 365, "size_mode": "avail_slot", "max_pos_w": 0.03}),
        ("K=50 avail_slot max4%", {"K": 50, "hold_days": 365, "size_mode": "avail_slot", "max_pos_w": 0.04}),
    ]:
        out["4_" + tag] = eval_is(bonds, c_top, cfg, tag)

    p = ROOT / "research" / "granite_v2_is_alpha.json"
    p.write_text(json.dumps(out, default=float, indent=1))
    print(f"\nWrote {p}", flush=True)


if __name__ == "__main__":
    main()
