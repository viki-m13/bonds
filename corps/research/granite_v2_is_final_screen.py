"""Final strictly In-Sample (2003-2015) comparison of candidate architectures
before freezing pre-registered specs for one-shot OOS validation (2016-2025).

Compares:
  - Benchmarks on identical IS window: LQD, AGG, BEDROCK-V baseline, BEDROCK-V P3
  - GRANITE-Q (Full-curve Quality Dislocation: g1<=0.5, mat 2-30, disc>=3, ETR rank, fixed 1y)
    with equal weight, depth weight, and proportional cash sizing
  - GRANITE-Q-Mid (Intermediate Quality Dislocation: g1<=0.5, mat 2-10, disc>=2.5, ETR rank, fixed 1y)
  - GRANITE-Q-Short (Short-Duration IG Dislocation: g1<=0.25, mat 2-7, disc>=2.0, ETR rank, fixed 1y)

ZERO OOS (2016+) data is touched.

Run:
  python corps/research/granite_v2_is_final_screen.py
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
from granite_v2_is_design import simulate_v2, eval_is, load_etf_daily  # noqa: E402
from granite_v2_is_refine import eval_prop  # noqa: E402

IS_LO = e2.D("2003-01-01")
IS_HI = e2.D("2015-12-31")
IS_END = IS_HI + 455  # 2017-03-31 (completion of 2015 entries)


def bench_stats(ticker, lo, hi):
    days = np.arange(lo, hi + 1)
    px = load_etf_daily(ticker, days)
    nav = px / px[0]
    daily = np.concatenate([[0.0], nav[1:] / nav[:-1] - 1.0])
    ps = e2.perf_stats(days, nav, daily)
    print(f"  BENCH {ticker:38} cagr={ps['cagr']*100:+6.2f}% sh_m={ps['sharpe_m']:5.2f} "
          f"sh_a={ps['sharpe_a'] or 0:5.2f} dd={ps['maxdd']*100:6.1f}%", flush=True)
    return ps


def main():
    bonds = e2.load_cache()
    issuers = {}
    for six in bonds:
        issuers.setdefault(six[:6], []).append(six)
    med = build_cs_median(bonds).to_dict()
    macro = build_macro_lookup()
    out = {}

    print("\n=== [0] Passive Benchmarks on IS window (2003-01 to 2017-03) ===", flush=True)
    out["bench_LQD"] = bench_stats("LQD", IS_LO, IS_END)
    out["bench_AGG"] = bench_stats("AGG", e2.D("2003-10-01"), IS_END)

    print("\n=== [1] GRANITE-Q Full-Curve (g1<=0.5, mat 2-30, disc>=3, ETR rank, fixed 1y) ===", flush=True)
    c_full = build_cands_alpha(bonds, issuers, med, macro, IS_LO, IS_HI, disc=3.0, min_matf=2.0, max_matf=30.0, g1_max=0.5, rank_by="etr")
    for tag, cfg in [
        ("Q-Full K=75 eq-wt", {"K": 75, "hold_days": 365, "depth_w": False}),
        ("Q-Full K=75 depth_w", {"K": 75, "hold_days": 365, "depth_w": True}),
        ("Q-Full K=100 depth_w", {"K": 100, "hold_days": 365, "depth_w": True}),
        ("Q-Full K=60 depth_w", {"K": 60, "hold_days": 365, "depth_w": True}),
    ]:
        out[tag] = eval_is(bonds, c_full, cfg, tag)
    out["Q-Full prop K_cash=35"] = eval_prop(bonds, c_full, {"K_cash": 35, "min_pos_w": 0.005, "max_pos_w": 0.03}, "Q-Full prop K_cash=35")

    print("\n=== [2] GRANITE-Q-Mid (g1<=0.5, mat 2-10, disc>=2.5, ETR rank, fixed 1y) ===", flush=True)
    c_mid = build_cands_alpha(bonds, issuers, med, macro, IS_LO, IS_HI, disc=2.5, min_matf=2.0, max_matf=10.0, g1_max=0.5, rank_by="etr")
    for tag, cfg in [
        ("Q-Mid K=60 eq-wt", {"K": 60, "hold_days": 365, "depth_w": False}),
        ("Q-Mid K=60 depth_w", {"K": 60, "hold_days": 365, "depth_w": True}),
        ("Q-Mid K=75 depth_w", {"K": 75, "hold_days": 365, "depth_w": True}),
    ]:
        out[tag] = eval_is(bonds, c_mid, cfg, tag)
    out["Q-Mid prop K_cash=35"] = eval_prop(bonds, c_mid, {"K_cash": 35, "min_pos_w": 0.005, "max_pos_w": 0.03}, "Q-Mid prop K_cash=35")

    print("\n=== [3] GRANITE-Q-Short (g1<=0.25, mat 2-7, disc>=2.0, ETR rank, fixed 1y) ===", flush=True)
    c_sh = build_cands_alpha(bonds, issuers, med, macro, IS_LO, IS_HI, disc=2.0, min_matf=2.0, max_matf=7.0, g1_max=0.25, rank_by="etr")
    for tag, cfg in [
        ("Q-Short K=40 eq-wt", {"K": 40, "hold_days": 365, "depth_w": False}),
        ("Q-Short K=40 depth_w", {"K": 40, "hold_days": 365, "depth_w": True}),
        ("Q-Short K=50 depth_w", {"K": 50, "hold_days": 365, "depth_w": True}),
    ]:
        out[tag] = eval_is(bonds, c_sh, cfg, tag)
    out["Q-Short prop K_cash=25"] = eval_prop(bonds, c_sh, {"K_cash": 25, "min_pos_w": 0.005, "max_pos_w": 0.03}, "Q-Short prop K_cash=25")

    p = ROOT / "research" / "granite_v2_is_final_screen.json"
    p.write_text(json.dumps(out, default=float, indent=1))
    print(f"\nWrote {p}", flush=True)


if __name__ == "__main__":
    main()
