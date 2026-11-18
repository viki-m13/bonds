"""BEDROCK-V improvement screen under the HONEST live simulator (2026-11).

Pre-registered (written before any result was produced):
  baseline  BEDROCK-V as published (recovery exit, 455d max hold)
  P1 pace   at most 25 new entries per trailing 30 days (K=100): spread
            crisis-cluster vintages instead of spending all cash on the first
            (falling-knife) days of a dislocation wave
  P2 tstop  max hold 270d (recycle capital out of stale losers sooner)
  P3 fixed  plain 1y hold (no recovery exit)
  P4 nodist skip entries with ask < 70 (default-dominated)
  P5 deep   depth floor 6 pts below the 60d median (DISCLOSED: the depth
            gradient was seen on the full sample in the audit diagnostics)
Conventions: 'central' (coupon stops at first mid < 40; unexplained low
panel exits at min(last bid, 40)), cash-ledger K=100, h = 1/8 pt.
Selection on IS 2003-2015 ONLY (candidates restricted to IS entry dates).
Admission: IS CAGR AND IS Sharpe(m) both above baseline. Admitted rules are
then combined and run ONCE on OOS (`python corps/research/live_improve.py oos`).
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import engine2 as e2  # noqa: E402
import live_sim as ls  # noqa: E402
from live_audit import IS, OOS  # noqa: E402

CENTRAL = {"dflt_px": 40.0, "cpn_mode": "after_breach", "gone_mode": "cap40", "h": 0.125}
RULES = {
    "baseline": {},
    "P1_pace": {"pace": 25},
    "P2_tstop270": {"maxh": 270},
    "P3_fixed1y": {"exit": "fixed"},
    "P4_nodist70": {"min_ep": 70},
    "P5_deep6": {"min_depth": 6},
}


def run(window, rules, K=100):
    bonds = e2.load_cache()
    cands = pickle.load(open(ROOT / "data" / "_live_cands.pkl", "rb"))
    lo, hi = window
    cands = [c for c in cands if lo <= c[0] <= hi]
    out = {}
    for name, extra in rules.items():
        r = ls.simulate(bonds, cands, {**CENTRAL, "K": K, **extra})
        out[name] = ls.report(r, f"{name} K={K}", lo, hi + 455)
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "is"
    if mode == "is":
        out = {}
        for K in (100, 200):
            print(f"\n[IS screen K={K}]", flush=True)
            out[f"K{K}"] = run(IS, RULES, K)
        (ROOT / "research" / "live_improve_is.json").write_text(json.dumps(out, default=float, indent=1))
    else:
        combo = json.loads(sys.argv[2])
        out = {}
        for K in (100, 200):
            print(f"\n[ONE-SHOT OOS K={K}]", flush=True)
            out[f"K{K}"] = run(OOS, {"baseline": {}, "combo": combo}, K)
        (ROOT / "research" / "live_improve_oos.json").write_text(json.dumps(out, default=float, indent=1))
