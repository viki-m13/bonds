"""BEDROCK-V live audit, part 2: convention sensitivity grid.

Three convention sets for the two data problems the 2026-11 audit found
(OSBAP panel exits; phantom coupons on defaulted bonds):
  legacy   : coupon always accrues; panel exits sold at last bid (no haircut)
  central  : coupon stops the day the mid first trades < 40 (default proxy);
             unexplained low exits (< 80) valued at min(last bid, 40)
  stress   : no coupon for the whole hold if mid ever < 40; unexplained
             low exits haircut 50%
For each: (i) entry alpha = 1y-hold excess vs random entries in the same
bonds under the same conventions; (ii) old-style renormalized NAV;
(iii) cash-ledger book K in {100, 200} with h = 1/8 pt.

  python corps/research/live_audit2.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import engine2 as e2  # noqa: E402
import live_sim as ls  # noqa: E402
from live_audit import renorm, both, FULL, IS, OOS  # noqa: E402

CONV = {
    "legacy": {"dflt_px": -1, "haircut_gone": 0.0, "gone_mode": "haircut"},
    "central": {"dflt_px": 40.0, "cpn_mode": "after_breach", "gone_mode": "cap40"},
    "stress": {"dflt_px": 40.0, "cpn_mode": "none_if_breach", "gone_mode": "haircut", "haircut_gone": 0.5},
}


def main(cands_path=None, tag="v", convs=None):
    bonds = e2.load_cache()
    cands = pickle.load(open(cands_path or ROOT / "data" / "_live_cands.pkl", "rb"))
    out = {}
    for name in (convs or CONV):
        cv = CONV[name]
        print(f"\n===== conventions: {name} =====", flush=True)
        r = ls.simulate(bonds, cands, {**cv, "K": 10**7})
        o = {"renorm": renorm(bonds, r, f"{name} renorm NAV")}
        for wl, (lo, hi) in (("IS", IS), ("OOS", OOS)):
            ex = ls.excess_test(bonds, r["fills"], cv, lo, hi)
            o[f"excess_{wl}"] = ex
            print(f"  {name} 1y entry excess {wl}: n={ex['n']} strat={ex['mean']*100:+.2f}% "
                  f"ctl={ex['ctl_mean']*100:+.2f}% excess={ex['excess']*100:+.2f}% p={ex['p']:.4f}", flush=True)
        for K in (100, 200):
            o[f"cash_K{K}"] = both(ls.simulate(bonds, cands, {**cv, "K": K, "h": 0.125}),
                                   f"{name} cash K={K} h=1/8")
        out[name] = o
    p = ROOT / "research" / f"live_audit2_{tag}.json"
    p.write_text(json.dumps(out, default=float, indent=1))
    print(f"\nwrote {p}", flush=True)


if __name__ == "__main__":
    main()
