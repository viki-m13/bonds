"""BEDROCK-V live audit driver (2026-11). Walks the published live-replay
number (+13.3% OOS) step by step to a cash-ledger book with every live
friction switched on, and prints each step's increment.

  python corps/research/live_audit.py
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
from bedrock_v import build_cs_median  # noqa: E402
import live_sim as ls  # noqa: E402

MAXH = 455
FULL = (e2.D("2003-01-01"), e2.D("2025-03-31") - MAXH)
IS = (e2.D("2003-01-01"), e2.D("2015-12-31"))
OOS = (e2.D("2016-01-01"), e2.D("2025-03-31") - MAXH)


def renorm(bonds, res, label):
    """Old-convention NAV (daily renormalized, depth weights) on these fills."""
    fl = [e2.Fill(p.six, p.ed, p.ep, p.xd, p.xp, p.cpn, p.kind != "normal") for p in res["fills"]]
    w = [p.w for p in res["fills"]]
    out = {}
    for tag, sel in (("full", lambda f: True), ("oos", lambda f: OOS[0] <= f.entry_day <= OOS[1])):
        idx = [i for i, f in enumerate(fl) if sel(f)]
        days, nav, daily = e2.mtm_nav(bonds, [fl[i] for i in idx], weights=[w[i] for i in idx])
        ps = e2.perf_stats(days, nav, daily)
        r = np.array([fl[i].ret for i in idx])
        ps.update({"n": len(idx), "mean": float(r.mean())})
        print(f"  {label+' ['+tag+']':44} n={ps['n']:5} mean={ps['mean']*100:+6.2f}% "
              f"cagr={ps['cagr']*100:+6.2f}% sh_m={ps['sharpe_m']:5.2f} dd={ps['maxdd']*100:6.1f}%", flush=True)
        out[tag] = ps
    return out


def both(res, label):
    return {"full": ls.report(res, label + " [full]"),
            "oos": ls.report(res, label + " [OOS]", *OOS),
            "is": ls.report(res, label + " [IS]", *IS)}


def main():
    bonds = e2.load_cache()
    issuers = {}
    for six in bonds:
        issuers.setdefault(six[:6], []).append(six)
    med = build_cs_median(bonds).to_dict()
    cp = ROOT / "data" / "_live_cands.pkl"
    if cp.exists():
        cands = pickle.load(open(cp, "rb"))
    else:
        cands = ls.candidates(bonds, issuers, med, *FULL)
        pickle.dump(cands, open(cp, "wb"))
    print(f"gated candidates: {len(cands)}", flush=True)
    out = {}
    UNC = 10**7   # effectively unconstrained cash (old engines' assumption)

    print("\n[1] exit/coupon conventions, old renormalized NAV:", flush=True)
    legacy = {"K": UNC, "dflt_px": -1, "haircut_gone": 0.0, "legacy_gone": True}
    # legacy: emulate the old stale-at-entry+455 treatment of panel exits
    r = ls.simulate(bonds, cands, {**legacy, "maxh": MAXH})
    for p in r["fills"]:
        if p.kind.startswith("gone"):
            p.xd = p.ed + MAXH
        p.cpn = float(bonds[p.six].get("coupon_inv", p.cpn)) if p.cpn else p.cpn
    out["s1a_legacy"] = renorm(bonds, r, "1a legacy (reproduces replay)")
    r = ls.simulate(bonds, cands, {"K": UNC, "dflt_px": -1, "haircut_gone": 0.0})
    out["s1b_panel_exit"] = renorm(bonds, r, "1b + honest panel-exit dates")
    r = ls.simulate(bonds, cands, {"K": UNC, "dflt_px": 40.0, "haircut_gone": 0.0})
    out["s1c_dflt_cpn"] = renorm(bonds, r, "1c + no coupon on defaulted (<40)")
    r = ls.simulate(bonds, cands, {"K": UNC, "dflt_px": 40.0, "haircut_gone": 0.5})
    out["s1d_haircut"] = renorm(bonds, r, "1d + 50% haircut on unexplained exits")
    kinds = {}
    for p in r["fills"]:
        kinds.setdefault(p.kind, []).append(ls.trade_ret(p))
    out["kinds"] = {k: {"n": len(v), "mean": float(np.mean(v))} for k, v in kinds.items()}
    print("  exit kinds:", {k: (v["n"], round(v["mean"] * 100, 2)) for k, v in out["kinds"].items()}, flush=True)

    print("\n[2] cash-ledger book (fixed slots, T-bill on idle cash), conservative exits:", flush=True)
    base = {"dflt_px": 40.0, "haircut_gone": 0.5}
    for K in (50, 100, 150, 200, 300):
        out[f"s2_K{K}"] = both(ls.simulate(bonds, cands, {**base, "K": K}), f"2 cash book K={K}")

    print("\n[3] execution frictions at K=100:", flush=True)
    for tag, extra in (("h0125", {"h": 0.125}), ("h025", {"h": 0.25}),
                       ("limitfill", {"fill": "limit"}), ("limit_h0125", {"fill": "limit", "h": 0.125})):
        out[f"s3_{tag}"] = both(ls.simulate(bonds, cands, {**base, "K": 100, **extra}), f"3 K=100 {tag}")

    print("\n[4] capacity (K=100, limit fill + h=0.125, max 20% of day's TRACE $ volume):", flush=True)
    for aum in (5e6, 25e6, 100e6, 250e6):
        out[f"s4_aum{int(aum/1e6)}m"] = both(ls.simulate(bonds, cands, {**base, "K": 100, "fill": "limit",
                                                                       "h": 0.125, "aum": aum, "max_part": 0.2}),
                                              f"4 AUM ${aum/1e6:.0f}m")
    p = ROOT / "research" / "live_audit.json"
    p.write_text(json.dumps(out, default=float, indent=1))
    print(f"\nwrote {p}", flush=True)


if __name__ == "__main__":
    main()
