"""Strictly In-Sample (2003-2015) diagnostic decomposition of corporate bond
dislocation entries under the honest live_sim conventions (central: cpn_true,
coupon stops at first mid<40, unexplained low exits capped at 40, h=0.125 pt).

Purpose: understand WHERE the genuine alpha lives, WHERE the default/drawdown
losses come from, and why the cash-ledger book underperformed the unconstrained
entry signal. Zero OOS (2016+) data is touched in this script.

Run:
  python corps/research/granite_v2_diag.py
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
CENTRAL = {"dflt_px": 40.0, "cpn_mode": "after_breach", "gone_mode": "cap40", "h": 0.125}


def gather_is_trades(bonds, issuers, med, disc=2.0, maxmat=30):
    """Collect all limit-filtered dislocation candidates in IS (2003-2015)
    with full point-in-time entry features and honest 1y-hold + recovery-exit
    realized returns (strictly IS entries only)."""
    rows = []
    for six, b in bonds.items():
        m60 = b.get("med60")
        if m60 is None:
            continue
        day = b["day"]
        gate = b["elig"] & (b["mat"] <= maxmat) & (day >= IS_LO - 10) & (day <= IS_HI)
        idx = np.flatnonzero(((b["s_px"] - m60) <= -disc) & gate)
        if not len(idx):
            continue
        sm = ~np.isnan(b["s_px"]); s_day = day[sm]; s_px = b["s_px"][sm]
        seen = set()
        sib_list = issuers.get(six[:6], [])
        for i in idx:
            sd = int(day[i])
            j = np.searchsorted(s_day, sd, side="right")
            if j >= len(s_day) or s_day[j] - sd > 7:
                continue
            ed = int(s_day[j]); ep = float(s_px[j])
            if ed < IS_LO or ed > IS_HI or ed in seen:
                continue
            seen.add(ed)
            ii = np.searchsorted(day, ed, side="left") - 1
            if ii < 0 or not np.isfinite(b["mid"][ii]) or not np.isfinite(m60[ii]):
                continue
            lim = float(b["mid"][ii]) + 0.25
            if ep > lim:
                continue
            # Point-in-time features at ii (strictly prior to entry day ed)
            cs = float(b["cs"][ii]) if np.isfinite(b["cs"][ii]) else np.nan
            mat = int(b["mat"][ii])
            matf = float(b["matf"][ii]) if "matf" in b and np.isfinite(b["matf"][ii]) else float(mat)
            depth = float(m60[ii]) - ep
            depth_pct = depth / float(m60[ii]) if m60[ii] > 0 else np.nan
            prior_mid = float(b["mid"][ii])
            entry_edge = prior_mid - ep
            cpn = float(b.get("cpn_true", b.get("coupon_inv", b["coupon"])))
            dv_i = np.searchsorted(day, ed)
            dv = float(b["dv"][dv_i]) if "dv" in b and dv_i < len(day) and np.isfinite(b["dv"][dv_i]) else np.nan
            tc = float(b["tc"][dv_i]) if "tc" in b and dv_i < len(day) and np.isfinite(b["tc"][dv_i]) else np.nan
            amt = float(b.get("amt_out", np.nan))
            # G1 residual
            key = (int(day[ii]), int(np.clip(mat, 0, 10)))
            m_cs = med.get(key)
            g1_res = (np.log(cs) - m_cs) if (np.isfinite(cs) and cs > 0 and m_cs is not None and np.isfinite(m_cs)) else np.nan
            # G4 issuer-curve gap
            own = prior_mid - float(m60[ii])
            sibs = []
            for s6 in sib_list:
                if s6 == six:
                    continue
                sb = bonds[s6]
                sj = np.searchsorted(sb["day"], int(day[ii]), side="right") - 1
                if sj < 0 or int(day[ii]) - sb["day"][sj] > 10:
                    continue
                if np.isfinite(sb["mid"][sj]) and np.isfinite(sb["med60"][sj]):
                    sibs.append(float(sb["mid"][sj] - sb["med60"][sj]))
            g4_gap = (float(np.median(sibs)) - own) if len(sibs) >= 2 else np.nan
            # Compute honest returns for 90d, 180d, 365d fixed holds and recovery exit
            r365 = ls.entry_ret(b, ed, ep, CENTRAL, hold=365)
            if r365 is None:
                continue
            r180 = ls.entry_ret(b, ed, ep, CENTRAL, hold=180)
            r90 = ls.entry_ret(b, ed, ep, CENTRAL, hold=90)
            ex365 = ls.fixed_exit(b, ed, CENTRAL, hold=365)
            kind365 = ex365[2] if ex365 else "none"
            dflt365 = 1 if (ex365 and ex365[3] < 10**9) else 0
            # Year
            yr = int(pd.Timestamp(ed, unit="D").year)
            rows.append({
                "six": six, "iss": six[:6], "ed": ed, "yr": yr,
                "ep": ep, "prior_mid": prior_mid, "entry_edge": entry_edge,
                "depth": depth, "depth_pct": depth_pct, "cs": cs, "mat": mat, "matf": matf,
                "cpn": cpn, "dv": dv, "tc": tc, "amt": amt,
                "g1_res": g1_res, "g4_gap": g4_gap, "n_sibs": len(sibs),
                "r90": r90, "r180": r180, "r365": r365,
                "kind365": kind365, "dflt365": dflt365,
            })
    df = pd.DataFrame(rows)
    # Deduplicate overlapping per-bond entries (keep first within 60d cooldown) for clean table stats
    df = df.sort_values(["six", "ed"]).reset_index(drop=True)
    keep = []
    last_ed = {}
    for idx_r, r in enumerate(df.itertuples(index=False)):
        if r.ed - last_ed.get(r.six, -10**9) >= 90:
            keep.append(idx_r)
            last_ed[r.six] = r.ed
    return df.iloc[keep].reset_index(drop=True)


def bucket_table(df, col, bins, labels, title):
    print(f"\n=== {title} ===", flush=True)
    sub = df.copy()
    sub["_b"] = pd.cut(sub[col], bins=bins, labels=labels)
    res = {}
    for lbl in labels:
        g = sub[sub["_b"] == lbl]
        if len(g) == 0:
            continue
        r365 = g["r365"].dropna()
        r180 = g["r180"].dropna()
        r90 = g["r90"].dropna()
        dflt = g["dflt365"].mean()
        gone_low = (g["kind365"] == "gone_low").mean()
        sh_trade = r365.mean() / r365.std() if r365.std() > 0 else 0.0
        print(f"  {str(lbl):16} n={len(g):6d}  r90={r90.mean()*100:+6.2f}%  r180={r180.mean()*100:+6.2f}%  "
              f"r365={r365.mean()*100:+6.2f}%  med={r365.median()*100:+6.2f}%  win={(r365>0).mean()*100:4.1f}%  "
              f"sh={sh_trade:5.2f}  dflt={dflt*100:4.1f}%  goneL={gone_low*100:4.1f}%", flush=True)
        res[str(lbl)] = {
            "n": int(len(g)), "r90": float(r90.mean()), "r180": float(r180.mean()),
            "r365": float(r365.mean()), "med365": float(r365.median()),
            "win365": float((r365 > 0).mean()), "sh_trade": float(sh_trade),
            "dflt": float(dflt), "gone_low": float(gone_low),
        }
    return res


def main():
    bonds = e2.load_cache()
    issuers = {}
    for six in bonds:
        issuers.setdefault(six[:6], []).append(six)
    med = build_cs_median(bonds).to_dict()
    print(f"Loaded {len(bonds)} bonds. Gathering IS (2003-2015) trades (disc>=2, mat<=30)...", flush=True)
    df = gather_is_trades(bonds, issuers, med, disc=2.0, maxmat=30)
    print(f"Total deduplicated IS trades: {len(df)}", flush=True)

    # Filter to disc>=3, mat<=5 (GRANITE-XL base) vs full universe
    df_xl = df[(df["depth"] >= 3.0) & (df["mat"] <= 5)].copy()
    print(f"GRANITE-XL base (depth>=3, mat<=5): n={len(df_xl)}, mean r365={df_xl['r365'].mean()*100:+.2f}%, "
          f"win={(df_xl['r365']>0).mean()*100:.1f}%, dflt={df_xl['dflt365'].mean()*100:.1f}%", flush=True)

    out = {"total_is": len(df), "xl_base_is": len(df_xl)}
    out["by_cs_all"] = bucket_table(
        df[df["depth"] >= 3.0], "cs",
        [0, 0.01, 0.02, 0.035, 0.06, 0.10, 0.20, 10.0],
        ["<100bp", "100-200bp", "200-350bp", "350-600bp", "600-1000bp", "1000-2000bp", ">2000bp"],
        "By Credit Spread (depth>=3, all mat)"
    )
    out["by_cs_short"] = bucket_table(
        df_xl, "cs",
        [0, 0.01, 0.02, 0.035, 0.06, 0.10, 0.20, 10.0],
        ["<100bp", "100-200bp", "200-350bp", "350-600bp", "600-1000bp", "1000-2000bp", ">2000bp"],
        "By Credit Spread (depth>=3, mat<=5)"
    )
    out["by_ep_short"] = bucket_table(
        df_xl, "ep",
        [0, 50, 70, 80, 90, 98, 105, 200],
        ["<50", "50-70", "70-80", "80-90", "90-98", "98-105", ">105"],
        "By Entry Price (depth>=3, mat<=5)"
    )
    out["by_matf"] = bucket_table(
        df[df["depth"] >= 3.0], "matf",
        [0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 50.0],
        ["<1.5y", "1.5-2y", "2-3y", "3-5y", "5-7y", "7-10y", "10-15y", ">15y"],
        "By Exact Maturity matf (depth>=3)"
    )
    out["by_depth"] = bucket_table(
        df[df["mat"] <= 5], "depth",
        [2, 3, 4, 6, 10, 20, 100],
        ["2-3pt", "3-4pt", "4-6pt", "6-10pt", "10-20pt", ">20pt"],
        "By Dislocation Depth (mat<=5)"
    )
    out["by_entry_edge"] = bucket_table(
        df_xl, "entry_edge",
        [-0.3, 0.0, 0.5, 1.5, 3.0, 6.0, 100],
        ["-0.25..0", "0..0.5", "0.5..1.5", "1.5..3", "3..6", ">6"],
        "By Entry Edge (prior_mid - ep, depth>=3, mat<=5)"
    )
    out["by_g1"] = bucket_table(
        df_xl, "g1_res",
        [-10, -0.5, 0.0, 0.5, 1.0, 1.5, 10],
        ["<-0.5", "-0.5..0", "0..0.5", "0.5..1.0", "1.0..1.5", ">1.5"],
        "By G1 Log-Spread Residual (depth>=3, mat<=5)"
    )
    out["by_g4"] = bucket_table(
        df_xl.dropna(subset=["g4_gap"]), "g4_gap",
        [-100, 0, 2, 4, 8, 100],
        ["<0", "0..2", "2..4", "4..8", ">8"],
        "By G4 Issuer-Curve Gap (depth>=3, mat<=5, >=2 sibs)"
    )
    out["by_year"] = bucket_table(
        df_xl, "yr",
        [2002, 2004, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015],
        ["03-04", "05-06", "2007", "2008", "2009", "2010", "2011", "2012", "2013", "2014", "2015"],
        "By Entry Year (depth>=3, mat<=5)"
    )

    p = ROOT / "research" / "granite_v2_diag_is.json"
    p.write_text(json.dumps(out, default=float, indent=1))
    print(f"\nWrote {p}", flush=True)


if __name__ == "__main__":
    main()
