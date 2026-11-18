"""Supplementary OSBAP fields the original panel build dropped (2026-11).

The committed panel (corps/data/panel/) kept only price/yield/spread/volume
and stored maturity as integer years (dtype-mangled). The free OSBAP stage-1
source carries much more. This script extracts, for every CUSIP in the
committed panel:

  corps/data/bond_static.parquet   one row per bond
      six, coupon (true annual coupon from FISD-based coupon-payment steps:
      2 x median semiannual accpmt step; fallback = slope of cumulative
      accrual), mat_date (exact maturity date), amt_out (par outstanding,
      $000s as published), first_day, last_day, last_mat (exact years to
      maturity at the bond's last panel row), coupon_src
  corps/data/panel_supp/supp_YYYY.parquet   one row per bond-day
      six, date, mat_f (exact years to maturity), trade_count, dvolume
      ($mm), accall (cumulative accrued + paid coupon per 100 par)

Why it matters (see BEDROCK_LIVE_AUDIT.md): OSBAP drops every bond-day with
remaining maturity <= 1 year and bonds that lose their rating, so exits of
short-dated / distressed holdings can fall off the panel. Exact maturity and
the true coupon let the engine handle those exits honestly.

Source: https://openbondassetpricing.com/wp-content/uploads/2025/12/stage1_osbap_0k_volume_2025.zip

  python corps/scripts/build_osbap_supp.py /path/to/stage1_osbap_0k_volume_2025.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT_STATIC = ROOT / "data" / "bond_static.parquet"
OUT_SUPP = ROOT / "data" / "panel_supp"
COLS = ["cusip_id", "trd_exctn_dt", "bond_maturity", "trade_count", "dvolume",
        "accall", "accpmt", "bond_amt_outstanding"]


def main(src: str) -> None:
    import glob
    keep = set()
    for f in sorted(glob.glob(str(ROOT / "data" / "panel" / "osbap_*.parquet"))):
        keep |= set(pd.read_parquet(f, columns=["six"])["six"].unique())
    print(f"{len(keep)} committed bonds", flush=True)
    pf = pq.ParquetFile(src)
    parts = []
    for i in range(pf.num_row_groups):
        df = pf.read_row_group(i, columns=COLS).to_pandas()
        df["cusip_id"] = df["cusip_id"].astype(str)
        df = df[df["cusip_id"].isin(keep)]
        parts.append(df)
        print(f"  row group {i+1}/{pf.num_row_groups}", flush=True)
    raw = pd.concat(parts, ignore_index=True)
    del parts
    raw = raw.rename(columns={"cusip_id": "six", "trd_exctn_dt": "date"})
    raw = raw.sort_values(["six", "date"]).reset_index(drop=True)

    # ---- static per-bond
    print("static fields ...", flush=True)
    rows = []
    for six, g in raw.groupby("six", sort=False):
        d = g["date"].to_numpy()
        steps = np.diff(g["accpmt"].to_numpy(np.float64))
        pos = steps[(steps > 0.05) & (steps < 10)]
        src_c = "accpmt_step"
        if len(pos) >= 1:
            # most bonds pay semiannually; an annual payer shows ~c steps.
            # Disambiguate with the accrual slope.
            step = float(np.median(pos))
            yrs = (d[-1] - d[0]) / np.timedelta64(1, "D") / 365.25
            acc = g["accall"].to_numpy(np.float64)
            slope = (acc[-1] - acc[0]) / yrs if yrs > 0.5 else np.nan
            c = 2 * step
            if np.isfinite(slope) and abs(slope - step) < abs(slope - 2 * step):
                c = step
        else:
            yrs = (d[-1] - d[0]) / np.timedelta64(1, "D") / 365.25
            acc = g["accall"].to_numpy(np.float64)
            c = (acc[-1] - acc[0]) / yrs if yrs > 0.25 else np.nan
            src_c = "accall_slope"
        mat_date = (g["date"] + pd.to_timedelta(g["bond_maturity"] * 365.25, unit="D")).median()
        rows.append((six, float(c) if np.isfinite(c) else np.nan, mat_date.normalize(),
                     int(g["bond_amt_outstanding"].iloc[-1]), g["date"].iloc[0],
                     g["date"].iloc[-1], float(g["bond_maturity"].iloc[-1]), src_c))
    st = pd.DataFrame(rows, columns=["six", "coupon", "mat_date", "amt_out",
                                     "first_day", "last_day", "last_mat", "coupon_src"])
    st.to_parquet(OUT_STATIC, index=False)
    print(f"wrote {OUT_STATIC} ({len(st)} bonds); coupon pct 1/50/99 = "
          f"{np.nanpercentile(st.coupon, [1, 50, 99]).round(2).tolist()}", flush=True)

    # ---- per-day supplementary
    OUT_SUPP.mkdir(exist_ok=True)
    supp = pd.DataFrame({
        "six": raw["six"].astype("category"),
        "date": raw["date"],
        "mat_f": raw["bond_maturity"].astype(np.float32),
        "trade_count": raw["trade_count"].astype(np.int16),
        "dvolume": raw["dvolume"].astype(np.float32),
        "accall": raw["accall"].astype(np.float32),
    })
    for y, g in supp.groupby(supp["date"].dt.year):
        f = OUT_SUPP / f"supp_{y}.parquet"
        g2 = g.copy()
        g2["six"] = g2["six"].astype(str)
        g2.to_parquet(f, index=False, compression="zstd")
        print(f"  {f.name}: {len(g2):,} rows, {f.stat().st_size/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
