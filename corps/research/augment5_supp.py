"""Fifth cache augmentation (2026-11): attach the supplementary OSBAP fields
(corps/data/bond_static.parquet + corps/data/panel_supp/) to the cache.

Adds per bond:
  cpn_true   true annual coupon (FISD coupon-payment steps via OSBAP accpmt)
  mat_day    exact maturity date (int days since epoch)
  last_mat   exact years-to-maturity at the bond's last panel row
  amt_out    par amount outstanding ($000s)
  matf       per-row exact years to maturity
  tc         per-row trade count
  dv         per-row dollar volume ($mm)

  python corps/research/augment5_supp.py
"""
from __future__ import annotations

import glob
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import engine2 as e2  # noqa: E402


def main():
    bonds = e2.load_cache()
    st = pd.read_parquet(ROOT / "data" / "bond_static.parquet").set_index("six")
    sp = pd.concat(pd.read_parquet(f, columns=["six", "date", "mat_f", "trade_count", "dvolume"])
                   for f in sorted(glob.glob(str(ROOT / "data" / "panel_supp" / "supp_*.parquet"))))
    sp["day"] = sp["date"].values.astype("datetime64[D]").astype(np.int32)
    print(f"{len(bonds)} bonds, {len(sp):,} supp rows", flush=True)
    for k, (six, g) in enumerate(sp.groupby("six", sort=False)):
        b = bonds.get(six)
        if b is None:
            continue
        g = g.sort_values("day")
        d = g["day"].to_numpy()
        idx = np.searchsorted(d, b["day"])
        idx = np.clip(idx, 0, len(d) - 1)
        ok = d[idx] == b["day"]
        for col, key, dt in (("mat_f", "matf", np.float32), ("trade_count", "tc", np.float32),
                             ("dvolume", "dv", np.float32)):
            v = g[col].to_numpy(np.float64)[idx]
            b[key] = np.where(ok, v, np.nan).astype(dt)
        if k % 10000 == 0:
            print(f"  {k} ...", flush=True)
    for six, b in bonds.items():
        if six in st.index:
            r = st.loc[six]
            b["cpn_true"] = float(r["coupon"]) if np.isfinite(r["coupon"]) else float(b.get("coupon_inv", b["coupon"]))
            b["mat_day"] = int(np.datetime64(r["mat_date"], "D").astype(np.int64))
            b["last_mat"] = float(r["last_mat"])
            b["amt_out"] = float(r["amt_out"])
    cmp = np.array([(b["cpn_true"], b.get("coupon_inv", np.nan), b["coupon"]) for b in bonds.values()
                    if "cpn_true" in b])
    d1 = cmp[:, 0] - cmp[:, 1]; d2 = cmp[:, 0] - cmp[:, 2]
    print(f"true - inverted coupon: median {np.nanmedian(d1):+.3f}, MAE {np.nanmedian(np.abs(d1)):.3f}", flush=True)
    print(f"true - YTW proxy coupon: median {np.nanmedian(d2):+.3f}, MAE {np.nanmedian(np.abs(d2)):.3f}", flush=True)
    with open(e2.CACHE, "wb") as f:
        pickle.dump(bonds, f, protocol=5)
    print(f"rewrote cache ({e2.CACHE.stat().st_size/1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
