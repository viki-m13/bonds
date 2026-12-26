"""Flat (CSR) daily corporate-bond panel from the OSBAP 2026 release.

Writes two files into $V3_CACHE:
  research.npz  rows <= 2025-03-31            (everything we are allowed to study)
  holdout.npz   full history to 2025-11-28    (opened ONCE, after the spec is frozen)

  V3_CACHE=/dir python corps/research/v3/build_flat.py part1.parquet part2.parquet
"""
import os, sys, numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
OUT = os.environ["V3_CACHE"]; CUT = int(np.datetime64("2025-03-31", "D").astype(int))
COLS = ["cusip_id", "permno", "trd_exctn_dt", "pr", "prc_bid", "prc_ask", "credit_spread", "ytm", "bond_maturity",
        "mod_dur", "dvolume", "trade_count", "accall", "bond_amt_outstanding", "ff30num"]
t = pa.concat_tables([pq.read_table(f, columns=COLS) for f in sys.argv[1:]]).combine_chunks()
cus = pc.dictionary_encode(t["cusip_id"]).combine_chunks()
code = cus.indices.to_numpy().astype(np.int32); names = np.array(cus.dictionary.to_pylist())
day = t["trd_exctn_dt"].to_numpy().astype("datetime64[D]").astype(np.int32)
o = np.lexsort((day, code)); code, day = code[o], day[o]
g = lambda c, d=np.float32: t[c].to_numpy(zero_copy_only=False).astype(d)[o]
A = dict(day=day, mid=g("pr"), bid=g("prc_bid"), ask=g("prc_ask"), cs=g("credit_spread"), ytm=g("ytm"), mat=g("bond_maturity"),
         dur=g("mod_dur"), dv=g("dvolume"), tc=g("trade_count"), acc=g("accall"), amt=g("bond_amt_outstanding"))
permno = np.nan_to_num(g("permno", np.float64), nan=0).astype(np.int32); ff30 = g("ff30num", np.float32)
del t
ok = (A["mid"] > 1) & (A["mid"] < 400) & np.r_[True, (code[1:] != code[:-1]) | (day[1:] != day[:-1])]
code, permno, ff30 = code[ok], permno[ok], np.nan_to_num(ff30[ok], nan=0).astype(np.int8); A = {k: v[ok] for k, v in A.items()}
def save(m, fn):
    c = code[m]; B = {k: v[m] for k, v in A.items()}; u, st = np.unique(c, return_index=True); off = np.r_[st, len(c)].astype(np.int64)
    a, z = off[:-1], off[1:] - 1; span = B["day"][z] - B["day"][a]
    slope = (B["acc"][z].astype(float) - B["acc"][a]) / np.maximum(span, 1) * 365.25
    # short-lived bonds: back the coupon out of the last accrual level (accrued since issue unknown) -> ytm at first print
    cpn = np.where(span >= 60, slope, np.clip(B["ytm"][a] * 100, 0, 15)); cpn = np.clip(np.nan_to_num(cpn, nan=5.0), 0, 20)
    np.savez(f"{OUT}/{fn}", off=off, cusip=names[u], cpn=cpn.astype(np.float32), permno=permno[m][a], ff30=ff30[m][a], **B)
    print(fn, len(c), "rows", len(u), "bonds; day range", B["day"].min(), B["day"].max(), "cpn pct", np.percentile(cpn, [1, 50, 99]).round(2))
save(A["day"] <= CUT, "research.npz"); save(np.ones(len(code), bool), "holdout.npz")
