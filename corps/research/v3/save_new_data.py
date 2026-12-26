"""Commit-sized extract of the OSBAP 2026 release: the new months, and per-bond issuer/industry links."""
import sys, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
O = Path(__file__).resolve().parents[2] / "data"; f17 = sys.argv[1]; f02 = sys.argv[2]
c = ["cusip_id", "permno", "trd_exctn_dt", "pr", "prc_bid", "prc_ask", "credit_spread", "ytm", "bond_maturity", "mod_dur", "dvolume", "trade_count", "accall", "bond_amt_outstanding", "ff30num"]
n = pq.read_table(f17, columns=c, filters=[("trd_exctn_dt", ">", pd.Timestamp("2025-03-31"))]).to_pandas(); n[["credit_spread", "ytm"]] = n[["credit_spread", "ytm"]].astype("float32")
n.sort_values(["cusip_id", "trd_exctn_dt"]).to_parquet(O / "osbap2026_new_2025-04_2025-11.parquet", index=False, compression="zstd"); print(len(n), n.trd_exctn_dt.min(), n.trd_exctn_dt.max())
l = pd.concat(pq.read_table(f, columns=["cusip_id", "permno", "ff30num"]).to_pandas().drop_duplicates() for f in (f02, f17)).drop_duplicates(); l.to_parquet(O / "osbap2026_issuer_links.parquet", index=False, compression="zstd"); print(len(l))
