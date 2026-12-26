"""Assemble corps/data/cef_daily.parquet from the Yahoo pulls (price, adjusted price, volume, NAV) with a fund-type tag."""
import pandas as pd, sys; from cef import DAT
S = sys.argv[1]; import re; src = open(S + "/cef_dl2.py").read(); G = eval(re.search(r"G=(\{.*?\})\n", src, re.S).group(1)); typ = {t: k for k, v in G.items() for t in v}; out = []
for p, n in ((pd.read_pickle(S + "/cef_px.pkl"), pd.read_pickle(S + "/cef_nav.pkl")), (pd.read_pickle(S + "/cef2_0.pkl"), pd.read_pickle(S + "/cef2_1.pkl"))):
    for t in p["Close"].columns:
        c = p["Close"][t].dropna(); x = f"X{t}X"
        if len(c) and x in n["Close"] and n["Close"][x].notna().sum() > 250: out.append(pd.DataFrame(dict(date=pd.to_datetime(c.index), fund=t, type="corp" if t not in typ or p["Close"].shape[1] < 90 else typ[t], close=c.values, adj=p["Adj Close"][t].reindex(c.index).values, volume=p["Volume"][t].reindex(c.index).values, nav=n["Close"][x].reindex(c.index).values)))
d = pd.concat(out).drop_duplicates(["date", "fund"]); d.to_parquet(DAT, index=False, compression="zstd"); print(d.groupby("type").fund.nunique().to_dict(), len(d), round(DAT.stat().st_size / 1e6, 1), "MB", d.date.max())
