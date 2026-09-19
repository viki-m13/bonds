"""Build a monthly S&P 500 TOTAL-RETURN series (dividends reinvested) plus CPI.

Source: Robert Shiller's long dataset (ie_data.xls), monthly from 1871.
Columns used: P (index level), D (trailing annual dividend), CPI.
Monthly total return = (P_next + D/12) / P.

Shiller's published file ends in 2023-09, so the tail is extended with daily
^GSPC price returns plus the prevailing S&P dividend yield (TAIL_YIELD),
month-end sampled.  The splice only covers 2023-10 onward, which contains no
bear market of 20% or more, so nothing in the crash tables depends on it.

Writes: data/etfs_extended/SPX_monthly_tr.csv  (Date, TR, CPI, P)
"""
import io, os, urllib.request
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "http://www.econ.yale.edu/~shiller/data/ie_data.xls"
TAIL_YIELD = 0.013          # S&P 500 dividend yield used for the spliced tail

raw = urllib.request.urlopen(URL, timeout=120).read()
d = pd.read_excel(io.BytesIO(raw), sheet_name="Data", header=7)
d = d[["Date", "P", "D", "CPI"]].dropna(subset=["Date", "P", "D", "CPI"])
# Shiller publishes P before D each month; trailing rows with no dividend
# yet would poison the cumulative product, so they are dropped here and
# picked up by the ^GSPC splice below.
# Shiller encodes 1871.01 = Jan 1871; .1 means October
yr = d["Date"].astype(float).apply(lambda v: int(v))
mo = (d["Date"].astype(float) - yr).round(2).apply(lambda v: int(round(v * 100)))
mo = mo.replace(0, 10)                       # .1 -> October
d.index = pd.to_datetime(dict(year=yr, month=mo, day=1)) + pd.offsets.MonthEnd(0)
d = d[["P", "D", "CPI"]].astype(float).sort_index()

P, D = d["P"].values, d["D"].values
mret = np.empty(len(P)); mret[0] = 0.0
mret[1:] = (P[1:] + D[:-1] / 12.0) / P[:-1] - 1.0
tr = pd.Series(np.cumprod(1 + mret), index=d.index, name="TR")
out = pd.DataFrame({"TR": tr, "CPI": d["CPI"], "P": d["P"]})
print(f"Shiller: {out.index[0]:%Y-%m} -> {out.index[-1]:%Y-%m}  ({len(out)} months)")

# ---- splice the tail from daily ^GSPC ----
g = pd.read_csv(f"{ROOT}/data/etfs_extended/GSPC_long.csv",
                index_col=0, parse_dates=True)["Close"]
gm = g.resample("ME").last()
gm = gm[gm.index > out.index[-1]]
if len(gm):
    anchor_px = g[g.index <= out.index[-1]].iloc[-1]
    px = pd.concat([pd.Series([anchor_px], index=[out.index[-1]]), gm])
    r = px.pct_change().dropna() + (1 + TAIL_YIELD) ** (1 / 12) - 1
    tail_tr = out["TR"].iloc[-1] * (1 + r).cumprod()
    cpi_hist = out["CPI"].iloc[-1]
    tail = pd.DataFrame({"TR": tail_tr,
                         "CPI": cpi_hist * (1.025 ** (np.arange(1, len(r) + 1) / 12)),
                         "P": gm.values})
    out = pd.concat([out, tail])
    print(f"spliced {len(tail)} months of ^GSPC tail -> {out.index[-1]:%Y-%m}")

out.to_csv(f"{ROOT}/data/etfs_extended/SPX_monthly_tr.csv", float_format="%.6f")
yrs = (out.index[-1] - out.index[0]).days / 365.25
print(f"wrote SPX_monthly_tr.csv  {len(out)} months, {yrs:.0f} years, "
      f"TR CAGR {(out['TR'].iloc[-1]/out['TR'].iloc[0])**(1/yrs)-1:.2%}, "
      f"CPI CAGR {(out['CPI'].iloc[-1]/out['CPI'].iloc[0])**(1/yrs)-1:.2%}")
