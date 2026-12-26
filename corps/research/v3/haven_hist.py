"""Haven rule on pre-TRACE history: hold 10y Treasuries only while credit spreads widen, with/without the hedge-is-working guard.
Regime = BAA-10Y spread 10d/120d > 1.03 (same form as the book's), all inputs lagged 2 calendar days."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[3] / "data/fred"
def rd(n): d = pd.read_csv(R / f"{n}.csv"); return pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").values, pd.to_datetime(d.iloc[:, 0])).dropna()
ix = pd.date_range("1986-01-02", "2026-08-28"); s, y, b = (rd(n).reindex(ix).ffill() for n in ("BAA10Y", "DGS10", "DTB3")); y, b = y / 100, b / 100
rx = -8 * y.diff() + .5 * 64 * 1.15 * y.diff() ** 2 + (y.shift(1) - b.shift(1)) / 365                      # futures-like excess return
off = (s.rolling(10).mean() / s.rolling(120).mean() > 1.03).shift(2, fill_value=False)
w5 = lambda x: x.diff(7)                                                                                    # weekly changes avoid quote-timing noise
guards = {"none": True, **{f"corr{n}<0": (w5(s).rolling(n).corr(w5(y)) < 0).shift(2, fill_value=False) for n in (120, 250, 365)},
          "10y trend up": ((-y).diff(120) > 0).shift(2, fill_value=False)}
P = {"1986-2002": ("1986-09", "2002-12"), "2003-2015": ("2003", "2015"), "2016-2025Q1": ("2016", "2025-03")}
for g, m in guards.items():
    t = f"{g:14}"
    for nm, (a, z) in P.items():
        p = (off & m).astype(float).loc[a:z]; q = (p * rx.loc[a:z]).fillna(0) - .0001 * p.diff().abs().fillna(0); t += f" | {nm}: on {p.mean()*100:3.0f}% ann {q.mean()*36500:+5.2f}% while-on {rx.loc[a:z][p>0].mean()*36500:+6.1f}% Sh {q.mean()/q.std()*365**.5:5.2f}"
    print(t)
print("10y always long  ", {nm: round(rx.loc[a:z].mean() * 36500, 2) for nm, (a, z) in P.items()})
