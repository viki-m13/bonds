"""Textbook multi-asset trend overlay (Moskowitz-Ooi-Pedersen / Hurst et al. rules, nothing fitted). Excess returns per $1 NAV, daily calendar grid.
Signal: mean sign of trailing 1/3/12-month excess return. Size: inverse 90d vol, equal risk per asset class, book scaled to a vol target on its own
trailing-year vol. Two-day lag on everything; 3bp of notional per unit traded; monthly foreign rates lagged 45 days."""
import numpy as np, pandas as pd, io
from pathlib import Path
R = Path(__file__).resolve().parents[3] / "data"; IX = pd.date_range("1971-01-04", "2026-08-28")
def rd(p): d = pd.read_csv(R / p); return pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").values, pd.to_datetime(d.iloc[:, 0])).dropna()
def french(p):
    L = (R / "trend" / p).read_text().splitlines(); k = [i for i, l in enumerate(L) if "Mkt-RF" in l][0]; o = {}
    for l in L[k + 1:]:
        a = l.split(",")
        if len(a) < 2 or not a[0].strip().isdigit() or len(a[0].strip()) != 8: break
        o[a[0].strip()] = float(a[1]) / 100
    s = pd.Series(o); s.index = pd.to_datetime(s.index); return s.where(s > -.9, 0)
def markets():
    rf = rd("fred/DTB3.csv").reindex(IX).ffill() / 100; X, cl = {}, {}
    for n, D0 in (("DGS2", 1.9), ("DGS5", 4.5), ("DGS10", 8.0), ("DGS30", 16.0)):
        y = rd(f"fred/{n}.csv").reindex(IX).ffill(limit=10) / 100; dy = y.diff(); X[n] = -D0 * dy + .5 * D0 ** 2 * 1.15 * dy ** 2 + (y.shift(1) - rf.shift(1)) / 365; cl[n] = "rates"
    for n, p in (("US", "F-F_Research_Data_Factors_daily_CSV.csv"), ("EU", "Europe_3_Factors_Daily_CSV.csv"), ("JP", "Japan_3_Factors_Daily_CSV.csv"), ("AP", "Asia_Pacific_ex_Japan_3_Factors_Daily_CSV.csv")):
        s = french(p); X[n] = s.reindex(IX).fillna(0).where((IX >= s.index[0]) & (IX <= s.index[-1])); cl[n] = "equity"
    for n, inv, rt in (("DEXUSEU", 0, "EZM"), ("DEXJPUS", 1, "JPM"), ("DEXUSUK", 0, "GBM"), ("DEXCAUS", 1, "CAM"), ("DEXUSAL", 0, "AUM"), ("DEXSZUS", 1, "CHM")):
        p = rd(f"trend/{n}.csv").reindex(IX).ffill(limit=10); p = 1 / p if inv else p; f = rd(f"trend/IR3TIB01{rt}156N.csv"); f.index += pd.Timedelta(days=45); f = f.reindex(IX.union(f.index)).ffill().reindex(IX) / 100
        X[n] = p.pct_change(fill_method=None) + (f - rf).shift(1) / 365; cl[n] = "fx"
    for n in ("GLD", "DBC"):
        s = rd(f"etfs/{n}.csv"); X[n] = s.reindex(IX).ffill(limit=10).pct_change(fill_method=None) - rf.shift(1) / 365; cl[n] = "commodity"
    return pd.DataFrame(X), pd.Series(cl)
def overlay(vt=.06, tc=.0003, looks=(30, 91, 365), only=None):
    X, cl = markets(); X = X if only is None else X[[c for c in X if cl[c] in only]]; cl = cl[X.columns]; C = X.fillna(0).cumsum(); have = X.notna().rolling(365).sum() > 330
    sig = sum(np.sign(C - C.shift(l)) for l in looks) / len(looks); vol = X.rolling(90, min_periods=60).std() * 365 ** .5
    w = (sig / vol).where(have & (vol > .002)); w = w.replace([np.inf, -np.inf], np.nan)
    n = have.T.groupby(cl).transform("sum").T; k = (have.T.groupby(cl).any()).sum(axis=0) if False else pd.DataFrame({g: have.loc[:, cl == g].any(axis=1) for g in cl.unique()}).sum(axis=1)
    w = (w / n).div(k.replace(0, np.nan), axis=0).fillna(0) * .1
    raw = (w.shift(2) * X).sum(axis=1); tv = raw.rolling(365, min_periods=250).std() * 365 ** .5; lev = (vt / tv).clip(upper=12).shift(2); W = w.shift(2).mul(lev, axis=0).fillna(0)
    ret = (W * X.fillna(0)).sum(axis=1) - tc * W.diff().abs().sum(axis=1); return ret, W, X, cl
def desc(r, a, b): m = (1 + r.loc[a:b]).resample("ME").prod() - 1; n = (1 + r.loc[a:b]).cumprod(); return f"{m.mean()*1200:+5.1f}%/yr vol {m.std()*12**.5*100:4.1f} Sharpe {m.mean()/m.std()*12**.5:5.2f} dd {(n/n.cummax()-1).min()*100:5.0f}%"
if __name__ == "__main__":
    P = (("1975-90", "1975", "1990"), ("1991-2002", "1991", "2002"), ("2003-2009", "2003", "2009"), ("2010-2015", "2010", "2015"))
    r, W, X, cl = overlay()
    for k, a, b in P: print(f"trend overlay {k:10}", desc(r, a, b))
    for g in cl.unique(): q = overlay(only=[g])[0]; print(f"  {g:10}", " | ".join(f"{k} {desc(q, a, b).split('Sharpe')[1].split('dd')[0].strip()}" for k, a, b in P))
    print("gross notional x NAV, 2003-2015: avg", round(W.loc["2003":"2015"].abs().sum(axis=1).mean(), 2), "ex-2y notes", round(W.drop(columns="DGS2").loc["2003":"2015"].abs().sum(axis=1).mean(), 2), "| 2008:", desc(r, "2008", "2008"))
