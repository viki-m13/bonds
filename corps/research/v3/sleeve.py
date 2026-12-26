"""Market-hedged closed-end-fund discount sleeve. Returns daily EXCESS return per $1 long (long financed at T-bill+1%, ETF shorts pay 0.5% borrow)."""
from cef import *
ETF = REPO / "corps/data/hedge_etfs.parquet"
def etfs(ix, names=("SPY", "HYG", "TLT", "MUB", "PFF")):
    if ETF.exists(): e = pd.read_parquet(ETF)
    else: e = pd.concat({n: pd.read_csv(REPO / f"data/etfs/{n}.csv", index_col=0, parse_dates=True).Close for n in names}, axis=1)
    return e.reindex(ix)[list(names)].pct_change(fill_method=None)
def hedge(b, E, rf, n=252, smooth=3, borrow=.005, tc=.0002, ridge=1e-6):
    """Trailing-year betas on overlapping 3-day returns, refreshed weekly, applied with a one-day lag."""
    b3, E3 = b.rolling(smooth).sum(), E.fillna(0).rolling(smooth).sum(); av = E.notna().rolling(n).sum() > n * .8; H = pd.DataFrame(0., b.index, E.columns); last = None
    for i in range(n, len(b), 5):
        c = av.columns[av.iloc[i]]; 
        if not len(c): continue
        X = E3[c].iloc[i - n + 1:i + 1].to_numpy(); y = b3.iloc[i - n + 1:i + 1].fillna(0).to_numpy(); X = X - X.mean(0); H.loc[H.index[i:i + 5], c] = np.linalg.solve(X.T @ X + np.eye(len(c)) * ridge * n, X.T @ (y - y.mean()))
    H = H.clip(-.6, 1.5).shift(1).fillna(0); g = (H * E.sub(rf, axis=0).fillna(0)).sum(axis=1); return b - rf - g - .01 / 252 - H.clip(lower=0).sum(axis=1) * borrow / 252 - tc * H.diff().abs().sum(axis=1), H
def signals(px, r, disc):
    z = lambda n: -(disc - disc.rolling(n, min_periods=n // 2).mean()) / disc.rolling(n, min_periods=n // 2).std(); rk = lambda s: s.rank(axis=1, pct=True) - .5; base = z(252).notna()
    nm = np.log(px / (1 + disc)).diff(60); return {"z1y": z(252).where(base), "3 speeds": (rk(z(252)) + rk(z(63)) + rk(-disc.diff(20))).where(base), "3 speeds+NAV mom": (rk(z(252)) + rk(z(63)) + rk(-disc.diff(20)) + rk(nm)).where(base)}
def ann(x): m = (1 + x).resample("ME").prod() - 1; n = (1 + x).cumprod(); return f"{m.mean()*1200:+5.1f}%/yr vol {m.std()*12**.5*100:4.1f} Sharpe {m.mean()/m.std()*12**.5:5.2f} dd {(n/n.cummax()-1).min()*100:4.0f}"
