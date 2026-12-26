"""Closed-end corporate bond funds: discount z-score rotation + credit regime. Signal uses closes/NAVs of day t, trades at close t+1."""
import numpy as np, pandas as pd, os
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]; DAT = REPO / "corps/data/cef_daily.parquet"
def load(end):
    d = pd.read_parquet(DAT); d = d[d.date <= end]; g = lambda c: d.pivot(index="date", columns="fund", values=c).sort_index()
    px, adj, nav, vol = g("close"), g("adj"), g("nav"), g("volume"); r = adj.pct_change(fill_method=None)
    # data rule: drop any fund whose dividend adjustment implies >25% yield in a rolling year (Yahoo phantom dividends, e.g. DHY)
    dy = (r - px.pct_change(fill_method=None)).rolling(252, min_periods=60).sum(); bad = dy.columns[(dy.max() > .25)]; load.dropped = list(bad)
    px, adj, nav, vol, r = (x.drop(columns=bad) for x in (px, adj, nav, vol, r)); r = r.where(r.abs() < .6)
    disc = px / nav.ffill(limit=3) - 1; disc = disc.where((disc > -.45) & (disc < .8)); return px, r, disc, (px * vol).rolling(60, min_periods=30).median()
def fred(n, ix, lag=2):
    s = pd.read_csv(REPO / f"data/fred/{n}.csv"); s = pd.Series(pd.to_numeric(s.iloc[:, 1], errors="coerce").values, pd.to_datetime(s.iloc[:, 0])).dropna()
    c = pd.date_range(s.index[0], ix[-1]); return s.reindex(c).ffill().shift(lag)
def regime(ix, g=1.03, x=1.08):
    s = fred("BAMLH0A0HYM2", ix); q = (s.rolling(10).mean() / s.rolling(120).mean()).reindex(ix, method="ffill").to_numpy(); on = np.ones(len(ix), bool); st = True
    for i, v in enumerate(q):
        if v > x: st = False
        elif v <= g: st = True
        on[i] = st
    return pd.Series(on, ix)
def cash(ix): s = fred("DTB3", ix, 1) / 100; return s.reindex(ix, method="ffill") * np.r_[0, np.diff(ix.values).astype("timedelta64[D]").astype(int)] / 365
def run(r, disc, dv, a, b, score, n=12, reg=None, cost=.002, every=5, buf=2.0, lev=1.0, fs=.01, mindv=2e5, cov=None):
    """Hold the n best scores (keep until rank > buf*n). Weights drift between weekly checks."""
    ix = r.loc[a:b].index; pos = r.index.get_indexer(ix); R = r.to_numpy(); S = score.to_numpy(); V = dv.to_numpy(); rf = cash(r.index).to_numpy(); on = np.ones(len(r), bool) if reg is None else reg.to_numpy()
    w = np.zeros(R.shape[1]); nav = np.ones(len(pos)); v = 1.; tn = 0.; ex = np.zeros(len(pos))
    for k, i in enumerate(pos):
        if k:
            x = np.nan_to_num(R[i]); c = 1 - w.sum(); p = (w * x).sum() + (c * rf[i] if c > 0 else c * (rf[i] + fs / 252)); v *= 1 + p; w = w * (1 + x) / (1 + p)
        # decision from yesterday's close/NAV, executed at today's close
        j = i - 1; tgt = None
        if not on[j]: tgt = np.zeros_like(w) if w.sum() > 0 else None
        elif k % every == 0 or (w.sum() == 0 and (k == 0 or not on[j - 1])):
            s = np.where((V[j] > mindv) & np.isfinite(R[i]), S[j], np.nan); ok = np.isfinite(s); m = ok.sum()
            if m >= 5:
                o = np.argsort(-np.where(ok, s, -1e9)); rk = np.empty(len(s)); rk[o] = np.arange(len(s)); nn = min(n, m) if n else m; keep = (w > 0) & ok & (rk < buf * nn); q = keep.sum(); pick = keep.copy()
                for u in o[:m]:
                    if pick.sum() >= nn: break
                    pick[u] = True
                tgt = np.where(pick, lev / pick.sum(), 0.)
                if n and q and abs(w[pick].sum() - lev) < .1 and (pick == (w > 0)).all(): tgt = None
        if tgt is not None: d = np.abs(tgt - w).sum(); v *= 1 - cost * d; tn += d; w = tgt
        nav[k] = v; ex[k] = w.sum()
    return pd.Series(nav, ix), tn / ((ix[-1] - ix[0]).days / 365.25), ex.mean()
def st(n, rf=None):
    m = n.resample("ME").last(); m = pd.concat([pd.Series([1.0], [n.index[0] - pd.Timedelta(days=1)]), m]).pct_change().dropna(); f = (1 + cash(n.index)).resample("ME").prod() - 1; e = m.values - f.values
    return dict(cagr=n.iloc[-1] ** (365.25 / (n.index[-1] - n.index[0]).days) - 1, sh=e.mean() / e.std(ddof=1) * 12 ** .5, dd=(n / n.cummax() - 1).min(), vol=e.std() * 12 ** .5)
def show(t, o, cuts=()):
    n, tn, ex = o; s = st(n); x = f"{t:44} cagr={s['cagr']*100:+6.1f} sh={s['sh']:5.2f} dd={s['dd']*100:5.0f} vol={s['vol']*100:4.1f} expo={ex*100:3.0f} turn={tn:4.1f}x/y"
    for a, b in cuts: q = n.loc[a:b]; q = st(q / q.iloc[0]); x += f" | {q['cagr']*100:+.1f}/{q['sh']:.2f}/{q['dd']*100:.0f}"
    print(x, flush=True); return s
