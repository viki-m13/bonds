"""Frozen closed-end-fund long/short sleeve: excess return per $1 long + $1 short."""
from sleeve import *
def cef_ls(end, a="2003-01-02", n=20, cost=.002, fee=.05, lag=0, minfunds=60):
    px, r, disc, dv = load(end); typ = pd.read_parquet(DAT, columns=["fund", "type"]).drop_duplicates().set_index("fund").type
    z = -(disc - disc.rolling(252, min_periods=126).mean()) / disc.rolling(252, min_periods=126).std(); S = z.sub(z.T.groupby(typ.reindex(z.columns)).transform("mean").T).shift(lag)
    L, t1 = (lambda o: (o[0].pct_change().fillna(0), o[1]))(run(r, disc, dv, a, end, S, n=n, cost=cost)); H, t2 = (lambda o: (o[0].pct_change().fillna(0), o[1]))(run(r, disc, dv, a, end, -S, n=n, cost=cost))
    x = L - H - 2 * cost * t2 / 252 - (fee + .003) / 252; live = ((S.notna() & (dv > 2e5)).sum(axis=1) >= minfunds).reindex(x.index); return x.where(live, 0.), (t1, t2)
def grid(x, days):
    s = x.copy(); s.index = s.index.normalize(); return s.reindex(pd.to_datetime(days, unit="D")).fillna(0).to_numpy()
