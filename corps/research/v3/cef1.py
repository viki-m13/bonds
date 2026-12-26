from cef import *
S = "/tmp/claude-0/s/759073766769/scratchpad/"; p, n = pd.read_pickle(S + "cef_px.pkl"), pd.read_pickle(S + "cef_nav.pkl"); L = []
for t in p["Close"].columns:
    c = p["Close"][t].dropna()
    if len(c) and f"X{t}X" in n["Close"]: L.append(pd.DataFrame(dict(date=c.index, fund=t, close=c.values, adj=p["Adj Close"][t].reindex(c.index).values, volume=p["Volume"][t].reindex(c.index).values, nav=n["Close"][f"X{t}X"].reindex(c.index).values)))
d = pd.concat(L); d["date"] = pd.to_datetime(d.date).dt.tz_localize(None); d.to_parquet(DAT, index=False, compression="zstd"); print(d.shape, DAT.stat().st_size / 1e6, "MB")
px, r, disc, dv = load("2015-12-31"); a, b = "2004-01-01", "2015-12-31"; C = (("2004", "2009"), ("2010", "2015")); print("funds with NAV by year", {y: int(disc.loc[str(y)].notna().any().sum()) for y in (2003, 2005, 2008, 2012, 2015)}, "avg discount", round(disc.loc[a:b].stack().mean(), 3), "median $ADV m", round(dv.loc[a:b].stack().median() / 1e6, 2))
z = -(disc - disc.rolling(252, min_periods=120).mean()) / disc.rolling(252, min_periods=120).std(); reg = regime(r.index); any_ = z.notna().astype(float).where(z.notna())
show("equal-weight all funds", run(r, disc, dv, a, b, any_, n=None), C); show("equal-weight + credit regime", run(r, disc, dv, a, b, any_, n=None, reg=reg), C)
show("cheapest 12 by discount z", run(r, disc, dv, a, b, z), C); show("cheapest 12 by z + regime", run(r, disc, dv, a, b, z, reg=reg), C)
show("RICHEST 12 by z (should be bad)", run(r, disc, dv, a, b, -z), C); show("cheapest 12 by raw discount", run(r, disc, dv, a, b, -disc.where(z.notna())), C)
show("cheapest 12 z + regime, 40bp cost", run(r, disc, dv, a, b, z, reg=reg, cost=.004), C)
