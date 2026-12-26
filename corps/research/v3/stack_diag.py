"""Post-hoc data-integrity checks of the fund sleeve, 2016-2024 and 2025-26. No spec change."""
import cef; from cefls import *; from sleeve import ann
END = "2026-12-23"; px, r, disc, dv = cef.load(END); typ = pd.read_parquet(DAT, columns=["fund", "type"]).drop_duplicates().set_index("fund").type
z = -(disc - disc.rolling(252, min_periods=126).mean()) / disc.rolling(252, min_periods=126).std(); S = z.sub(z.T.groupby(typ.reindex(z.columns)).transform("mean").T)
def sl(r, S, fee=.053, n=20): f = lambda s: cef.run(r, disc[r.columns], dv[r.columns], "2015-06-01", END, s[r.columns], n=n); L, H = f(S), f(-S); q = lambda o: o[0].pct_change().fillna(0); return q(L) - q(H) - 2 * .002 * H[1] / 252 - fee / 252
W = (("16-24", "2016", "2024"), ("25-26", "2025", "2026")); P = lambda t, x: print(f"{t:46}", " | ".join(f"{k} {ann(x[a:b])}" for k, a, b in W), flush=True)
print("dropped by data rule:", cef.load.dropped); P("frozen", sl(r, S)); P("price only, ignoring all dividends", sl(px.pct_change(fill_method=None).where(lambda x: x.abs() < .6), S))
jump = (disc.diff().abs() > .12); bad = jump.sum()[lambda s: s > 3].index; print("funds with >3 one-day discount jumps >12 pts:", list(bad)); P("without those funds", sl(r.drop(columns=bad), S))
P("without days a held name moved >15%", sl(r.where(r.abs() < .15), S)); P("without every fund that ends before 2026-12", sl(r[[c for c in r if px[c].last_valid_index() >= pd.Timestamp("2026-12-01")]], S))
for g in ("corp", "muni"): c = [f for f in r if typ[f] == g]; P(f"{g} funds only 10x10", sl(r[c], S, n=10))
idx = r.index; fr = {}                                                                        # contribution by fund: leave the best contributors out
k = 5; w = np.sign(S.rank(axis=1, ascending=False).le(20).astype(int) - (-S).rank(axis=1, ascending=False).le(20).astype(int)).shift(2); con = (w * r)["2016":"2024"].sum().sort_values(ascending=False); print("top contributors (sum of daily, approx):", (con.head(6) / 20 * 100).round(1).to_dict(), "of total", round(con.sum() / 20 * 100, 1)); P(f"without the top {k} contributors", sl(r.drop(columns=con.index[:k]), S))
x = sl(r, S); m = ((1 + x["2016":]).resample("ME").prod() - 1); print("2016-2026 t-stat", round(m.mean() / m.std() * len(m) ** .5, 2), "| rolling 24m Sharpe now vs history: share of 24m windows 2016-24 below 0.59:", round(((lambda q: q.mean() / q.std() * 12 ** .5)(m[:"2024"].rolling(24)).dropna() < .59).mean(), 2))
