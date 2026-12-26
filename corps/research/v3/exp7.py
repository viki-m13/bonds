from base4 import *; import cta
r = cta.overlay()[0]; T = r.reindex(pd.to_datetime(B.days, unit="D")).fillna(0).to_numpy(); print("trend by year (IS):", {y: round(((1 + r[str(y)]).prod() - 1) * 100, 1) for y in range(2003, 2016)})
hy, tight = L.hy[10], L.ratio < 1.0; dyn = 1 + ((hy > 5) & tight)
bk = L.go("bonds only", cv, W); m = pd.Series(bk["nav"], pd.to_datetime(bk["day"], unit="D")).resample("ME").last().pct_change().dropna(); t = ((1 + r["2003":"2015"]).resample("ME").prod() - 1).reindex(m.index); print("corr bonds vs trend, monthly:", round(m.corr(t), 2), "in bonds' worst 10% months:", round(t[m < m.quantile(.1)].mean() * 100, 2), "%/month")
for nm, lv, ld in (("1x", 1, None), ("1.5x", 1.5, None), ("dynamic 1-2x", 1, dyn), ("dynamic 1.5-3x", 1.5, dyn)):
    L.go(f"{nm} bonds", cv, W, lev=lv, levd=ld); L.go(f"{nm} bonds + haven", cv, W, lev=lv, levd=ld, overlay=hv())
    for a in (.5, 1., 1.5): L.go(f"{nm} bonds + trend {a*6:.0f}% vol", cv, W, lev=lv, levd=ld, overlay=a * T)
    L.go(f"{nm} bonds + haven + trend 6%", cv, W, lev=lv, levd=ld, overlay=T + hv())
print("-- dynamic leverage neighbours (haven + trend 6%)")
for lo, tt in ((4, 1.), (5, .97), (5, 1.03), (6, 1.)): L.go(f"2x if OAS>{lo} & ratio<{tt}", cv, W, levd=1 + ((hy > lo) & (L.ratio < tt)), overlay=T + hv())
print("trials", L.nt)
