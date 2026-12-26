from base4 import *
L.go("HAVEN (check: 8.49/1.68)", cv, W, overlay=hv()); L.go("no haven", cv, W)
print("-- where the cost goes"); 
for t, kw in {"no impact": dict(imp=0.), "no impact, no 1/8": dict(imp=0., h=0.), "+ buy/sell a quarter inside spread": dict(imp=0., h=0., pi=.25), "+ trade at mid": dict(imp=0., h=0., pi=.5), "impact .35 (literature-like)": dict(imp=.35)}.items(): L.go(t, cv, W, **kw)
print("-- rate hedge: short 5y notes against the book")
on = 1 - off
for w in (.25, .5, .75): L.go(f"short 5y {w} NAV", cv, W, overlay=ovl(-w * np.ones(len(on)), r5)); L.go(f"short 5y {w} only when on, haven when off", cv, W, overlay=ovl(-w * on, r5) + hv())
print("-- short high yield")
for lo, hi in ((1.2, 3), (1.2, 4), (2, 4), (4, 10)):
    g = (L.cs >= .015) & (L.vol <= .10) & (L.px <= 108) & (L.tr > 0) & (L.mat >= lo) & (L.mat <= hi); L.go(f"mat {lo}-{hi}", cv, g, overlay=hv())
    if hi <= 4: L.go(f"mat {lo}-{hi}, lev 2", cv, g, overlay=hv(), lev=2.)
print("-- dynamic leverage: 2x when HY spread is wide and falling")
hy, tight = L.hy[10], L.ratio < 1.0
for lv in (5, 6, 7): L.go(f"2x if OAS>{lv}% & falling", cv, W, overlay=hv(), levd=1 + ((hy > lv) & tight))
L.go("lev = clip(OAS/4.5,.75,2.5) if falling else 1", cv, W, overlay=hv(), levd=np.where(tight, np.clip(np.nan_to_num(hy, nan=4.) / 4.5, .75, 2.5), 1.))
L.go("constant 1.5x (compare)", cv, W, overlay=hv(), lev=1.5)
print("trials", L.nt)
