from lab import *; from macro import *
L = Lab(); B = L.B; W = (L.cs >= .015) & (L.vol <= .10) & (L.px <= 108) & (L.tr > 0) & (L.mat <= 10); W &= ~((L.dg[L.k] > .3) & (L.mat > 5)); cv = L.ytm / np.maximum(L.vol, .01)
r5, r10 = tsy(B, "DGS5", 4.5), tsy(B, "DGS10", 8.0); t5, t10 = trend(r5), trend(r10); off = np.maximum(~L.reg["m_in"], 0).astype(float)
a, z = IS[0] - B.dbase, IS[1] - B.dbase + 1
for nm, q in (("5y long-only", r5), ("5y trend", ovl(t5, r5)), ("10y trend", ovl(t10, r10)), ("10y trend, long-only", ovl(np.maximum(t10, 0), r10))):
    s = pd.Series(q[a:z]); h = len(s) // 2; f = lambda s: s.mean() / s.std() * 365 ** .5; print(f"  {nm:24} IS excess {s.mean()*36500:+.2f}%/yr Sharpe {f(s):.2f} halves {f(s[:h]):.2f}/{f(s[h:]):.2f}")
for bk, (sc, gt) in {"CCMQ": (L.ccmq, L.gate), "WIDE": (cv, W)}.items():
    L.go(f"{bk} base", sc, gt)
    L.go(f"{bk} idle cash in 5y if trend>0", sc, gt, sleeve=ovl(np.maximum(t5, 0), r5))
    L.go(f"{bk} idle cash in 10y if trend>0", sc, gt, sleeve=ovl(np.maximum(t10, 0), r10))
    L.go(f"{bk} 10y long 50% only when regime off", sc, gt, overlay=ovl(.5 * off, r10))
    for w in (.25, .5): L.go(f"{bk} + {w:.0%} 10y trend L/S", sc, gt, overlay=ovl(w * t10, r10)); L.go(f"{bk} + {w:.0%} 10y trend long-only", sc, gt, overlay=ovl(w * np.maximum(t10, 0), r10))
    L.go(f"{bk} + 50% 10y trend, x2 when off", sc, gt, overlay=ovl(.35 * t10 * (1 + off), r10))
    for lv in (1.5, 2.0): L.go(f"{bk} lev {lv} (T-bill+1%)", sc, gt, lev=lv); L.go(f"{bk} lev {lv} + 50% 10y trend", sc, gt, lev=lv, overlay=ovl(.5 * t10, r10))
print("trials", L.nt)
