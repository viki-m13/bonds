from lab import *; from macro import *
L = Lab(); B = L.B; W = (L.cs >= .015) & (L.vol <= .10) & (L.px <= 108) & (L.tr > 0) & (L.mat <= 10) & ~((L.dg[L.k] > .3) & (L.mat > 5)); cv = L.ytm / np.maximum(L.vol, .01); r10 = tsy(B, "DGS10", 8.0)
def reg(f, s, g, x): q = B.ma("BAMLH0A0HYM2", f) / B.ma("BAMLH0A0HYM2", s); return dict(m_in=~(q > g), m_out=q > x, overlay=ovl(.5 * (q > g), r10))
for f, s in ((10, 120), (5, 120), (20, 120), (10, 90), (10, 150), (10, 180), (10, 60), (15, 200), (10, 250)): L.go(f"WIDE+haven regime {f}/{s}", cv, W, **reg(f, s, 1.03, 1.08))
for g, x in ((1.0, 1.05), (1.02, 1.05), (1.03, 1.12), (1.05, 1.10), (1.08, 1.15)): L.go(f"WIDE+haven thresholds {g}/{x}", cv, W, **reg(10, 120, g, x))
print("trials", L.nt)
