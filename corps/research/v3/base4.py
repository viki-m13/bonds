from lab import *; from macro import *
L = Lab(); B = L.B; W = (L.cs >= .015) & (L.vol <= .10) & (L.px <= 108) & (L.tr > 0) & (L.mat <= 10); cv = L.ytm / np.maximum(L.vol, .01); r10 = tsy(B, "DGS10", 8.0); r5 = tsy(B, "DGS5", 4.5)
off = (L.ratio > 1.03).astype(float); hv = lambda w=.5: ovl(w * off, r10)
