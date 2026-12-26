from lab import *; from macro import *
L = Lab(); B = L.B; r = L.r; W = (L.cs >= .015) & (L.vol <= .10) & (L.px <= 108) & (L.tr > 0) & (L.mat <= 10); W &= ~((L.dg[L.k] > .3) & (L.mat > 5)); cv = L.ytm / np.maximum(L.vol, .01)
books = {"CCMQ": (L.ccmq, L.gate), "WIDE": (cv, W)}
F, P = L.F, L.P; day = P["day"] - B.dbase; ma = lambda n, f, s: B.ma(n, f) / B.ma(n, s)
H = "BAMLH0A0HYM2"; R = {"hy10/120": ma(H, 10, 120), "hy5/60": ma(H, 5, 60), "hy20/250": ma(H, 20, 250), "bbb10/120": ma("BAMLC0A4CBBB", 10, 120), "vix10/120": ma("VIXCLS", 10, 120)}
def multi(names, g=1.03, x=1.08, vg=1.10, vx=1.35):
    """Split bonds across regime signals by bond id: a graded, multi-vote regime."""
    grp = np.arange(len(P["off"]) - 1) % len(names); rg = grp[B.bor]; ent = np.zeros(L.n, bool); ex = np.zeros(L.n, bool)
    for q, nm in enumerate(names):
        a, b = (vg, vx) if "vix" in nm else (g, x); m = rg == q; ent[m] = ~(R[nm][day[m]] > a); ex[m] = R[nm][day[m]] > b
    return ent, ex
for bk, (sc, gt) in books.items():
    L.go(f"{bk} base", sc, gt)
    for nm, ns in {"3 speeds HY": ["hy5/60", "hy10/120", "hy20/250"], "HY+BBB": ["hy10/120", "bbb10/120"], "HY+VIX": ["hy10/120", "vix10/120"], "5 votes": list(R)}.items():
        en, ex = multi(ns); L.go(f"{bk} regime {nm}", sc, gt & en[L.i], xsig=ex, m_in=None, m_out=None)
    tr, r60, dcs = F[:, 0], F[:, 4], F[:, 7]
    for nm, x in {"trend<-2%": tr < -.02, "trend<-4%": tr < -.04, "spread +150bp/20d": dcs > .015, "price>108": P["mid"] > 108, "ind stock <-10%/21d": L.G[:, 5] < -.10, "yield<4%... cs<1%": P["cs"] < .01}.items():
        L.go(f"{bk} exit {nm}", sc, gt, xsig=x)
    for K, mx in ((50, 100), (110, 220)): L.go(f"{bk} K={K}", sc, gt, K=K, maxpos=mx, maxnew=8)
    L.go(f"{bk} maxnew 10", sc, gt, maxnew=10); L.go(f"{bk} hold 270", sc, gt, maxhold=270)
print("trials", L.nt)
