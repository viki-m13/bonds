from base4 import *; from cefls import cef_ls, grid, ann
x, t = cef_ls("2015-12-31"); print("sleeve live from", x[x != 0].index[0].date(), ann(x[x[x != 0].index[0]:]), "turn", t); Z = grid(x, B.days); dyn = 1 + ((L.hy[10] > 5) & (L.ratio < 1.0))
for nm, ld in (("1x bonds", None), ("dynamic 1-2x bonds", dyn)):
    for hw in (0, .5):
        for w in (0, .25, .5, .75, 1.): L.go(f"{nm}, haven {hw}, CEF {w}", cv, W, levd=ld, overlay=hv(hw) + w * Z)
b = L.go("bonds", cv, W); m = pd.Series(b["nav"], pd.to_datetime(b["day"], unit="D")).resample("ME").last().pct_change().dropna(); y = ((1 + x).resample("ME").prod() - 1).reindex(m.index); print("corr CEF sleeve vs bond book", round(m.corr(y), 2)); print("trials", L.nt)
