from cef import *
px, r, disc, dv = load("2015-12-31"); a, b = "2004-01-01", "2015-12-31"; C = (("2004", "2009"), ("2010", "2015")); reg = regime(r.index); nt = 0
zs = lambda n: -(disc - disc.rolling(n, min_periods=n // 2).mean()) / disc.rolling(n, min_periods=n // 2).std(); rk = lambda s: s.rank(axis=1, pct=True) - .5
nav = (1 + r).cumprod(); navr = np.log(px / (1 + disc)); nm = navr.diff(60); dc = -disc.diff(20); z = zs(252); base = z.notna(); rv = r.rolling(60, min_periods=40).std()
S = {"z 1y": z, "z 3m": zs(63), "z 3y": zs(756), "20d discount drop": dc, "z1y+z3m": rk(z) + rk(zs(63)), "z1y+3m+drop": rk(z) + rk(zs(63)) + rk(dc), "z1y + NAV momentum": rk(z) + rk(nm), "z avg + NAV mom": rk(z) + rk(zs(63)) + rk(dc) + rk(nm), "NAV momentum only": nm}
ew = run(r, disc, dv, a, b, base.astype(float).where(base), n=None)[0]; m = lambda n: n.resample("ME").last().pct_change().dropna()
def act(t, o): global nt; nt += 1; d = (m(o[0]) - m(ew)); f = lambda d: d.mean() / d.std() * 12 ** .5; show(t, o, C); print(f"{'':6}vs equal-weight: {d.mean()*1200:+.1f}%/yr, info ratio {f(d):.2f} ({f(d[:'2009']):.2f}/{f(d['2010':]):.2f})")
for k, s in S.items(): act(k, run(r, disc, dv, a, b, s.where(base)))
q = (rk(z) + rk(zs(63)) + rk(dc)).where(base)
for n in (6, 8, 20): act(f"z1y+3m+drop n={n}", run(r, disc, dv, a, b, q, n=n))
act("daily checks", run(r, disc, dv, a, b, q, every=1)); act("monthly checks", run(r, disc, dv, a, b, q, every=21)); act("no holding buffer", run(r, disc, dv, a, b, q, buf=1.)); print("trials", nt)
