import cef4; from cef4 import *
A = lambda t, n=20, **k: ls(t, "all", "z1y", n, **k)
x = A("z1y 20x20"); A("  40bp trading cost", cost=.004); A("  10% borrow", fee=.10); A("  1-day delay", lag=1); A("  5-day delay", lag=5); A("  not type-neutral", neutral=False)
A("z1y 30x30", 30); A("  30x30, 40bp cost", 30, cost=.004); A("  30x30, 40bp, 1-day delay", 30, cost=.004, lag=1); A("  funds >$0.5m/day, 12x12", 12, mindv=5e5); A("  20x20 buffer 3x", buf=3.); A("  20x20 buffer 3x, 40bp", buf=3., cost=.004)
m = lambda y: (1 + y).resample("ME").prod() - 1; q = m(x); print("monthly corr with SPY/HYG/TLT:", {k: round(q.corr(m(E[k].fillna(0)[x.index])), 2) for k in ("SPY", "HYG", "TLT")}, "| by year", {y: round(((1 + x[str(y)]).prod() - 1) * 100, 1) for y in range(2006, 2016)})
print("median daily $ volume of funds, 2010-15: $", round(dv.loc["2010":].stack().median() / 1e6, 2), "m; trials", cef4.nt)
