from sleeve import *
px, r, disc, dv = load("2015-12-31"); typ = pd.read_parquet(DAT, columns=["fund", "type"]).drop_duplicates().set_index("fund").type; print("dropped", load.dropped, "kept", r.shape[1], {y: int(disc.loc[str(y)].notna().any().sum()) for y in (2003, 2006, 2010, 2015)})
E = etfs(r.index); rf = cash(r.index); sg = signals(px, r, disc); nt = 0; a, b = "2005-01-03", "2015-12-31"
U = {"corp": typ == "corp", "taxable": typ != "muni", "muni": typ == "muni", "all": typ != ""}
def go(t, u, s, n, **k):
    global nt; nt += 1; c = [f for f in r.columns if U[u][f]]; o = run(r[c], disc[c], dv[c], a, b, sg[s][c], n=n, **k); q = o[0].pct_change().fillna(0); h, H = hedge(q, E.loc[a:b], rf.loc[a:b]); h = h["2006":]
    print(f"{t:40} hedged {ann(h)} | 06-09 {ann(h[:'2009']).split('Sharpe')[1]} | 10-15 {ann(h['2010':]).split('Sharpe')[1]} | turn {o[1]:.0f}x", flush=True); return h
for u, n in (("corp", 12), ("taxable", 18), ("muni", 14), ("all", 25)):
    for s in sg: go(f"{u} n={n} {s}", u, s, n)
go("all n=40 3 speeds", "all", "3 speeds", 40); go("all n=15 3 speeds", "all", "3 speeds", 15); go("all n=25 3sp, 40bp cost", "all", "3 speeds", 25, cost=.004); go("all n=25 3sp, monthly", "all", "3 speeds", 25, every=21)
neg = {k: -v for k, v in sg.items()}; sg = neg; go("RICH 25 (placebo)", "all", "3 speeds", 25); print("trials", nt)
