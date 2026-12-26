from sleeve import *
px, r, disc, dv = load("2015-12-31"); typ = pd.read_parquet(DAT, columns=["fund", "type"]).drop_duplicates().set_index("fund").type; E = etfs(r.index); rf = cash(r.index); sg = signals(px, r, disc); a, b = "2005-01-03", "2015-12-31"; nt = 0
def leg(cols, s, n, a, b, **k): o = run(r[cols], disc[cols], dv[cols], a, b, s[cols], n=n, **k); return o[0].pct_change().fillna(0), o[1]
def ls(t, u, s, n, fee=.05, neutral=True, lag=0, **k):
    """$1 long cheap / $1 short rich. Short leg: pay its return, both legs' trading cost, and the borrow fee; type-neutral ranks when neutral."""
    global nt; nt += 1; S = sg[s].shift(lag); S = S.sub(S.T.groupby(typ.reindex(S.columns)).transform("mean").T) if neutral else S; c = [f for f in r.columns if u == "all" or (typ[f] == "corp" if u == "corp" else typ[f] != "muni")]
    L, t1 = leg(c, S, n, a, b, **k); H, t2 = leg(c, -S, n, a, b, **k); cst = k.get("cost", .002); hs = H + 2 * cst * t2 / 252              # undo cost credited to the shorted book, then charge it
    x = L - hs + cst * 0 - fee / 252 - .003 / 252; x = x["2006":]; print(f"{t:44} {ann(x)} | 06-09 {ann(x[:'2009']).split('Sharpe')[1]} | 10-15 {ann(x['2010':]).split('Sharpe')[1]} | turn {t1:.0f}/{t2:.0f}x", flush=True); return x
if __name__ == "__main__":
    for u, n in (("corp", 8), ("taxable", 12), ("all", 20)):
        for s in ("z1y", "3 speeds", "3 speeds+NAV mom"): ls(f"L/S {u} {n}x{n} {s}", u, s, n)
    b1 = ls("L/S all 20x20 3sp+mom, 10% borrow", "all", "3 speeds+NAV mom", 20, fee=.10); ls("  40bp trading cost", "all", "3 speeds+NAV mom", 20, cost=.004); ls("  extra 1-day delay", "all", "3 speeds+NAV mom", 20, lag=1); ls("  extra 5-day delay", "all", "3 speeds+NAV mom", 20, lag=5)
    ls("  only funds trading >$1m/day", "all", "3 speeds+NAV mom", 20, mindv=1e6); ls("  30x30", "all", "3 speeds+NAV mom", 30); ls("  monthly", "all", "3 speeds+NAV mom", 20, every=21); print("trials", nt)
