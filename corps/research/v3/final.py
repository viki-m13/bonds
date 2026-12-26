"""Frozen HAVEN evaluation. `python final.py val` (2003-2025Q1 file) then `python final.py holdout` (opened once)."""
import json, sys
from lab import *; from macro import *
mode = sys.argv[1]; L = Lab("research" if mode == "val" else "holdout"); B, P = L.B, L.P
W = (L.cs >= .015) & (L.vol <= .10) & (L.px <= 108) & (L.tr > 0) & (L.mat <= 10); sc = L.ytm / np.maximum(L.vol, .01)
off = L.ratio > 1.03; r10 = tsy(B, "DGS10", 8.0); hv = lambda w=.5, o=off: ovl(w * o.astype(float), r10)
SP = {"HAVEN": dict(sc=sc, gate=W, overlay=hv()), "HAVEN-1.5": dict(sc=sc, gate=W, overlay=hv(), lev=1.5), "CCMQ-L": dict(sc=L.ccmq, gate=L.gate),
      "CCMQ-L + haven": dict(sc=L.ccmq, gate=L.gate, overlay=hv()), "HAVEN without haven leg": dict(sc=sc, gate=W)}
out, nav = {}, {}
def etf(t, a, b):
    d = pd.read_csv(REPO / f"data/etfs/{t}.csv"); s = pd.Series(d.Close.values, pd.to_datetime(d.Date).values.astype("datetime64[D]").astype(int)); g = np.arange(a, b + 1)
    n = s.reindex(np.arange(a - 10, b + 1)).ffill().loc[a:].to_numpy(); return dict(day=g, nav=n / n[0], expo=np.ones(len(g)), rf=B.rf[a - B.dbase:b + 1 - B.dbase], tret=np.zeros(1))
if mode == "val":
    for k, s in SP.items():
        for w, win in (("IS", IS), ("VAL", VAL), ("FULL", (IS[0], VAL[1]))):
            r = L.go(f"{k} [{w}]", s["sc"], s["gate"], win, **{a: b for a, b in s.items() if a not in ("sc", "gate")}); out[f"{k}|{w}"] = stats(r)
            if w != "IS": nav[f"{k}|{w}"] = r
    for t in ("HYG", "LQD"): r = etf(t, *VAL); out[f"{t}|VAL"] = show(f"{t} [VAL]", r)
    m = lambda k: pd.Series(nav[k + "|VAL"]["nav"], pd.to_datetime(nav[k + "|VAL"]["day"], unit="D")).resample("ME").last().pct_change().dropna()
    a, b = m("HAVEN").values, m("CCMQ-L").values; rng = np.random.default_rng(0); n = len(a); d = []
    for _ in range(4000): ix = (rng.integers(0, n, n // 6 + 1)[:, None] + np.arange(6)).ravel()[:n] % n; f = lambda x: x[ix].mean() / x[ix].std() * 12 ** .5; d.append(f(a) - f(b))
    out["boot"] = [float((np.array(d) > 0).mean()), *np.percentile(d, [5, 95]).tolist()]; print("P(Sharpe HAVEN > CCMQ-L) 6m-block bootstrap, 5/95:", np.round(out["boot"], 2))
    b0 = SP["HAVEN"]; A = {"impact 2x": dict(imp=2.0), "slippage 1/4pt": dict(h=.25), "$50M": dict(aum0=5e7), "$100M": dict(aum0=1e8), "haven 25%": dict(overlay=hv(.25)), "haven 100%": dict(overlay=hv(1.0))}
    for k, kw in A.items(): out[f"stress {k}"] = stats(L.go(f"HAVEN {k} [VAL]", sc, W, VAL, **{"overlay": hv(), **kw}))
    ask = P["ask"].copy(); i = np.flatnonzero(B.ok); P["ask"][i] = P["mid"][B.prev[i]] + .25; out["stress worst-case limit fill"] = stats(L.go("HAVEN every buy fills at limit [VAL]", sc, W, VAL, overlay=hv())); P["ask"][:] = ask
    rs = []
    for q in range(20): r = L.B.run(L.ent(np.random.default_rng(q).random(len(sc)), W), VAL, overlay=hv(), **L.reg); rs.append(stats(r))
    out["random picks"] = {k: float(np.mean([x[k] for x in rs])) for k in rs[0]} | {"best_shu": max(x["shu"] for x in rs)}; print("random picks x20:", {k: round(v, 3) for k, v in out["random picks"].items()})
    a0, z0 = VAL[0] - B.dbase, VAL[1] - B.dbase + 1; o = off[a0:z0]; q = r10[a0:z0]; real = (np.r_[0, o[:-1]] * q).mean() * 36500; pl = [(np.r_[0, np.roll(o, s)[:-1]] * q).mean() * 36500 for s in range(200, len(o) - 200, 50)]
    out["haven placebo"] = [real, float(np.mean(pl)), float((np.array(pl) >= real).mean())]; print("haven leg excess %/yr at full notional: real, shifted-timing mean, p:", np.round(out["haven placebo"], 3))
    pd.to_pickle(nav, c + "/nav_val.pkl")
else:
    H = (D("2025-03-31"), D("2025-11-28"))
    for k, s in SP.items():
        r = B.run(L.ent(s["sc"], s["gate"]), (VAL[0], H[1]), **{**L.reg, **{a: b for a, b in s.items() if a not in ("sc", "gate")}}); q = stats(r, *H); m = r["day"] >= H[0]; q["total"] = r["nav"][-1] / r["nav"][m][0] - 1; out[k] = q; nav[k] = r
        print(f"{k:26} 2025-04-01..11-28 total {q['total']*100:+.2f}%  annualised {q['cagr']*100:+.1f}%  dd {q['dd']*100:.1f}%  expo {q['expo']*100:.0f}%")
    for t in ("HYG", "LQD"): r = etf(t, *H); out[t] = stats(r) | {"total": r["nav"][-1] - 1}; print(f"{t:26} total {out[t]['total']*100:+.2f}%  dd {out[t]['dd']*100:.1f}%")
    f = np.prod(1 + B.rf[H[0] + 1 - B.dbase:H[1] + 1 - B.dbase]) - 1; out["TBILL"] = f; print(f"T-bills {f*100:+.2f}%"); pd.to_pickle(nav, c + "/nav_holdout.pkl")
(Path(__file__).parent / f"haven_{mode}.json").write_text(json.dumps(out, indent=1, default=float))
