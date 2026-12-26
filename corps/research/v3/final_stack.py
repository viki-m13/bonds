"""Frozen STACK evaluation: `val` = 2016-2024 funds / 2016-2025Q1 bonds; `holdout` = 2025-01..2026-12 funds / to 2025-11 bonds."""
import sys, json; mode = sys.argv[1]
from cefls import *; from lab import *; from macro import *; from sleeve import ann
from sim import stats as sst
END = "2024-12-31" if mode == "val" else "2026-12-23"; A, Z = ("2016-01-01", END) if mode == "val" else ("2025-01-01", END); out = {}
def d(x, a=A, z=Z): y = x[a:z]; m = (1 + y).resample("ME").prod() - 1; n = (1 + y).cumprod(); return dict(ann=m.mean() * 12, vol=m.std() * 12 ** .5, sh=m.mean() / m.std() * 12 ** .5, dd=(n / n.cummax() - 1).min(), total=n.iloc[-1] - 1, n=len(m))
def pr(t, s): out[t] = s; print(f"{t:36} {s['ann']*100:+6.1f}%/yr vol {s['vol']*100:4.1f} Sharpe {s['sh']:5.2f} dd {s['dd']*100:5.1f} total {s['total']*100:+.1f}%", flush=True)
x, t = cef_ls(END); pr("CEF sleeve (excess return)", d(x)); print("   turnover", np.round(t, 1), "by year", {y: round(((1 + x[str(y)]).prod() - 1) * 100, 1) for y in range(int(A[:4]), int(Z[:4]) + 1)})
for k, kw in (("40bp cost", dict(cost=.004)), ("10% borrow", dict(fee=.10)), ("one-day delay", dict(lag=1)), ("40bp + one-day delay", dict(cost=.004, lag=1))): pr("  sleeve, " + k, d(cef_ls(END, **kw)[0]))
import cef as _cef
px, r, disc, dv = _cef.load(END); rn = []
for q in range(40):
    S = pd.DataFrame(np.random.default_rng(q).random(disc.shape), disc.index, disc.columns).iloc[::21].reindex(disc.index).ffill().where(disc.notna()); f = lambda s: _cef.run(r, disc, dv, A, Z, s, n=20)[0].pct_change().fillna(0); rn.append(d(f(S) - f(-S))["sh"])
out["random picks"] = [float(np.mean(rn)), float(np.percentile(rn, 95)), float(np.max(rn))]; print("random picks (no borrow fee): mean/95th/max Sharpe", np.round(out["random picks"], 2))
L = Lab("research" if mode == "val" else "holdout"); B = L.B; W = (L.cs >= .015) & (L.vol <= .10) & (L.px <= 108) & (L.tr > 0) & (L.mat <= 10); cv = L.ytm / np.maximum(L.vol, .01); r10 = tsy(B, "DGS10", 8.0); hv = ovl(.5 * (L.ratio > 1.03), r10); G = grid(x, B.days)
dyn = 1 + ((L.hy[10] > 5) & (L.ratio < 1.0)); win = (VAL[0], D(END) if mode == "val" else D("2025-11-28")); wd = win if mode == "val" else (D("2024-12-31"), win[1]); nav = {}
for k, (sc, gt, kw) in {"STACK": (cv, W, dict(levd=dyn, overlay=hv + .5 * G)), "STACK-1x": (cv, W, dict(overlay=hv + .5 * G)), "bonds+haven, timed leverage": (cv, W, dict(levd=dyn, overlay=hv)), "HAVEN": (cv, W, dict(overlay=hv)), "CCMQ-L": (L.ccmq, L.gate, {})}.items():
    q = B.run(L.ent(sc, gt), win, **{**L.reg, **kw}); s = sst(q, *wd); m = q["day"] >= wd[0]; s["total"] = q["nav"][-1] / q["nav"][m][0] - 1; out[k] = s; nav[k] = q
    print(f"{k:30} cagr {s['cagr']*100:+6.2f} sh {s['sh']:.2f} shu {s['shu']:.2f} dd {s['dd']*100:6.1f} vol {s['vol']*100:.1f} total {s['total']*100:+.1f}%", flush=True)
pd.to_pickle((nav, x), c + f"/stack_{mode}.pkl"); (Path(__file__).parent / f"stack_{mode}.json").write_text(json.dumps(out, indent=1, default=float))
