"""Post-hoc description only: no spec changes. Combined 2016-01..2025-11 record and the curve."""
from sim import *; import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
c = os.environ["V3_CACHE"]; H = pd.read_pickle(c + "/nav_holdout.pkl"); V = pd.read_pickle(c + "/nav_val.pkl"); cut = D("2025-03-31"); M = {}; out = {}
for k, r in H.items():
    s = stats(r); out[k] = s; print(f"{k:26} 2016-01..2025-11 cagr {s['cagr']*100:+.2f} sh {s['sh']:.2f} shu {s['shu']:.2f} dd {s['dd']*100:.1f} vol {s['vol']*100:.1f}")
    n = pd.Series(r["nav"], pd.to_datetime(r["day"], unit="D")).resample("ME").last(); M[k] = n.pct_change().dropna()
    y = n.resample("YE").last(); y = pd.concat([pd.Series([1.0], [pd.Timestamp("2015-12-31")]), y]).pct_change().dropna(); print("   ", {i.year: round(v * 100, 1) for i, v in y.items()})
d = (M["HAVEN"] - M["CCMQ-L"]); h = d["2025-04":]; print("holdout monthly HAVEN-CCMQ-L %:", (h * 100).round(2).tolist(), "t", round(h.mean() / h.std() * len(h) ** .5, 2), "| corr 2016+", round(M["HAVEN"].corr(M["CCMQ-L"]), 2))
p = d[:"2025-03"]; r8 = p.rolling(8).sum().dropna(); print("share of 8-month windows 2016-2025Q1 where HAVEN lagged by at least this much:", round((r8 <= h.sum()).mean(), 3))
json.dump(out, open(Path(__file__).parent / "haven_combined.json", "w"), indent=1, default=float)
def etf(t, days): q = pd.read_csv(REPO / f"data/etfs/{t}.csv"); s = pd.Series(q.Close.values, pd.to_datetime(q.Date)); return s.reindex(days, method="ffill")
fig, ax = plt.subplots(2, 1, figsize=(12, 10), dpi=150); C = {"HAVEN": "#0b7a75", "HAVEN-1.5": "#7b2d8b", "CCMQ-L": "#1f5aa6"}
for a, src, sfx, t in ((ax[0], V, "|FULL", "2003 to 2025-03, growth of $1 (log). White: rules chosen here. Shaded: 2016 on"), (ax[1], H, "", "2016-01 to 2025-11, fresh $10M. Shaded: holdout, never seen before this run")):
    for k, col in C.items(): r = src[k + sfx]; a.plot(pd.to_datetime(r["day"], unit="D"), r["nav"], color=col, lw=2, label=k)
    ix = pd.to_datetime(r["day"], unit="D")
    for e, col in (("HYG", "#f4a261"), ("LQD", "#e76f51")):
        s = etf(e, ix); f = s.first_valid_index(); base = src["CCMQ-L" + sfx]["nav"][ix.get_loc(f)]; a.plot(ix, s / s[f] * base, color=col, lw=1.1, label=e + (" (joins CCMQ-L line at start)" if base > 1.01 else ""))
    a.set_title(t, fontsize=11); a.grid(alpha=.3); a.legend(fontsize=9)
ax[0].set_yscale("log"); ax[0].axvspan(pd.Timestamp("2016-01-01"), pd.Timestamp("2025-03-31"), color="#f4f1de", alpha=.7, zorder=0); ax[1].axvspan(pd.Timestamp("2025-04-01"), pd.Timestamp("2025-11-28"), color="#f4f1de", alpha=.9, zorder=0)
from matplotlib.ticker import ScalarFormatter, NullFormatter; ax[0].set_yticks([1, 2, 3, 4, 6]); ax[0].yaxis.set_major_formatter(ScalarFormatter()); ax[0].yaxis.set_minor_formatter(NullFormatter())
plt.tight_layout(); plt.savefig(Path(__file__).parent / "haven_curve.png")
