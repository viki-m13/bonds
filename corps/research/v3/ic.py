import os, numpy as np, pandas as pd, sys
from sim import *; from feats import load, NAMES; from feats2 import N2, label
C = os.environ["V3_CACHE"]; P = load("research.npz"); F = np.load(C + "/feat_research.npy"); G = np.load(C + "/feat2_research.npy"); B = Book(P, F)
END = IS[1]                                        # firewall: labels may not look past 2015-12-31
i = np.flatnonzero(B.ok & (P["day"] >= IS[0]) & (P["day"] <= IS[1])); j = B.prev[i]
u = (F[j, 2] >= 9) & (F[j, 11] >= .1) & (P["mat"][j] >= 2) & (P["mat"][j] <= 12) & (P["cs"][j] >= .01) & (P["cs"][j] <= .2) & (P["mid"][j] >= 60); i, j = i[u], j[u]
X = pd.DataFrame(np.c_[F[j], G[j]], columns=NAMES + N2)
X["cs"] = P["cs"][j]; X["dur"] = P["dur"][j]; X["px"] = P["mid"][j]; X["amt"] = P["amt"][j]; c = P["cpn"][B.bor[j]]; X["cpn"] = c
X["ytm"] = (c + (100 - X.px) / np.maximum(P["mat"][j], 1)) / X.px; X["cs_vol"] = X.cs / np.maximum(X.vol90, .005); X["ccmq"] = (X.ytm + 2 * X.trend) / np.maximum(X.vol90, .01); X["edge"] = (P["mid"][j] - P["ask"][i]) / X.px
X["mon"] = pd.to_datetime(P["day"][i], unit="D").to_period("M").astype(str); half = X.mon.values < "2010"
res = {}
for H in (60, 180, 365):
    y = label(P["off"], P["day"], P["ask"], P["bid"], P["mid"], P["cpn"], H, END)[i]; ok = np.isfinite(y); Z = X[ok]; yy = pd.Series(y[ok], Z.index); g = Z.mon
    ry = yy.groupby(g).rank(pct=True); 
    for f in [k for k in X if k != "mon"]:
        rx = Z[f].groupby(g).rank(pct=True); d = pd.DataFrame({"a": rx, "b": ry, "y": yy, "g": g}).dropna()
        ic = d.groupby("g")[["a", "b"]].corr().iloc[0::2, 1].droplevel(1); hi = d[d.a > .9].groupby("g").y.mean(); lo = d[d.a < .1].groupby("g").y.mean(); al = d.groupby("g").y.mean()
        nw = np.sqrt(max(1, H / 30)); res[(f, H)] = (ic.mean(), ic.mean() / ic.std() * np.sqrt(len(ic)) / nw, ic[ic.index < "2010"].mean(), ic[ic.index >= "2010"].mean(), (hi - al).mean() * 100, (lo - al).mean() * 100)
R = pd.DataFrame(res, index=["ic", "t", "ic0309", "ic1015", "top", "bot"]).T.round(3).unstack()
R = R.swaplevel(axis=1); print(len(i), "candidate rows"); print(pd.concat([R[180], R[365][["ic", "t", "top", "bot"]].add_suffix("_365"), R[60][["ic", "t"]].add_suffix("_60")], axis=1).sort_values("t", key=abs, ascending=False).to_string())
