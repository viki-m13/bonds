import os, numpy as np, time
from sim import *; from feats import load
P = load("research.npz"); F = np.load(os.environ["V3_CACHE"] + "/feat_research.npy"); B = Book(P, F); T = time.time()
tr, vol, n90 = F[:, 0], F[:, 1], F[:, 2]; m = P["mid"]; mat = P["mat"]; c = P["cpn"][B.bor]
y = (c + (100 - m) / np.maximum(mat, 1)) / m
g = (m >= 65) & (m <= 105) & (P["cs"] >= .03) & (P["cs"] <= .2) & (tr >= .015) & (vol <= .10) & (mat >= 2) & (mat <= 10) & (n90 >= 9)
sc = np.where(g, (y + 2 * tr) / np.maximum(vol, .01), np.nan)
dg = B.ma("DGS10", 10) - B.ma("DGS10", 120); ratio = B.ma("BAMLH0A0HYM2", 10) / B.ma("BAMLH0A0HYM2", 120)
s = B.entry(sc); hot = (dg > .30)[P["day"] - B.dbase]; s[hot & (mat > 5)] = np.nan
kw = dict(m_in=~(ratio > 1.03), m_out=ratio > 1.08)
r = B.run(s, IS, **kw); T1 = time.time(); show("CCMQ-L on v3 engine IS", r, (IS1, IS2)); r = B.run(s, VAL, **kw); show("CCMQ-L on v3 engine 2016-25", r)
print("sim seconds", time.time() - T1, "codes", np.unique(r["tinfo"][:, 1], return_counts=True))
