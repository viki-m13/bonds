import os, sys, numpy as np, pandas as pd, time
from sim import *; from feats import load, NAMES; from model import *
c = os.environ["V3_CACHE"]
class Lab:
    def __init__(s, tag="research"):
        s.P = load(tag + ".npz"); s.F = np.load(f"{c}/feat_{tag}.npy"); s.G = np.load(f"{c}/feat2_{tag}.npy"); s.B = Book(s.P, s.F); B = s.B; s.n = len(s.P["day"])
        s.i, s.d, s.R, s.vol, s.dur = frame(B, s.F, s.G); s.j = B.prev[s.i]; s.r = {k: s.R[:, n] for n, k in enumerate(FE)}; P, j = s.P, s.j
        s.mat, s.cs, s.px = P["mat"][j], P["cs"][j], P["mid"][j]; s.tr = s.F[j, 0]; cp = P["cpn"][B.bor[j]]; s.ytm = (cp + (100 - s.px) / np.maximum(s.mat, 1)) / s.px
        s.k = s.d - B.dbase; hy = {n: B.ma("BAMLH0A0HYM2", n) for n in (5, 10, 20, 60, 120, 250)}; s.hy = hy; s.ratio = hy[10] / hy[120]
        s.dg = B.ma("DGS10", 10) - B.ma("DGS10", 120); s.reg = dict(m_in=~(s.ratio > 1.03), m_out=s.ratio > 1.08); s.nt = 0
        s.gate = (s.px >= 65) & (s.px <= 105) & (s.cs >= .03) & (s.tr >= .015) & (s.vol <= .10) & (s.mat <= 10) & ~((s.dg[s.k] > .3) & (s.mat > 5)); s.ccmq = (s.ytm + 2 * s.tr) / np.maximum(s.vol, .01)
    def ent(s, sc, gate=None):
        e = np.full(s.n, np.nan); e[s.i] = np.where(np.isfinite(sc) & (True if gate is None else gate), sc, np.nan); return e
    def rk(s, x): st = np.r_[0, np.flatnonzero(np.diff(s.d)) + 1, len(s.d)]; return _rk(np.asarray(x, np.float32), st)
    def go(s, tag, sc, gate=None, win=IS, wt=None, **kw):
        s.nt += 1; w = None
        if wt is not None: w = np.ones(s.n, np.float32); w[s.i] = wt
        r = s.B.run(s.ent(sc, gate), win, wt=w, **{**s.reg, **kw}); show(tag, r, (IS1, IS2) if win == IS else ()); return r
from model import _rank as _rk
