"""Causal day-by-day corporate bond book (numba). Decisions on day t use data through t-1;
fills use day-t customer prints. $ AUM, 20% volume caps both ways, sqrt impact, bid marks,
multi-day exits, vanished bonds settled 30d after last print, no coupon once mid < 40."""
import os, numpy as np, pandas as pd
from numba import njit
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
D = lambda s: int(np.datetime64(s, "D").astype(int))
IS = (D("2003-01-01"), D("2015-12-31")); IS1 = (D("2003-01-01"), D("2009-12-31")); IS2 = (D("2010-01-01"), D("2015-12-31"))
VAL = (D("2016-01-01"), D("2025-03-31"))

@njit(cache=True)
def _sim(d0, d1, dptr, drow, dbase, day, mid, bid, ask, dv, ba, bor, lastday, cpn, iss, score, wt, xsig, m_in, m_out, rf,
         lev0, fsprd, sleeve, overlay, K, maxpos, maxnew, maxhold, minhold, cool, part, h, imp, minfrac, aum0, trow, tret, tinfo, levd, pi):
    nb = len(lastday); T = d1 - d0 + 1
    pob = np.full(nb, -1, np.int64); iss_n = np.zeros(iss.max() + 1, np.int64); cd = np.full(nb, -10**9, np.int64)
    P = maxpos + 5
    pb = np.full(P, -1, np.int64); par = np.zeros(P); mark = np.zeros(P); ed = np.zeros(P, np.int64); acc = np.zeros(P)
    flag = np.zeros(P, np.int64); cost = np.zeros(P); proc = np.zeros(P); dead = np.zeros(P, np.int64); er = np.zeros(P, np.int64)
    cash = aum0; nav = np.zeros(T); expo = np.zeros(T); npos = np.zeros(T); nt = 0; navp = aum0; turn = 0.0
    for t in range(d0, d1 + 1):
        ti = t - d0; k = t - dbase; lev = lev0 * levd[k]
        cash += (cash * (rf[k] + sleeve[k]) if cash > 0 else cash * (rf[k] + fsprd / 365.0)) + navp * overlay[k]
        for p in range(P):                                         # coupon + market/time flags (info <= t-1)
            b = pb[p]
            if b < 0: continue
            if not dead[p]: acc[p] += cpn[b] / 365.0
            if flag[p] == 0:
                if t - ed[p] >= maxhold: flag[p] = 1
                elif m_out[k] and t - ed[p] >= minhold: flag[p] = 2
            if t >= lastday[b] + 30 and lastday[b] < d1 - 30:      # vanished from tape: settle, haircut if distressed
                m = mark[p]; px = m - h if m >= 80 else min(m, 40.0) - h
                proc[p] += par[p] / 100 * (max(px, 0.01) + acc[p]); cash += par[p] / 100 * (max(px, 0.01) + acc[p]); par[p] = 0
                flag[p] = 5
            if par[p] <= 1e-6:
                if nt < len(trow): trow[nt] = er[p]; tret[nt] = proc[p] / cost[p] - 1; tinfo[nt, 0] = t - ed[p]; tinfo[nt, 1] = flag[p]; nt += 1
                pob[b] = -1; iss_n[iss[b]] -= 1; cd[b] = t; pb[p] = -1
        a, z = dptr[k], dptr[k + 1]; rows = drow[a:z]
        for r in rows:                                             # manage held bonds that printed today
            p = pob[bor[r]]
            if p < 0: continue
            if flag[p] and np.isfinite(bid[r]) and dv[r] > 0:
                v = dv[r] * 1e6; q = min(par[p] / 100 * bid[r], part * v)
                px = max(bid[r] + pi * (ba[r] if np.isfinite(ba[r]) else 0.0) - h - imp * np.sqrt(q / v), 0.01); sold = min(par[p], q / bid[r] * 100)
                got = sold / 100 * (px + acc[p]); cash += got; proc[p] += got; par[p] -= sold; turn += q
                if par[p] / 100 * bid[r] < 1000: par[p] = min(par[p], 1e-7) if par[p] < 1 else par[p]
            if np.isfinite(bid[r]): mark[p] = bid[r]
            else: mark[p] = mid[r] - (0.5 * ba[r] if np.isfinite(ba[r]) else 0.25)
            if mid[r] < 40: dead[p] = 1
            if flag[p] == 0 and xsig[r] and t - ed[p] >= minhold: flag[p] = 3      # acts from the next print on
            if par[p] <= 1e-6:
                b = pb[p]
                if nt < len(trow): trow[nt] = er[p]; tret[nt] = proc[p] / cost[p] - 1; tinfo[nt, 0] = t - ed[p]; tinfo[nt, 1] = flag[p]; nt += 1
                pob[b] = -1; iss_n[iss[b]] -= 1; cd[b] = t; pb[p] = -1
        no = 0
        for p in range(P): no += pb[p] >= 0
        if m_in[k] and z > a:
            sc = score[rows]; idx = np.argsort(-np.where(np.isfinite(sc), sc, -1e30)); added = 0
            for u in idx:
                if not np.isfinite(sc[u]) or added >= maxnew or no >= maxpos: break
                r = rows[u]; b = bor[r]
                if pob[b] >= 0 or iss_n[iss[b]] > 0 or t - cd[b] < cool: continue
                tgt = navp / K * lev * wt[r]; v = dv[r] * 1e6
                if not v > 0: continue
                q = min(tgt, part * v, cash + (lev - 1.0) * navp)
                if q < minfrac * tgt:
                    if cash + (lev - 1.0) * navp < minfrac * navp / K: break
                    continue
                px = ask[r] - pi * (ba[r] if np.isfinite(ba[r]) else 0.0) + h + imp * np.sqrt(q / v)
                for p in range(P):
                    if pb[p] < 0: break
                pb[p] = b; pob[b] = p; iss_n[iss[b]] += 1; par[p] = q / px * 100; ed[p] = t; acc[p] = 0; flag[p] = 0; dead[p] = 0; er[p] = r
                cost[p] = q; proc[p] = 0; mark[p] = bid[r] if np.isfinite(bid[r]) else ask[r] - (ba[r] if np.isfinite(ba[r]) else 0.5)
                cash -= q; added += 1; no += 1; turn += q
        inv = 0.0
        for p in range(P):
            if pb[p] >= 0: inv += par[p] / 100 * (mark[p] + acc[p])
        navp = cash + inv; nav[ti] = navp; expo[ti] = inv / navp; npos[ti] = no
    return nav / aum0, expo, npos, nt, turn

class Book:
    """Holds the panel plus per-day indexes; run() simulates one spec."""
    def __init__(self, P, F):
        self.P, self.F = P, F; day = P["day"]; self.bor = np.repeat(np.arange(len(P["off"]) - 1), np.diff(P["off"])).astype(np.int64)
        self.dbase = int(day.min()); nd = int(day.max()) - self.dbase + 2
        self.drow = np.argsort(day, kind="stable").astype(np.int64); self.dptr = np.searchsorted(day[self.drow], np.arange(nd + 1) + self.dbase).astype(np.int64)
        self.days = np.arange(nd) + self.dbase; self.last = day[P["off"][1:] - 1].astype(np.int64)
        c6 = np.array([c[:6] for c in P["cusip"]]); key = np.where(P["permno"] > 0, P["permno"].astype(str), c6)
        self.iss = np.unique(key, return_inverse=True)[1].astype(np.int64)
        self.rf = self.fred("DGS3MO", 1, REPO / "corps/data/etf/DGS3MO.csv") / 100 / 365
        prev = np.arange(len(day)) - 1; prev[P["off"][:-1]] = -1
        self.ok = (prev >= 0) & (day - day[prev] <= 10) & np.isfinite(P["ask"]) & (P["ask"] <= P["mid"][prev] + 0.25) & (P["ask"] > 20) & (P["dv"] > 0)
        self.prev = prev
    def fred(self, name, lag=2, path=None):
        d = pd.read_csv(path or REPO / f"data/fred/{name}.csv"); v = pd.to_numeric(d.iloc[:, 1], errors="coerce")
        s = pd.Series(v.values, pd.to_datetime(d.iloc[:, 0]).values.astype("datetime64[D]").astype(int)).dropna()
        return s.reindex(np.arange(self.dbase - 1500, self.days[-1] + 1)).ffill().shift(lag).reindex(self.days).to_numpy()
    def ma(self, name, n, lag=2):
        d = pd.read_csv(REPO / f"data/fred/{name}.csv"); v = pd.to_numeric(d.iloc[:, 1], errors="coerce")
        s = pd.Series(v.values, pd.to_datetime(d.iloc[:, 0]).values.astype("datetime64[D]").astype(int)).dropna()
        return s.reindex(np.arange(self.dbase - 900, self.days[-1] + 1)).ffill().rolling(n, min_periods=n // 3).mean().shift(lag).reindex(self.days).to_numpy()
    def entry(self, row_score):
        """row_score[j] known after row j -> usable at the next row i=j+1 if tradable."""
        s = np.full(len(row_score), np.nan); i = np.flatnonzero(self.ok); s[i] = row_score[self.prev[i]]; return s
    def run(self, score, win, wt=None, xsig=None, m_in=None, m_out=None, lev=1.0, fsprd=0.01, sleeve=None, overlay=None, K=75, maxpos=150, maxnew=5,
            maxhold=540, minhold=21, cool=30, part=0.2, h=0.125, imp=1.0, minfrac=0.25, aum0=10e6, levd=None, pi=0.0):
        P = self.P; n = len(P["day"]); nd = len(self.days); z = np.zeros(nd)
        trow = np.zeros(60000, np.int64); tret = np.zeros(60000); ti = np.zeros((60000, 2))
        nav, ex, npos, nt, turn = _sim(win[0], win[1], self.dptr, self.drow, self.dbase, P["day"], P["mid"], P["bid"], P["ask"], P["dv"], self.F[:, 10], self.bor,
            self.last, P["cpn"], self.iss, score, np.ones(n, np.float32) if wt is None else wt, np.zeros(n, np.bool_) if xsig is None else xsig,
            np.ones(nd, np.bool_) if m_in is None else m_in, np.zeros(nd, np.bool_) if m_out is None else m_out, self.rf, lev, fsprd,
            z if sleeve is None else sleeve, z if overlay is None else overlay, K, maxpos, maxnew, maxhold, minhold, cool, part, h, imp, minfrac, aum0, trow, tret, ti, np.ones(nd) if levd is None else levd, pi)
        return dict(day=np.arange(win[0], win[1] + 1), nav=nav, expo=ex, npos=npos, trow=trow[:nt], tret=tret[:nt], tinfo=ti[:nt], turn=turn, rf=self.rf[win[0] - self.dbase:win[1] + 1 - self.dbase])

def stats(r, a=None, b=None):
    m = np.ones(len(r["day"]), bool) if a is None else (r["day"] >= a) & (r["day"] <= b)
    d, n = r["day"][m], r["nav"][m] / r["nav"][m][0]; ix = pd.to_datetime(d, unit="D")
    x = pd.Series(n, ix).resample("ME").last(); x = pd.concat([pd.Series([1.0], [ix[0] - pd.Timedelta(days=1)]), x]).pct_change().dropna()
    f = (1 + pd.Series(r["rf"][m], ix)).resample("ME").prod() - 1; e = x.values - f.values; rho = np.corrcoef(e[1:], e[:-1])[0, 1]; rg = np.clip(rho, 0, .9)
    u = (e[1:] - rg * e[:-1]) / (1 - rg)
    return dict(cagr=n[-1] ** (365.25 / (d[-1] - d[0])) - 1, sh=e.mean() / e.std(ddof=1) * 12 ** .5, shu=u.mean() / u.std(ddof=1) * 12 ** .5,
                dd=(n / np.maximum.accumulate(n) - 1).min(), expo=r["expo"][m].mean(), vol=e.std() * 12 ** .5)
def show(tag, r, parts=()):
    s = stats(r); t = f"{tag:38} cagr={s['cagr']*100:+6.2f} sh={s['sh']:5.2f} shu={s['shu']:5.2f} dd={s['dd']*100:6.1f} vol={s['vol']*100:4.1f} expo={s['expo']*100:3.0f} n={len(r['tret'])} win={(r['tret']>0).mean()*100:.0f}"
    for a, b in parts: q = stats(r, a, b); t += f" | {q['cagr']*100:+.1f}/{q['shu']:.2f}/{q['dd']*100:.0f}"
    print(t, flush=True); return s
