"""APEX-CARRY: Pre-Registered Frozen Specification & Full IS / OOS Validation Suite.

All parameters in `APEX_FROZEN_SPEC` and `APEX_FROZEN_SIM` were discovered and locked
strictly on the air-gapped In-Sample window (`2003-01-01 .. 2015-12-31`, split into
`IS1: 2003-2009` and `IS2: 2010-2015`) in `corps/research/apex_carry/is_final_select.py`
(`S5_hold365_full_deploy`), before any Out-of-Sample (`2016-01-01 .. 2025-03-31`) data
was loaded or inspected.

Usage:
    python corps/research/apex_carry_validate.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE_DIR = Path(os.environ.get("APEX_CACHE_DIR", "/tmp/corps_cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "apex_carry"))
import engine2 as e2  # noqa: E402
import is_live_engine as ile  # noqa: E402

IS_LO = e2.D("2003-01-01")
IS_MID = e2.D("2009-12-31")
IS2_LO = e2.D("2010-01-01")
IS_HI = e2.D("2015-12-31")
OOS_LO = e2.D("2016-01-01")
OOS_HI = e2.D("2025-03-31")


def ds(day_int: int) -> str:
    return str(np.datetime64(int(day_int), "D"))

# ============================================================================
# FROZEN PRE-REGISTERED SPECIFICATION (from IS `S5_hold365_full_deploy`)
# ============================================================================
APEX_FROZEN_SPEC = {
    "use_regime": True,
    "macro_exit": False,
    "snapback": True,
    "rate_mat": True,
    "req_non_crash": True,
    "min_amt": 250_000.0,     # $250M minimum issue size (`amt_out` in $k)
    "min_n90": 15.0,          # >= 15 prints in trailing 90 calendar days
    "min_dv60": 0.25,         # >= $0.25M/day trailing 60d dealer volume
    "max_ba": 0.80,           # <= 0.80 pt trailing 60d realized bid-ask
    "min_mat": 2.2,
    "max_mat": 10.0,          # Tightens to 6.0y when 60d DGS5 change > +35 bps
    "min_px": 82.0,           # Relaxes to 70.0 in post-crisis snapback
    "max_px": 108.0,
    "min_iss_px": 78.0,       # Relaxes to 68.0 in post-crisis snapback
    "min_cs": 0.012,          # >= 120 bps OAS
    "max_cs": 0.10,           # Relaxes to 0.16 (1600 bps) in post-crisis snapback
    "max_markup": 0.30,       # Dealer ask s_px[t] <= mid[t-1] + 0.30 pt
    "min_markup": -1.25,      # Reject broken prints < mid[t-1] - 1.25 pt
    "w_alpha": 0.20,          # Weight on (0.5 * macro_catchup + 0.5 * spread_compression)
    "risk_pow": 1.0,          # Relaxes to 0.65 in post-crisis snapback
    "dur_pen": 0.0015,        # Duration tail penalty per year of maturity
    "pure_t1_cost": False,    # Optional sensitivity: exclude max(ep-mp, 0) from cost_ann
    "random_rank": False,     # Control: random selection inside identical universe/regime gates
}

APEX_FROZEN_SIM = {
    "aum0": 10_000_000.0,
    "K": 50,
    "max_positions": 110,
    "max_part": 0.20,
    "min_lot_usd": 35_000.0,
    "max_iss_pos": 1,
    "reentry_cool": 30,
    "max_slot_mult": 1.5,
    "h": 0.125,
    "impact": 0.35,           # Also evaluated at conservative impact = 1.0 (CCMQ-L match)
    "min_hold": 30,
    "max_hold": 365,
    "min_mat_roll": 1.25,
    "max_exit_prints": 20,
    "exit_win": 90,
    "mode": "central",
}

COLS = [
    "ep", "dv_ed", "mp", "yp", "cp", "mfp", "agep", "cpn", "amt",
    "v90", "rv90", "t20", "t60", "t120", "dc60", "ba", "n90", "dv60",
    "imin_px", "itr60", "idc60", "ics", "iobs",
]


def build_causal_events(bonds: dict, lo_day: int, hi_day: int, cache_path: Path | None = None) -> dict:
    """Build strictly causal (`<= t-1`) daily entry candidate array over `[lo_day, hi_day]`.

    Every bond-level feature (`mp`, `yp`, `cp`, `mfp`, `v90`, `t20`, `t60`, `dc60`, `ba`,
    `n90`, `dv60`) is indexed at `ip = ci - 1` (`day[ip] < day[ci]`), and every issuer
    complex feature (`imin_px`, `itr60`, `idc60`, `ics`, `iobs`) uses `side='left'`
    searchsorted strictly `< day[ci]`. Only the dealer ask quote `s_px[ci]` and entry
    day volume `dv[ci]` come from execution day `day[ci]`.
    """
    if cache_path is not None and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    six_list = list(bonds.keys())
    iss_obs: dict[str, list] = {}
    cand_raw = []

    for b_id, six in enumerate(six_list):
        b = bonds[six]
        day = b["day"]
        m_hi = day <= hi_day
        if m_hi.sum() < 6:
            continue
        day = day[m_hi]
        n = len(day)
        mid = b["mid"][m_hi].astype(np.float64)
        spx = b["s_px"][m_hi].astype(np.float64)
        ppx = b["p_px"][m_hi].astype(np.float64)
        ytw = b["ytw"][m_hi].astype(np.float64) / 100.0
        cs = b["cs"][m_hi].astype(np.float64)
        matf = b["matf"][m_hi].astype(np.float64)
        age = b["age"][m_hi].astype(np.float64)
        dv = np.nan_to_num(b["dv"][m_hi].astype(np.float64), nan=0.0)

        idx_dt = pd.to_datetime(day, unit="D")
        s_mid = pd.Series(mid, index=idx_dt)
        med20 = s_mid.rolling("20D", min_periods=3).median().to_numpy()
        med60 = s_mid.rolling("60D", min_periods=5).median().to_numpy()
        med120 = s_mid.rolling("120D", min_periods=8).median().to_numpy()
        vol90 = s_mid.rolling("90D", min_periods=5).std().to_numpy() / np.maximum(med60, 1.0)
        rvol90 = s_mid.pct_change().rolling("90D", min_periods=5).std().to_numpy()

        cs60 = pd.Series(cs, index=idx_dt).rolling("60D", min_periods=5).median().to_numpy()
        dcs60 = cs - cs60

        hs_day = np.where(
            np.isfinite(spx) & np.isfinite(ppx),
            np.maximum(spx - ppx, 0.0),
            np.where(
                np.isfinite(spx) & np.isfinite(mid),
                2.0 * np.maximum(spx - mid, 0.0),
                np.where(np.isfinite(ppx) & np.isfinite(mid), 2.0 * np.maximum(mid - ppx, 0.0), np.nan),
            ),
        )
        ba60 = pd.Series(hs_day, index=idx_dt).rolling("60D", min_periods=3).median().to_numpy()

        cdv = np.concatenate([[0.0], np.cumsum(dv)])
        j60 = np.searchsorted(day, day - 60, side="left")
        j90 = np.searchsorted(day, day - 90, side="left")
        idx_self = np.arange(n)
        n90_incl = idx_self - j90 + 1
        dv60_incl = (cdv[idx_self + 1] - cdv[j60]) / np.maximum(idx_self - j60 + 1, 1)

        tr20 = (mid - med20) / np.maximum(med20, 1.0)
        tr60 = (mid - med60) / np.maximum(med60, 1.0)
        tr120 = (mid - med120) / np.maximum(med120, 1.0)

        iss = six[:6]
        ok_iss = np.isfinite(mid) & np.isfinite(tr60) & np.isfinite(cs)
        if ok_iss.any():
            iss_obs.setdefault(iss, []).append((
                day[ok_iss],
                mid[ok_iss].astype(np.float32),
                tr60[ok_iss].astype(np.float32),
                np.nan_to_num(dcs60[ok_iss], nan=0.0).astype(np.float32),
                cs[ok_iss].astype(np.float32),
            ))

        ci = np.flatnonzero(np.isfinite(spx) & (day >= lo_day) & (day <= hi_day))
        ci = ci[ci >= 5]
        if len(ci) == 0:
            continue
        ip = ci - 1
        ed_v = day[ci]
        ok = (
            ((ed_v - day[ip]) <= 14)
            & (n90_incl[ip] >= 5)
            & np.isfinite(mid[ip]) & (mid[ip] >= 45.0) & (mid[ip] <= 135.0)
            & np.isfinite(ytw[ip])
            & np.isfinite(cs[ip]) & (cs[ip] >= 0.002) & (cs[ip] <= 0.35)
            & np.isfinite(matf[ip]) & (matf[ip] >= 1.2) & (matf[ip] <= 40.0)
            & np.isfinite(vol90[ip]) & np.isfinite(tr60[ip])
        )
        if not ok.any():
            continue
        ci = ci[ok]
        ip = ip[ok]
        ed_v = ed_v[ok]
        m_cnt = len(ci)

        rv_v = np.where(np.isfinite(rvol90[ip]), rvol90[ip], vol90[ip])
        t20_v = np.where(np.isfinite(tr20[ip]), tr20[ip], tr60[ip])
        t120_v = np.where(np.isfinite(tr120[ip]), tr120[ip], tr60[ip])
        dc60_v = np.nan_to_num(dcs60[ip], nan=0.0)
        ba_v = np.where(np.isfinite(ba60[ip]), ba60[ip], 0.80)
        age_v = np.where(np.isfinite(age[ip]), age[ip], 2.0)

        F_b = np.empty((m_cnt, 23), dtype=np.float32)
        F_b[:, 0] = spx[ci]
        F_b[:, 1] = dv[ci]
        F_b[:, 2] = mid[ip]
        F_b[:, 3] = ytw[ip]
        F_b[:, 4] = cs[ip]
        F_b[:, 5] = matf[ip]
        F_b[:, 6] = age_v
        F_b[:, 7] = float(b["cpn_true"]) / 100.0
        F_b[:, 8] = float(b["amt_out"])
        F_b[:, 9] = vol90[ip]
        F_b[:, 10] = rv_v
        F_b[:, 11] = t20_v
        F_b[:, 12] = tr60[ip]
        F_b[:, 13] = t120_v
        F_b[:, 14] = dc60_v
        F_b[:, 15] = ba_v
        F_b[:, 16] = n90_incl[ip]
        F_b[:, 17] = dv60_incl[ip]
        cand_raw.append((b_id, iss, ed_v, F_b))

    iss_daily = {}
    for iss, chunks in iss_obs.items():
        if len(chunks) == 1:
            d_c, m_c, tr_c, dc_c, cs_c = chunks[0]
        else:
            d_c = np.concatenate([c[0] for c in chunks])
            m_c = np.concatenate([c[1] for c in chunks])
            tr_c = np.concatenate([c[2] for c in chunks])
            dc_c = np.concatenate([c[3] for c in chunks])
            cs_c = np.concatenate([c[4] for c in chunks])
            ord_i = np.argsort(d_c, kind="mergesort")
            d_c, m_c, tr_c, dc_c, cs_c = d_c[ord_i], m_c[ord_i], tr_c[ord_i], dc_c[ord_i], cs_c[ord_i]

        csum_tr = np.concatenate([[0.0], np.cumsum(tr_c, dtype=np.float64)])
        csum_dc = np.concatenate([[0.0], np.cumsum(dc_c, dtype=np.float64)])
        csum_cs = np.concatenate([[0.0], np.cumsum(cs_c, dtype=np.float64)])

        chg = np.flatnonzero(d_c[1:] != d_c[:-1]) + 1
        u_starts = np.concatenate([[0], chg])
        u_d = d_c[u_starts]
        u_min = np.minimum.reduceat(m_c, u_starts)
        rmin30 = pd.Series(u_min, index=pd.to_datetime(u_d, unit="D")).rolling("30D", min_periods=1).min().to_numpy(np.float32)
        iss_daily[iss] = (d_c, csum_tr, csum_dc, csum_cs, u_d, rmin30)
    del iss_obs

    ed_chunks = []
    bid_chunks = []
    F_chunks = []
    for b_id, iss, ed_v, F_b in cand_raw:
        rec = iss_daily.get(iss)
        if rec is not None:
            d_c, csum_tr, csum_dc, csum_cs, u_d, rmin30 = rec
            ia = np.searchsorted(d_c, ed_v - 30, side="left")
            iz = np.searchsorted(d_c, ed_v, side="left")
            cnt = iz - ia
            has = cnt > 0
            safe_cnt = np.maximum(cnt, 1)
            F_b[:, 19] = np.where(has, (csum_tr[iz] - csum_tr[ia]) / safe_cnt, F_b[:, 12])
            F_b[:, 20] = np.where(has, (csum_dc[iz] - csum_dc[ia]) / safe_cnt, F_b[:, 14])
            F_b[:, 21] = np.where(has, (csum_cs[iz] - csum_cs[ia]) / safe_cnt, F_b[:, 4])
            F_b[:, 22] = cnt.astype(np.float32)

            uk = np.searchsorted(u_d, ed_v, side="left") - 1
            ok_u = (uk >= 0) & ((ed_v - u_d[np.maximum(uk, 0)]) <= 30)
            F_b[:, 18] = np.where(ok_u, rmin30[np.maximum(uk, 0)], F_b[:, 2])
        else:
            F_b[:, 18] = F_b[:, 2]
            F_b[:, 19] = F_b[:, 12]
            F_b[:, 20] = F_b[:, 14]
            F_b[:, 21] = F_b[:, 4]
            F_b[:, 22] = 0.0

        ed_chunks.append(ed_v)
        bid_chunks.append(np.full(len(ed_v), b_id, dtype=np.int32))
        F_chunks.append(F_b)

    ed_all = np.concatenate(ed_chunks)
    bid_all = np.concatenate(bid_chunks)
    F_all = np.vstack(F_chunks)

    ord_d = np.argsort(ed_all, kind="mergesort")
    ed_all = ed_all[ord_d]
    bid_all = bid_all[ord_d]
    F_all = F_all[ord_d]

    chg_d = np.flatnonzero(ed_all[1:] != ed_all[:-1]) + 1
    day_starts = np.concatenate([[0], chg_d]).astype(np.int32)
    day_ends = np.concatenate([chg_d, [len(ed_all)]]).astype(np.int32)
    u_days = ed_all[day_starts]

    out = {
        "six_list": six_list,
        "cols": COLS,
        "u_days": u_days,
        "day_starts": day_starts,
        "day_ends": day_ends,
        "bid": bid_all,
        "F": F_all,
    }
    if cache_path is not None:
        with open(cache_path, "wb") as f:
            pickle.dump(out, f, protocol=5)
    print(f"Built causal event cache [{ds(lo_day)}..{ds(hi_day)}]: {len(ed_all):,} rows across {len(u_days):,} days ({time.time()-t0:.1f}s)", flush=True)
    return out


def prepare_macro(lo_day: int, hi_day: int, max_source_day: int | None = None) -> dict:
    macro = ile.build_macro_grid(lo_day, hi_day, lag_days=2, max_source_day=max_source_day)
    for k in ["dgs5", "dgs10", "bbb", "hy"]:
        s = pd.Series(macro[k])
        macro[f"{k}_c20"] = (macro[k] - s.shift(20).bfill().to_numpy()) / 100.0
    return macro


def build_daily_picks(ev: dict, macro: dict, lo_day: int, hi_day: int, spec: dict, max_hold: int, seed: int = 42) -> tuple[dict, np.ndarray]:
    idx_map = macro["idx_map"]
    m_days = macro["days"]
    hy = macro["hy"]
    hy_ma20 = macro["hy_ma20"]
    hy_r60 = macro["hy_ratio60"]
    bbb_r60 = macro["bbb_ratio60"]
    dgs5_c60 = macro["dgs5_chg60"]
    dy5_20 = macro["dgs5_c20"]
    dy10_20 = macro["dgs10_c20"]
    dbbb_20 = macro["bbb_c20"]
    dhy_20 = macro["hy_c20"]

    if spec.get("use_regime", True):
        widening = (hy > hy_ma20 * 1.02) & ((hy_r60 > 1.14) | (bbb_r60 > 1.15))
        entry_ok = ~widening
        exit_m = (hy_r60 >= 1.32) & (hy > hy_ma20 * 1.04) & (hy >= 6.0) if spec.get("macro_exit", False) else np.zeros(len(m_days), bool)
    else:
        entry_ok = np.ones(len(m_days), bool)
        exit_m = np.zeros(len(m_days), bool)

    macro_exit_days = m_days[exit_m]
    daily_picks: dict[int, list] = {}
    hold_yr = max_hold / 365.0

    six_list = ev["six_list"]
    u_days = ev["u_days"]
    d_starts = ev["day_starts"]
    d_ends = ev["day_ends"]
    bid_arr = ev["bid"]
    F = ev["F"]
    rng = np.random.default_rng(seed)

    for di, ed in enumerate(u_days):
        ed_i = int(ed)
        if ed_i < lo_day or ed_i > hi_day:
            continue
        mi = idx_map.get(ed_i)
        if mi is None or not entry_ok[mi]:
            continue

        snapback = spec.get("snapback", True) and (hy[mi] >= 5.5) and (hy[mi] <= hy_ma20[mi] * 1.01)
        max_mat = 6.0 if (spec.get("rate_mat", True) and dgs5_c60[mi] > 0.35) else spec.get("max_mat", 10.0)
        min_px = 70.0 if snapback else spec.get("min_px", 82.0)
        max_cs = 0.16 if snapback else spec.get("max_cs", 0.10)

        s, e = int(d_starts[di]), int(d_ends[di])
        sub = F[s:e]
        ep = sub[:, 0]
        dv_ed = sub[:, 1]
        mp = sub[:, 2]
        yp = sub[:, 3]
        cp = sub[:, 4]
        mfp = sub[:, 5]
        cpn = sub[:, 7]
        amt = sub[:, 8]
        v90 = sub[:, 9]
        t20 = sub[:, 11]
        t60 = sub[:, 12]
        dc60 = sub[:, 14]
        ba = sub[:, 15]
        n90 = sub[:, 16]
        dv60 = sub[:, 17]
        imin_px = sub[:, 18]
        itr60 = sub[:, 19]

        ok = (
            (amt >= spec.get("min_amt", 250_000.0))
            & (n90 >= spec.get("min_n90", 15.0))
            & (dv60 >= spec.get("min_dv60", 0.25))
            & (ba <= spec.get("max_ba", 0.80))
            & (mfp >= spec.get("min_mat", 2.2)) & (mfp <= max_mat)
            & (mp >= min_px) & (mp <= spec.get("max_px", 108.0))
            & (imin_px >= (68.0 if snapback else spec.get("min_iss_px", 78.0)))
            & (cp >= spec.get("min_cs", 0.012)) & (cp <= max_cs)
            & (ep <= mp + spec.get("max_markup", 0.30))
            & (ep >= mp + spec.get("min_markup", -1.25))
        )
        if spec.get("req_non_crash", True):
            ok &= (t60 >= -0.025) & (itr60 >= -0.020)

        idx = np.flatnonzero(ok)
        if not len(idx):
            continue

        if spec.get("random_rank", False):
            sc = rng.standard_normal(len(idx))
        else:
            ep_s = ep[idx]
            mp_s = mp[idx]
            yp_s = yp[idx]
            cp_s = cp[idx]
            mfp_s = mfp[idx]
            cpn_s = cpn[idx]
            v90_s = v90[idx]
            t20_s = t20[idx]
            dc60_s = dc60[idx]
            ba_s = ba[idx]

            markup_pen = 0.0 if spec.get("pure_t1_cost", False) else np.maximum(ep_s - mp_s, 0.0)
            cost_ann = ((ba_s + 0.30 + markup_pen) / np.maximum(mp_s, 50.0)) / hold_yr
            cur_yld = cpn_s / (mp_s / 100.0)
            net_carry = 0.55 * yp_s + 0.45 * cur_yld - cost_ann

            dur_eff = 0.78 * np.minimum(mfp_s, 12.0)
            dy_tsy = np.where(mfp_s <= 7.0, dy5_20[mi], dy10_20[mi])
            doas = np.where(cp_s <= 0.030, dbbb_20[mi], 0.5 * dbbb_20[mi] + 0.5 * dhy_20[mi])
            mac_lag = np.clip(-dur_eff * (dy_tsy + doas) - t20_s, -0.03, 0.04)
            dcs_comp = np.clip(-dc60_s, -0.015, 0.020)

            num = net_carry + spec.get("w_alpha", 0.20) * (0.5 * mac_lag + 0.5 * dcs_comp)
            v_eff = np.minimum(np.maximum(v90_s, 0.0045), 0.018) if snapback else np.maximum(v90_s, 0.0045)
            rpow = 0.65 if snapback else spec.get("risk_pow", 1.0)
            sc = num / ((v_eff + spec.get("dur_pen", 0.0015) * mfp_s) ** rpow)

        top_n = 30
        if len(idx) > top_n:
            pi = np.argpartition(-sc, top_n)[:top_n]
            oi = pi[np.argsort(-sc[pi])]
        else:
            oi = np.argsort(-sc)
        sel = idx[oi]
        b_sub = bid_arr[s:e][sel]
        w_m = 1.25 if snapback else 1.0
        daily_picks[ed_i] = [
            (six_list[int(b_sub[k])], float(ep[sel[k]]), float(dv_ed[sel[k]]), float(ba[sel[k]]), w_m)
            for k in range(len(sel))
        ]

    return daily_picks, macro_exit_days


def window_stats(days: np.ndarray, nav: np.ndarray, lo: int, hi: int) -> dict:
    m = (days >= lo) & (days <= hi)
    if m.sum() < 10:
        return {}
    d_sub = days[m]
    nv = nav[m] / nav[m][0]
    dl = np.concatenate([[0.0], nv[1:] / nv[:-1] - 1.0])
    st = e2.perf_stats(d_sub, nv, dl)
    sh_g, rho1 = ile.geltner_sharpe(st["sharpe_m"], d_sub, nv)
    st["sharpe_geltner"] = sh_g
    st["rho1_m"] = rho1
    return st


def yearly_table(days: np.ndarray, nav: np.ndarray, y0: int, y1: int) -> dict[str, dict]:
    out = {}
    for yr in range(y0, y1 + 1):
        lo = e2.D(f"{yr}-01-01")
        hi = min(e2.D(f"{yr}-12-31"), int(days[-1]))
        m = (days >= lo) & (days <= hi)
        if m.sum() < 20:
            continue
        nv = nav[m] / nav[m][0]
        dl = np.concatenate([[0.0], nv[1:] / nv[:-1] - 1.0])
        dd = float((nv / np.maximum.accumulate(nv) - 1.0).min())
        vol_d = float(dl.std(ddof=1) * np.sqrt(365.25)) if dl.std(ddof=1) > 0 else 0.0
        ret = float(nv[-1] - 1.0)
        out[str(yr)] = {"ret": round(ret, 5), "maxdd": round(dd, 5), "vol_d": round(vol_d, 5)}
    return out


def etf_stats(ticker: str, lo: int, hi: int) -> dict | None:
    p = REPO / "corps" / "data" / "etf" / f"{ticker}.csv.gz"
    if p.exists():
        df = pd.read_csv(p)
        d = pd.to_datetime(df["date"]).values.astype("datetime64[D]").astype(np.int64)
        v = pd.to_numeric(df["adjclose"], errors="coerce").to_numpy(float)
    else:
        p2 = REPO / "data" / "etfs" / f"{ticker}.csv"
        if not p2.exists():
            return None
        df = pd.read_csv(p2)
        d = pd.to_datetime(df["Date"]).values.astype("datetime64[D]").astype(np.int64)
        v = pd.to_numeric(df["Close"], errors="coerce").to_numpy(float)
    ok = np.isfinite(v) & (d >= lo) & (d <= hi)
    d, v = d[ok], v[ok]
    if len(d) < 30:
        return None
    days = np.arange(int(d[0]), int(d[-1]) + 1)
    s = pd.Series(np.nan, index=days)
    s.loc[d] = v
    nav = s.ffill().to_numpy()
    nav = nav / nav[0]
    dl = np.concatenate([[0.0], nav[1:] / nav[:-1] - 1.0])
    st = e2.perf_stats(days, nav, dl)
    sh_g, rho1 = ile.geltner_sharpe(st["sharpe_m"], days, nav)
    st["sharpe_geltner"] = sh_g
    st["rho1_m"] = rho1
    return st


def summarize_run(res: dict) -> dict:
    rets = np.array([tr["ret"] for tr in res["trades"]], dtype=float)
    kinds: dict[str, int] = {}
    slices = []
    holds = []
    for tr in res["trades"]:
        kinds[tr["kind"]] = kinds.get(tr["kind"], 0) + 1
        slices.append(tr["n_slices"])
        holds.append(tr["xd"] - tr["ed"])
    sb = dict(res["stats_bid"])
    sm = dict(res["stats_mid"])
    return {
        "bid": sb,
        "mid": sm,
        "n_trades": int(len(rets)),
        "win_rate": round(float((rets > 0).mean()), 4) if len(rets) else 0.0,
        "mean_trade_ret": round(float(rets.mean()), 5) if len(rets) else 0.0,
        "median_trade_ret": round(float(np.median(rets)), 5) if len(rets) else 0.0,
        "p05_trade_ret": round(float(np.percentile(rets, 5)), 5) if len(rets) else 0.0,
        "mean_hold_days": round(float(np.mean(holds)), 1) if holds else 0.0,
        "mean_exit_slices": round(float(np.mean(slices)), 2) if slices else 0.0,
        "mean_exposure": round(float(res["expo"].mean()), 4),
        "mean_n_pos": round(float(res["n_open"].mean()), 2),
        "exit_kinds": kinds,
    }


def main():
    t0 = time.time()
    is_bonds_p = CACHE_DIR / "is_bonds.pkl"
    full_bonds_p = CACHE_DIR / "full_bonds.pkl"
    if not (is_bonds_p.exists() and full_bonds_p.exists()):
        print("Building OSBAP bond caches via build_corps_cache.py...", flush=True)
        import subprocess
        subprocess.run([sys.executable, str(HERE / "apex_carry" / "build_corps_cache.py")], check=True)

    with open(is_bonds_p, "rb") as f:
        is_bonds = pickle.load(f)
    with open(full_bonds_p, "rb") as f:
        full_bonds = pickle.load(f)

    assert max(int(b["day"][-1]) for b in is_bonds.values()) <= IS_HI, "IS firewall violated!"

    ev_is = build_causal_events(is_bonds, IS_LO, IS_HI, CACHE_DIR / "is_events_v2.pkl")
    ev_full = build_causal_events(full_bonds, IS_LO, OOS_HI, CACHE_DIR / "full_events_v2.pkl")

    macro_is = prepare_macro(IS_LO, IS_HI, max_source_day=IS_HI)
    macro_full = prepare_macro(IS_LO, OOS_HI, max_source_day=OOS_HI)

    results: dict = {
        "strategy": "APEX-CARRY",
        "frozen_spec": APEX_FROZEN_SPEC,
        "frozen_sim": APEX_FROZEN_SIM,
        "windows": {
            "IS": f"{ds(IS_LO)} .. {ds(IS_HI)}",
            "OOS": f"{ds(OOS_LO)} .. {ds(OOS_HI)}",
            "FULL": f"{ds(IS_LO)} .. {ds(OOS_HI)}",
        },
        "headline": {},
        "eras": {},
        "yearly_bid": {},
        "yearly_mid": {},
        "aum_capacity_oos": {},
        "ablations": {},
        "passive_etfs": {},
    }

    print("\n" + "=" * 98)
    print("1. HEADLINE PRE-REGISTERED VALIDATION: IS (2003-2015), ONE-SHOT OOS (2016-2025Q1), FULL (2003-2025Q1)")
    print("=" * 98)

    configs = [
        ("central_imp035", APEX_FROZEN_SPEC, {**APEX_FROZEN_SIM, "mode": "central", "impact": 0.35}),
        ("central_imp100_ccmq_match", APEX_FROZEN_SPEC, {**APEX_FROZEN_SIM, "mode": "central", "impact": 1.00}),
        ("stress_imp100", APEX_FROZEN_SPEC, {**APEX_FROZEN_SIM, "mode": "stress", "impact": 1.00}),
        ("pure_t1_cost_imp035", {**APEX_FROZEN_SPEC, "pure_t1_cost": True}, {**APEX_FROZEN_SIM, "mode": "central", "impact": 0.35}),
    ]

    for label, sp, sm in configs:
        # 1) Exact IS (air-gapped panel_end = IS_HI)
        picks_is, mex_is = build_daily_picks(ev_is, macro_is, IS_LO, IS_HI, sp, sm["max_hold"])
        res_is = ile.run_portfolio_sim(is_bonds, picks_is, IS_LO, IS_HI, IS_HI, mex_is, sm)

        # 2) Standalone fresh-$10M OOS (2016-01-01 .. 2025-03-31)
        picks_oos, mex_oos = build_daily_picks(ev_full, macro_full, OOS_LO, OOS_HI, sp, sm["max_hold"])
        res_oos = ile.run_portfolio_sim(full_bonds, picks_oos, OOS_LO, OOS_HI, OOS_HI, mex_oos, sm)

        # 3) Continuous 22.25-year Full run (2003-01-01 .. 2025-03-31)
        picks_full, mex_full = build_daily_picks(ev_full, macro_full, IS_LO, OOS_HI, sp, sm["max_hold"])
        res_full = ile.run_portfolio_sim(full_bonds, picks_full, IS_LO, OOS_HI, OOS_HI, mex_full, sm)

        results["headline"][label] = {
            "IS": summarize_run(res_is),
            "OOS": summarize_run(res_oos),
            "FULL": summarize_run(res_full),
            "FULL_OOS_slice_bid": window_stats(res_full["days"], res_full["nav_bid"], OOS_LO, OOS_HI),
            "FULL_OOS_slice_mid": window_stats(res_full["days"], res_full["nav_mid"], OOS_LO, OOS_HI),
        }

        for w_name, r in [("IS  ", res_is), ("OOS ", res_oos), ("FULL", res_full)]:
            sb = r["stats_bid"]
            sm_st = r["stats_mid"]
            rets = np.array([tr["ret"] for tr in r["trades"]])
            print(
                f"  {label:<26s} {w_name} | BID: CAGR {sb['cagr']*100:+6.2f}% ShM {sb['sharpe_m']:5.2f} ShG {sb['sharpe_geltner']:5.2f} DD {sb['maxdd']*100:6.2f}% "
                f"| MID: CAGR {sm_st['cagr']*100:+6.2f}% ShM {sm_st['sharpe_m']:5.2f} DD {sm_st['maxdd']*100:6.2f}% "
                f"| N={len(rets):4d} win={(rets>0).mean()*100:4.1f}% exp={r['expo'].mean()*100:4.1f}%",
                flush=True,
            )

        if label == "central_imp035":
            # Era breakdown & annual returns on primary run
            eras = [
                ("IS1_2003_2009_GFC", IS_LO, IS_MID, res_is),
                ("IS2_2010_2015_QE", IS2_LO, IS_HI, res_is),
                ("OOS1_2016_2019_LateCycle", OOS_LO, e2.D("2019-12-31"), res_oos),
                ("OOS2_2020_2021_COVID", e2.D("2020-01-01"), e2.D("2021-12-31"), res_oos),
                ("OOS3_2022_2023_RateShock", e2.D("2022-01-01"), e2.D("2023-12-31"), res_oos),
                ("OOS4_2024_2025Q1_HigherForLonger", e2.D("2024-01-01"), OOS_HI, res_oos),
            ]
            for e_name, elo, ehi, r_src in eras:
                results["eras"][e_name] = {
                    "bid": window_stats(r_src["days"], r_src["nav_bid"], elo, ehi),
                    "mid": window_stats(r_src["days"], r_src["nav_mid"], elo, ehi),
                }
            results["yearly_bid"] = {
                **yearly_table(res_is["days"], res_is["nav_bid"], 2003, 2015),
                **yearly_table(res_oos["days"], res_oos["nav_bid"], 2016, 2025),
            }
            results["yearly_mid"] = {
                **yearly_table(res_is["days"], res_is["nav_mid"], 2003, 2015),
                **yearly_table(res_oos["days"], res_oos["nav_mid"], 2016, 2025),
            }

    print("\n" + "=" * 98)
    print("2. OOS AUM CAPACITY & LIQUIDITY SCALING ($1M .. $100M, 20% Daily Volume Cap, Multi-Print Bid Exits)")
    print("=" * 98)
    picks_oos_base, mex_oos_base = build_daily_picks(ev_full, macro_full, OOS_LO, OOS_HI, APEX_FROZEN_SPEC, 365)
    for aum_m in [1, 5, 10, 25, 50, 100]:
        aum = float(aum_m) * 1_000_000.0
        min_lot = min(35_000.0, max(10_000.0, aum * 0.0035))
        max_pos = 110 if aum_m <= 10 else (160 if aum_m <= 25 else 240)
        k_slots = 50 if aum_m <= 25 else 80
        sm_c = {**APEX_FROZEN_SIM, "aum0": aum, "K": k_slots, "max_positions": max_pos, "min_lot_usd": min_lot}
        r_c = ile.run_portfolio_sim(full_bonds, picks_oos_base, OOS_LO, OOS_HI, OOS_HI, mex_oos_base, sm_c)
        results["aum_capacity_oos"][f"${aum_m}M"] = summarize_run(r_c)
        sb = r_c["stats_bid"]
        print(
            f"  AUM=${aum_m:3d}M (K={k_slots:2d}, max_pos={max_pos:3d}) | BID: CAGR {sb['cagr']*100:+6.2f}% ShM {sb['sharpe_m']:5.2f} ShG {sb['sharpe_geltner']:5.2f} "
            f"DD {sb['maxdd']*100:6.2f}% | exp={r_c['expo'].mean()*100:4.1f}% pos={r_c['n_open'].mean():5.1f} slices={results['aum_capacity_oos'][f'${aum_m}M']['mean_exit_slices']:.2f}",
            flush=True,
        )

    print("\n" + "=" * 98)
    print("3. COMPONENT ABLATIONS & RANDOM-RANK CONTROL (IS vs OOS, $10M AUM)")
    print("=" * 98)
    ablations = [
        ("A0_APEX_FROZEN", APEX_FROZEN_SPEC, APEX_FROZEN_SIM),
        ("A1_no_macro_regime_no_snapback", {**APEX_FROZEN_SPEC, "use_regime": False, "snapback": False}, APEX_FROZEN_SIM),
        ("A2_no_snapback_mode", {**APEX_FROZEN_SPEC, "snapback": False}, APEX_FROZEN_SIM),
        ("A3_no_rate_duration_guard", {**APEX_FROZEN_SPEC, "rate_mat": False}, APEX_FROZEN_SIM),
        ("A4_no_tiebreak_alpha_w0", {**APEX_FROZEN_SPEC, "w_alpha": 0.0}, APEX_FROZEN_SIM),
        ("A5_no_quote_ceiling_buf99", {**APEX_FROZEN_SPEC, "max_markup": 99.0}, APEX_FROZEN_SIM),
        ("A6_no_non_crash_filter", {**APEX_FROZEN_SPEC, "req_non_crash": False}, APEX_FROZEN_SIM),
        ("A7_unscaled_yield_rpow0", {**APEX_FROZEN_SPEC, "risk_pow": 0.0}, APEX_FROZEN_SIM),
        ("A8_random_pick_same_gates_regime", {**APEX_FROZEN_SPEC, "random_rank": True}, APEX_FROZEN_SIM),
    ]
    for ab_name, sp_a, sm_a in ablations:
        p_is, m_is = build_daily_picks(ev_is, macro_is, IS_LO, IS_HI, sp_a, sm_a["max_hold"])
        r_is = ile.run_portfolio_sim(is_bonds, p_is, IS_LO, IS_HI, IS_HI, m_is, sm_a)
        p_oo, m_oo = build_daily_picks(ev_full, macro_full, OOS_LO, OOS_HI, sp_a, sm_a["max_hold"])
        r_oo = ile.run_portfolio_sim(full_bonds, p_oo, OOS_LO, OOS_HI, OOS_HI, m_oo, sm_a)
        results["ablations"][ab_name] = {"IS": summarize_run(r_is), "OOS": summarize_run(r_oo)}
        sbi, sbo = r_is["stats_bid"], r_oo["stats_bid"]
        print(
            f"  {ab_name:<33s} | IS BID {sbi['cagr']*100:+5.2f}% ShM {sbi['sharpe_m']:4.2f} DD {sbi['maxdd']*100:6.2f}% "
            f"| OOS BID {sbo['cagr']*100:+5.2f}% ShM {sbo['sharpe_m']:4.2f} ShG {sbo['sharpe_geltner']:4.2f} DD {sbo['maxdd']*100:6.2f}%",
            flush=True,
        )

    print("\n" + "=" * 98)
    print("4. PASSIVE FIXED-INCOME ETF BENCHMARKS (Exact Same IS / OOS / FULL Windows)")
    print("=" * 98)
    for tk in ["LQD", "HYG", "AGG", "IEF", "TLT", "SHY", "VCSH", "VCIT", "JNK"]:
        s_is = etf_stats(tk, IS_LO, IS_HI)
        s_oo = etf_stats(tk, OOS_LO, OOS_HI)
        s_fu = etf_stats(tk, IS_LO, OOS_HI)
        results["passive_etfs"][tk] = {"IS": s_is, "OOS": s_oo, "FULL": s_fu}
        if s_oo:
            is_str = f"{s_is['cagr']*100:+5.2f}%/{s_is['sharpe_m']:4.2f}/DD {s_is['maxdd']*100:5.1f}%" if s_is else "   n/a             "
            print(
                f"  {tk:<6s} | IS: {is_str} | OOS: CAGR {s_oo['cagr']*100:+5.2f}% ShM {s_oo['sharpe_m']:5.2f} ShG {s_oo['sharpe_geltner']:5.2f} DD {s_oo['maxdd']*100:6.2f}%",
                flush=True,
            )

    out_json = HERE / "apex_carry_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete results JSON to {out_json} in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
