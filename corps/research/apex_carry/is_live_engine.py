"""Strictly causal, zero-foresight, live-faithful corporate bond cash-ledger simulator.

Supports:
  1. Live-faithful execution:
     - Cash ledger (`aum_0 = $10M` default), zero leverage/borrowing, idle cash earns 3M T-bill (`DGS3MO`)
     - Entry capped at `part * dvolume` (`20%` default), entry price `ep + h + impact * sqrt(q / dvol)`
     - Causal exit signal (`sig_exit_day`): min of `ed + max_hold`, causal macro risk-off trigger (`>= ed + min_hold`),
       causal maturity-roll exit (`matf[k] <= min_mat_roll` observed on `day[k] < d`),
       and optional causal spread/price target or stop (`day[k] < d`)
     - Multi-print volume-sliced exit across up to `max_exit_prints = 20` subsequent `p_px` bid prints,
       each slice capped at `part * dvolume[d_m]` and paying `h + impact * sqrt(slice_q / dvol[d_m])`,
       crediting cash on each slice's actual settlement print day `d_m`!
     - ZERO future-bid survivorship leak: if a bond has zero or insufficient future `p_px` prints before
       90d exit window / panel disappearance, remaining par settles via the exact `stale` / `gone_mat` /
       `gone_par` / `gone_low` waterfall (`central`: `min(px, 40)` if `<80`, `until_breach` coupon;
       `stress`: `0.50 * px` if `<95`, `none_if_breach` coupon). Never skips an entry due to missing future bids!
  2. Dual valuation:
     - `bid` mark-to-market (`p_px`, day-0 bid mark, liquidation NAV) + Geltner-unsmoothed monthly Sharpe
     - `mid` mark-to-market (`mid`, matching `live_sim.py`)
  3. 2-day lagged FRED macro series (`BAMLH0A0HYM2`, `BAMLC0A4CBBB`, `BAMLC0A0CM`, `VIXCLS`, `DGS2`, `DGS5`, `DGS10`).
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "corps" / "research"))
import engine2 as e2


def load_fred_series(name: str, max_day: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    p_fred = REPO / "data" / "fred" / f"{name}.csv"
    if not p_fred.exists():
        p_fred = REPO / "corps" / "data" / "etf" / f"{name}.csv"
    df = pd.read_csv(p_fred)
    c_date = df.columns[0]
    c_val = df.columns[1]
    df[c_val] = pd.to_numeric(df[c_val], errors="coerce")
    df = df.dropna(subset=[c_val])
    d = pd.to_datetime(df[c_date]).values.astype("datetime64[D]").astype(np.int32)
    v = df[c_val].to_numpy(np.float64)
    if max_day is not None:
        m = d <= max_day
        d, v = d[m], v[m]
    return d, v


def build_macro_grid(lo_day: int, hi_day: int, lag_days: int = 2, max_source_day: int | None = None) -> dict:
    """Build daily causal macro table on calendar days [lo_day, hi_day].
    Value on day `t` uses latest FRED observation from `<= t - lag_days`!
    """
    grid = np.arange(lo_day - 400, hi_day + 1, dtype=np.int32)

    def _align(name: str) -> np.ndarray:
        d, v = load_fred_series(name, max_day=max_source_day)
        # Shift observation timestamps forward by `lag_days` so observation on day `s` becomes known on `s + lag_days`
        d_avail = d + int(lag_days)
        idx = np.searchsorted(d_avail, grid, side="right") - 1
        out = np.where(idx >= 0, v[np.maximum(idx, 0)], np.nan)
        return pd.Series(out).ffill().bfill().to_numpy(np.float64)

    hy = _align("BAMLH0A0HYM2")     # pct, e.g. 5.00 = 500 bps
    bbb = _align("BAMLC0A4CBBB")    # pct, e.g. 2.00 = 200 bps
    ig = _align("BAMLC0A0CM")       # pct
    vix = _align("VIXCLS")          # index
    dgs2 = _align("DGS2")           # pct
    dgs5 = _align("DGS5")           # pct
    dgs10 = _align("DGS10")         # pct

    s_hy = pd.Series(hy)
    hy_ma20 = s_hy.rolling(20, min_periods=5).mean().to_numpy()
    hy_ma60 = s_hy.rolling(60, min_periods=10).mean().to_numpy()
    hy_ma120 = s_hy.rolling(120, min_periods=20).mean().to_numpy()
    hy_min60 = s_hy.rolling(60, min_periods=10).min().to_numpy()
    hy_max60 = s_hy.rolling(60, min_periods=10).max().to_numpy()
    hy_max120 = s_hy.rolling(120, min_periods=20).max().to_numpy()
    hy_chg20 = hy - s_hy.shift(20).bfill().to_numpy()
    hy_chg60 = hy - s_hy.shift(60).bfill().to_numpy()
    hy_ratio60 = hy / np.maximum(hy_ma60, 0.5)
    hy_ratio120 = hy / np.maximum(hy_ma120, 0.5)

    s_bbb = pd.Series(bbb)
    bbb_ma60 = s_bbb.rolling(60, min_periods=10).mean().to_numpy()
    bbb_ratio60 = bbb / np.maximum(bbb_ma60, 0.3)

    s_dgs5 = pd.Series(dgs5)
    dgs5_chg60 = dgs5 - s_dgs5.shift(60).bfill().to_numpy()
    dgs5_ma120 = s_dgs5.rolling(120, min_periods=20).mean().to_numpy()
    slope_2s10s = dgs10 - dgs2

    keep = grid >= lo_day
    days = grid[keep]
    idx_map = {int(d): i for i, d in enumerate(days)}
    return {
        "days": days,
        "idx_map": idx_map,
        "hy": hy[keep],
        "bbb": bbb[keep],
        "ig": ig[keep],
        "vix": vix[keep],
        "dgs2": dgs2[keep],
        "dgs5": dgs5[keep],
        "dgs10": dgs10[keep],
        "slope_2s10s": slope_2s10s[keep],
        "hy_ma20": hy_ma20[keep],
        "hy_ma60": hy_ma60[keep],
        "hy_ma120": hy_ma120[keep],
        "hy_min60": hy_min60[keep],
        "hy_max60": hy_max60[keep],
        "hy_max120": hy_max120[keep],
        "hy_chg20": hy_chg20[keep],
        "hy_chg60": hy_chg60[keep],
        "hy_ratio60": hy_ratio60[keep],
        "hy_ratio120": hy_ratio120[keep],
        "bbb_ratio60": bbb_ratio60[keep],
        "dgs5_chg60": dgs5_chg60[keep],
        "dgs5_ma120": dgs5_ma120[keep],
    }


def geltner_sharpe(sh_m: float, nav_days: np.ndarray, nav: np.ndarray) -> tuple[float, float]:
    """Compute lag-1 monthly autocorrelation and Geltner-unsmoothed monthly Sharpe."""
    s = pd.Series(nav, index=pd.to_datetime(nav_days, unit="D"))
    m_ret = s.resample("ME").last().pct_change().dropna().to_numpy()
    if len(m_ret) < 6:
        return sh_m, 0.0
    rho1 = float(np.corrcoef(m_ret[:-1], m_ret[1:])[0, 1])
    if not np.isfinite(rho1) or rho1 <= 0.0:
        return sh_m, float(rho1 if np.isfinite(rho1) else 0.0)
    rho1_c = min(rho1, 0.85)
    sh_g = float(sh_m * np.sqrt((1.0 - rho1_c) / (1.0 + rho1_c)))
    return sh_g, rho1


def resolve_position_lifecycle(
    b: dict,
    ed: int,
    ep_raw: float,
    ba_est: float,
    size_usd: float,
    dv_ed_m: float,
    panel_end: int,
    macro_exit_days: np.ndarray,
    cfg: dict,
) -> dict:
    """Resolve 100% causal position entry, exit trigger, multi-print exit fills, coupon stop, and daily marks.
    NEVER returns None for missing future bids!
    """
    h = float(cfg.get("h", 0.125))
    impact = float(cfg.get("impact", 1.0))
    part = float(cfg.get("max_part", 0.20))
    min_hold = int(cfg.get("min_hold", 30))
    max_hold = int(cfg.get("max_hold", 365))
    min_mat_roll = float(cfg.get("min_mat_roll", 0.0))      # e.g. 1.25 yrs -> causal roll before 1.0y cutoff
    tp_ret = cfg.get("tp_ret", None)                        # e.g. +0.08 clean gain on mid[k] (day[k]+1)
    tp_ytw_floor = cfg.get("tp_ytw_floor", None)            # e.g. exit if mid rallied OR ytw compressed below X
    tp_cs_floor = cfg.get("tp_cs_floor", None)              # e.g. exit if cs[k] < X (spread compressed)
    sl_ret = cfg.get("sl_ret", None)                        # e.g. -0.10 clean stop on mid[k] (day[k]+1)
    dflt_px = float(cfg.get("dflt_px", 40.0))
    mode = cfg.get("mode", "central")                       # 'central' or 'stress'
    max_prints = int(cfg.get("max_exit_prints", 20))
    exit_win = int(cfg.get("exit_window_days", 90))

    vol_in = max(dv_ed_m * 1e6, 1.0)
    imp_in = impact * np.sqrt(size_usd / vol_in) if impact > 0 else 0.0
    px_in = ep_raw + h + imp_in
    par = size_usd / px_in

    day = b["day"]
    mid = b["mid"]
    ppx = b["p_px"]
    dv = b["dv"]
    ytw = b["ytw"]
    cs = b["cs"]
    matf = b["matf"]

    # 1. Determine earliest causal exit signal day `sig_d` in [ed + 1, ed + max_hold]
    sig_d = ed + max_hold

    # (a) Macro exit trigger on day >= ed + min_hold (macro_exit_days is sorted)
    if len(macro_exit_days):
        mi = int(np.searchsorted(macro_exit_days, ed + min_hold, side="left"))
        if mi < len(macro_exit_days) and int(macro_exit_days[mi]) < sig_d:
            sig_d = int(macro_exit_days[mi])

    # (b) Bond-level causal exit rules evaluated strictly on prints k with ed < day[k] < sig_d - 1
    #     Decision takes effect on `day[k] + 1`!
    a_hold = int(np.searchsorted(day, ed, side="right"))
    z_lim = int(np.searchsorted(day, sig_d, side="left"))
    if z_lim > a_hold and (min_mat_roll > 0 or tp_ret is not None or tp_ytw_floor is not None or tp_cs_floor is not None or sl_ret is not None):
        d_sub = day[a_hold:z_lim]
        m_sub = mid[a_hold:z_lim]
        y_sub = ytw[a_hold:z_lim] / 100.0
        c_sub = cs[a_hold:z_lim]
        mf_sub = matf[a_hold:z_lim]

        trig = np.zeros(len(d_sub), dtype=bool)
        if min_mat_roll > 0:
            trig |= (d_sub + 1 >= ed + 15) & np.isfinite(mf_sub) & (mf_sub <= min_mat_roll)
        if tp_ret is not None:
            trig |= (d_sub + 1 >= ed + min_hold) & np.isfinite(m_sub) & ((m_sub - ep_raw) / ep_raw >= float(tp_ret))
        if tp_ytw_floor is not None:
            trig |= (d_sub + 1 >= ed + min_hold) & np.isfinite(y_sub) & (y_sub <= float(tp_ytw_floor))
        if tp_cs_floor is not None:
            trig |= (d_sub + 1 >= ed + min_hold) & np.isfinite(c_sub) & (c_sub <= float(tp_cs_floor))
        if sl_ret is not None:
            trig |= (d_sub + 1 >= ed + 10) & np.isfinite(m_sub) & ((m_sub - ep_raw) / ep_raw <= float(sl_ret))

        if trig.any():
            k_first = int(np.flatnonzero(trig)[0])
            cand_sig = int(d_sub[k_first]) + 1
            if cand_sig < sig_d:
                sig_d = cand_sig

    # 2. Execute multi-print volume-sliced exit on actual `p_px` prints in [sig_d, sig_d + exit_win]
    #    Each slice settles on its actual print day `d_m`!
    a_ex = int(np.searchsorted(day, sig_d, side="left"))
    z_ex = int(np.searchsorted(day, sig_d + exit_win, side="right"))

    rem_par = par
    slices = []  # list of (settle_day, par_sold, clean_px_net, kind)

    if z_ex > a_ex:
        for k in range(a_ex, z_ex):
            if len(slices) >= max_prints or rem_par <= 1e-9:
                break
            pk = float(ppx[k])
            if not np.isfinite(pk) or pk <= 0.0:
                continue
            dvk = float(dv[k]) if np.isfinite(dv[k]) else 0.0
            if part < 9.0:
                if dvk <= 0.0:
                    continue
                cap_usd = part * dvk * 1e6
                rem_est_usd = rem_par * pk
                fill_usd = min(rem_est_usd, cap_usd)
                if fill_usd < 1000.0 and rem_est_usd >= 1000.0:
                    continue
                par_k = min(rem_par, fill_usd / pk)
                imp_out = impact * np.sqrt((par_k * pk) / (dvk * 1e6)) if impact > 0 else 0.0
            else:
                # Uncapped single-print mode (matching live_sim when impact=0, max_part=999)
                par_k = rem_par
                imp_out = 0.0
            px_net = max(pk - h - imp_out, 0.01)
            slices.append((int(day[k]), par_k, px_net, "print"))
            rem_par -= par_k

    # 3. Zero-foresight fallback if any par remains unsold after exit window / panel disappearance
    if rem_par > 1e-9:
        last_d = int(day[-1])
        # Determine last observed price on or before `sig_d + exit_win` (never peeking beyond!)
        upto = int(np.searchsorted(day, sig_d + exit_win, side="right")) - 1
        upto = max(upto, 0)
        # Prefer last finite p_px <= upto, else last finite mid - ba_est/2
        p_upto = ppx[:upto + 1]
        fin_p = np.flatnonzero(np.isfinite(p_upto) & (p_upto > 0))
        m_upto = mid[:upto + 1]
        fin_m = np.flatnonzero(np.isfinite(m_upto) & (m_upto > 0))

        last_mid_obs = float(m_upto[fin_m[-1]]) if len(fin_m) else ep_raw
        last_bid_obs = float(p_upto[fin_p[-1]]) if len(fin_p) else max(last_mid_obs - 0.5 * ba_est, 0.01)

        if last_d >= sig_d or last_d >= panel_end - 5:
            # Bond is still in panel (`stale` / thin bid print window)
            settle_d = min(sig_d + exit_win, max(sig_d, int(day[upto])))
            px_fb = max(last_bid_obs - h - (0.25 if impact > 0 else 0.0), 0.01)
            fb_kind = "stale"
        else:
            # Bond disappeared from OSBAP before `sig_d`!
            # FIX (2026-12 review): settle at disappearance + `gone_lag` days, not at
            # `sig_d`. The old code credited coupon (and carried a flat mark) from the
            # bond's last print all the way to `sig_d` (~7 months on average), even
            # though a called / tendered / withdrawn bond stops paying. Cash then
            # earns T-bills like any other proceeds.
            settle_d = min(sig_d, last_d + int(cfg.get("gone_lag", 30)))
            lmat = float(b["last_mat"])
            if lmat <= 1.1:
                px_fb = max(last_bid_obs - h, 0.01)
                fb_kind = "gone_mat"
            elif last_mid_obs >= 95.0:
                px_fb = max(last_bid_obs - h, 0.01)
                fb_kind = "gone_par"
            else:
                fb_kind = "gone_low"
                if mode == "stress":
                    px_fb = max(last_mid_obs * 0.50 - h, 0.01)
                else:
                    raw_c = min(last_mid_obs, 40.0) if last_mid_obs < 80.0 else last_mid_obs
                    px_fb = max(raw_c - h, 0.01)

        slices.append((int(max(settle_d, ed + 1)), rem_par, px_fb, fb_kind))
        rem_par = 0.0

    final_xd = max(s[0] for s in slices)

    # 4. Default-aware coupon breach check on (ed, final_xd]
    z_c = int(np.searchsorted(day, final_xd, side="right"))
    m_hold = mid[a_hold:z_c]
    d_hold = day[a_hold:z_c]
    bad = np.flatnonzero(np.isfinite(m_hold) & (m_hold < dflt_px))
    if len(bad):
        bday = int(d_hold[bad[0]])
        cstop = ed if mode == "stress" else bday
    else:
        cstop = 10**9

    cpn = float(b["cpn_true"])

    # Compute exact cash inflows per settlement day: par_k * (px_net_k + accrued_cpn_k)
    cash_events = []
    tot_proceeds = 0.0
    for sd, pk_par, px_net, kind in slices:
        acc_k = cpn / 365.0 * min(max(cstop - ed, 0), max(sd - ed, 0))
        inflow = pk_par * (px_net + acc_k)
        cash_events.append((sd, pk_par, inflow, kind))
        tot_proceeds += inflow

    # 5. Daily valuation path from `ed` to `final_xd` for remaining open par!
    n_span = final_xd - ed + 1
    rem_par_daily = np.full(n_span, par, dtype=np.float64)
    for sd, pk_par, _, _ in cash_events:
        idx_sd = sd - ed
        if 0 <= idx_sd < n_span:
            rem_par_daily[idx_sd:] -= pk_par
    rem_par_daily = np.maximum(rem_par_daily, 0.0)

    # Mid marks and Bid marks on [ed, final_xd]
    mid_marks = np.full(n_span, np.nan)
    bid_marks = np.full(n_span, np.nan)
    mid_marks[0] = ep_raw
    bid_marks[0] = max(ep_raw - max(ba_est, 0.25), 0.01)  # immediate day-0 bid mark!

    dd = day[a_hold:z_c]
    mm = mid[a_hold:z_c]
    pp = ppx[a_hold:z_c]
    in_rng = (dd >= ed) & (dd <= final_xd)
    dd_r = (dd[in_rng] - ed).astype(int)
    mm_r = mm[in_rng]
    pp_r = pp[in_rng]

    ok_m = np.isfinite(mm_r)
    mid_marks[dd_r[ok_m]] = mm_r[ok_m]
    ok_p = np.isfinite(pp_r) & (pp_r > 0)
    bid_marks[dd_r[ok_p]] = pp_r[ok_p]
    # Where a day has mid print but no bid print, estimate bid as mid - 0.5*ba_est only if bid hasn't printed same day
    only_m = ok_m & ~ok_p
    bid_marks[dd_r[only_m]] = np.maximum(mm_r[only_m] - 0.5 * max(ba_est, 0.25), 0.01)

    mid_marks = pd.Series(mid_marks).ffill().to_numpy(np.float64)
    bid_marks = pd.Series(bid_marks).ffill().to_numpy(np.float64)

    acc_vec = cpn / 365.0 * np.minimum(np.arange(n_span), max(cstop - ed, 0))
    val_mid = rem_par_daily * (mid_marks + acc_vec)
    val_bid = rem_par_daily * (bid_marks + acc_vec)

    dom_kind = slices[-1][3]
    return {
        "ed": ed,
        "xd": final_xd,
        "sig_d": sig_d,
        "size_usd": size_usd,
        "proceeds_usd": tot_proceeds,
        "ret": tot_proceeds / size_usd - 1.0,
        "n_slices": len(slices),
        "kind": dom_kind,
        "cash_events": cash_events,
        "val_mid": val_mid,
        "val_bid": val_bid,
    }


def run_portfolio_sim(
    bonds: dict,
    daily_picks: dict[int, list[tuple[str, float, float, float, float]]],
    lo_day: int,
    hi_day: int,
    panel_end: int,
    macro_exit_days: np.ndarray,
    cfg: dict,
) -> dict:
    """Run cash-ledger simulation over `[lo_day, hi_day]`.
    `daily_picks[ed]` = ordered list of `(six, ep_raw, dv_ed_m, ba_est, weight_mult)`.
    """
    aum0 = float(cfg.get("aum0", 10_000_000.0))
    K = int(cfg.get("K", 50))
    max_positions = int(cfg.get("max_positions", max(K * 2, 100)))
    max_part = float(cfg.get("max_part", 0.20))
    min_lot_usd = float(cfg.get("min_lot_usd", 25_000.0))
    max_iss_pos = int(cfg.get("max_iss_pos", 1))
    reentry_cool = int(cfg.get("reentry_cool", 30))
    max_slot_mult = float(cfg.get("max_slot_mult", 1.5))

    days = np.arange(lo_day, hi_day + 1, dtype=np.int32)
    n_days = len(days)
    rf = e2.load_rf(days) / 365.0

    cash = aum0
    nav_mid_prev = aum0
    nav_mid = np.zeros(n_days, dtype=np.float64)
    nav_bid = np.zeros(n_days, dtype=np.float64)
    n_open = np.zeros(n_days, dtype=np.int32)
    expo = np.zeros(n_days, dtype=np.float64)

    # Scheduled cash inflows by day index
    inflow_by_day: dict[int, float] = {}
    open_pos = []  # list of pos dicts with ed <= t < xd
    iss_unlock: dict[str, list[int]] = {}
    bond_cool: dict[str, int] = {}
    trades = []
    skipped_cap = 0
    skipped_cash = 0

    for ti, t in enumerate(days):
        t_int = int(t)
        cash *= (1.0 + rf[ti])

        # Credit any slice settlements occurring on day `t` BEFORE new entries
        if t_int in inflow_by_day:
            cash += inflow_by_day.pop(t_int)

        # Prune fully closed positions (`xd <= t`)
        if open_pos:
            open_pos = [p for p in open_pos if p["xd"] > t_int]

        # Attempt new entries if cash and position slots available
        cands_t = daily_picks.get(t_int)
        if cands_t and len(open_pos) < max_positions and cash >= min_lot_usd:
            for six, ep_raw, dv_ed_m, ba_est, w_mult in cands_t:
                if len(open_pos) >= max_positions or cash < min_lot_usd:
                    break
                if t_int < bond_cool.get(six, -10**9):
                    continue
                iss = six[:6]
                act_iss = [u for u in iss_unlock.get(iss, []) if u > t_int]
                iss_unlock[iss] = act_iss
                if len(act_iss) >= max_iss_pos:
                    continue

                slot_base = nav_mid_prev / K
                target_usd = slot_base * float(np.clip(w_mult, 0.5, max_slot_mult))
                if max_part < 9.0:
                    if dv_ed_m <= 0.0:
                        skipped_cap += 1
                        continue
                    cap_usd = max_part * dv_ed_m * 1e6
                    size_usd = min(target_usd, cash, cap_usd)
                    if size_usd < min_lot_usd:
                        if cap_usd < min_lot_usd:
                            skipped_cap += 1
                        else:
                            skipped_cash += 1
                        continue
                else:
                    size_usd = min(target_usd, cash)
                    if size_usd < min_lot_usd:
                        skipped_cash += 1
                        continue

                pos = resolve_position_lifecycle(
                    bonds[six], t_int, ep_raw, ba_est, size_usd, dv_ed_m,
                    panel_end, macro_exit_days, cfg,
                )
                pos["six"] = six
                cash -= size_usd
                for sd, _, inflow, _ in pos["cash_events"]:
                    inflow_by_day[sd] = inflow_by_day.get(sd, 0.0) + inflow

                open_pos.append(pos)
                trades.append(pos)
                act_iss.append(pos["xd"])
                iss_unlock[iss] = act_iss
                bond_cool[six] = pos["xd"] + reentry_cool

        # Mark open positions
        vm = cash
        vb = cash
        for p in open_pos:
            off = t_int - p["ed"]
            vm += p["val_mid"][off]
            vb += p["val_bid"][off]

        nav_mid[ti] = vm
        nav_bid[ti] = vb
        nav_mid_prev = vm
        n_open[ti] = len(open_pos)
        expo[ti] = (vm - cash) / vm if vm > 0 else 0.0

    nm = nav_mid / aum0
    nb = nav_bid / aum0
    dm = np.concatenate([[0.0], nm[1:] / nm[:-1] - 1.0])
    db = np.concatenate([[0.0], nb[1:] / nb[:-1] - 1.0])
    st_mid = e2.perf_stats(days, nm, dm)
    st_bid = e2.perf_stats(days, nb, db)
    sh_gelt_bid, rho1_bid = geltner_sharpe(st_bid["sharpe_m"], days, nb)
    sh_gelt_mid, rho1_mid = geltner_sharpe(st_mid["sharpe_m"], days, nm)

    return {
        "days": days,
        "nav_mid": nm,
        "nav_bid": nb,
        "daily_mid": dm,
        "daily_bid": db,
        "n_open": n_open,
        "expo": expo,
        "trades": trades,
        "skipped_cap": skipped_cap,
        "skipped_cash": skipped_cash,
        "stats_mid": {**st_mid, "sharpe_geltner": sh_gelt_mid, "rho1_m": rho1_mid},
        "stats_bid": {**st_bid, "sharpe_geltner": sh_gelt_bid, "rho1_m": rho1_bid},
    }
