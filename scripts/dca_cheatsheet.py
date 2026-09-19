"""Builds every number on the QQQ DCA cheat sheet (docs/cheatsheet.html).

Extends scripts/dca_qqq_projection.py with four things the original card
could not answer:

  1. ANY contribution amount.  The engine is exactly linear in contribution
     size (wealth = C * sum(end/g_at)), so one simulation per (horizon,
     scenario) is rescaled arithmetically.  This is exact, not an approximation.
  2. WORST CASE: drawdown and recovery, measured three ways -
       - every real QQQ drawdown >= 15% since 1999,
       - every real S&P 500 bear market >= 20% since 1928,
       - the simulated distribution of the deepest ACCOUNT drawdown and the
         longest underwater stretch across 20,000 bootstrap paths.
     Recovery is reported for a lump-sum holder AND for a contributor who
     kept buying, because they are very different numbers.
  3. LUMP SUM vs DCA, compared two fair ways (same total dollars; and
     lump-then-stop vs lump-then-keep-going).
  4. "WILL IT CONTINUE": 98 years of S&P 500 - every major crash, its
     recovery time, and every rolling 10/15/20/25/30-year window, scored for
     a lump-sum holder and for a contributor.

Method is inherited unchanged from dca_qqq_projection.py so the two agree:
stationary block bootstrap of QQQ's own daily total returns, 21-day blocks,
20,000 paths, contributions every 10 trading days, base case = history minus
2 pp/yr, inflation 2.5%/yr.

Run:  python3 scripts/dca_cheatsheet.py
Writes: docs/cheatsheet_data.json
"""
import csv, json, math, os, datetime as dt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- inherited constants (must match dca_qqq_projection.py) ----
BASE_CONTRIB = 1500.0
PER_YEAR     = 26
DAYS_PER_C   = 10
NSIM         = 20000
BLOCK        = 21
INFL         = 0.025
SEED         = 20260809
HORIZONS     = [5, 10, 15, 20, 25, 30]
SCEN = {"hist": 0.00, "base": -0.02, "sober": -0.04}

# contribution amounts offered on the sheet (per 2 weeks)
AMOUNTS = [100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 5000]


# ----------------------------------------------------------------- data
def load_close(path, datecol="Date", valcols=("Adj Close", "Close")):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            v = None
            for c in valcols:
                if r.get(c):
                    v = r[c]
                    break
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            rows.append((r[datecol], v))
    rows.sort()
    dates = np.array([dt.date.fromisoformat(d[:10]) for d, _ in rows])
    px = np.array([v for _, v in rows], dtype=float)
    return dates, px


qqq_dates, qqq_px = load_close(f"{ROOT}/data/etfs/QQQ.csv")
spx_dates, spx_px = load_close(f"{ROOT}/data/etfs_extended/GSPC_long.csv", valcols=("Close",))

ret = qqq_px[1:] / qqq_px[:-1] - 1
ret = ret[np.isfinite(ret)].astype(np.float32)
YRS_HIST = (len(qqq_px) - 1) / 252.0
CAGR_HIST = (qqq_px[-1] / qqq_px[0]) ** (1 / YRS_HIST) - 1
VOL_HIST = float(ret.std()) * math.sqrt(252)


# ----------------------------------------------------- bootstrap engine
def growth_at_contribs(years, drift_adj, rng, chunk_days=1000):
    """Growth of $1 from t=0 to each contribution date, plus to the end.

    Returns (g_at, g_end):
      g_at : (NSIM, n_contrib) float32 - matches growth[:, ::DAYS_PER_C]
             in dca_qqq_projection.py
      g_end: (NSIM,) float32          - matches growth[:, -1]
    Built in day-chunks so 30-year runs never hold a full daily matrix.
    """
    n_contrib = years * PER_YEAR
    n_days = n_contrib * DAYS_PER_C
    daily_adj = np.float32((1 + drift_adj) ** (1 / 252.0) - 1 if drift_adj else 0.0)
    n_blocks = int(np.ceil(n_days / BLOCK))
    starts = rng.integers(0, len(ret) - BLOCK, size=(NSIM, n_blocks))
    offs = np.arange(BLOCK)
    idx = (starts[:, :, None] + offs[None, None, :]).reshape(NSIM, -1)[:, :n_days]

    g_at = np.empty((NSIM, n_contrib), dtype=np.float32)
    running = np.ones(NSIM, dtype=np.float32)
    done = 0
    while done < n_days:
        take = min(chunk_days, n_days - done)
        R = ret[idx[:, done:done + take]] + daily_adj
        gc = np.cumprod(1.0 + R, axis=1, dtype=np.float32)
        gc *= running[:, None]
        sel = np.arange(done, done + take)
        mask = (sel % DAYS_PER_C) == 0
        if mask.any():
            g_at[:, sel[mask] // DAYS_PER_C] = gc[:, mask]
        running = gc[:, -1].copy()
        done += take
        del R, gc
    return g_at, running


def path_stats(g_at, g_end, contrib=1.0):
    """Everything the sheet needs, from g_at alone.

    Account value just after contribution j is
        V_j = C * g_at[j] * cumsum(1/g_at)[..j]
    because each earlier contribution i has grown by g_at[j]/g_at[i].
    """
    inv = (1.0 / g_at).cumsum(axis=1)
    V = g_at * inv * contrib                      # (NSIM, n_contrib)
    put_in = contrib * np.arange(1, g_at.shape[1] + 1, dtype=np.float32)
    terminal = contrib * (g_end[:, None] / g_at).sum(axis=1)

    peak = np.maximum.accumulate(V, axis=1)
    dd = V / peak - 1.0
    max_dd = dd.min(axis=1)                        # deepest ACCOUNT drawdown
    under = (V < put_in[None, :])                  # below money contributed
    warm = PER_YEAR                                # ignore year 1: on day one
    under[:, :warm] = False                        # a new account is a coin flip
    # longest consecutive underwater run, in contribution steps
    longest = np.zeros(V.shape[0], dtype=np.int32)
    cur = np.zeros(V.shape[0], dtype=np.int32)
    for j in range(under.shape[1]):
        cur = np.where(under[:, j], cur + 1, 0)
        longest = np.maximum(longest, cur)
    return dict(terminal=terminal, max_dd=max_dd,
                longest_under=longest, under_any=under.any(axis=1),
                under_by_step=under.mean(axis=0))


def pct(a, q):
    return [float(x) for x in np.percentile(a, q)]


# ------------------------------------------------- 1. projection tables
print(f"QQQ history {qqq_dates[0]} -> {qqq_dates[-1]}  ({YRS_HIST:.1f}y)  "
      f"CAGR {CAGR_HIST:.2%}  vol {VOL_HIST:.1%}")
print(f"S&P 500 history {spx_dates[0]} -> {spx_dates[-1]}  "
      f"({(len(spx_px)-1)/252:.0f}y)\n")

OUT = {
    "meta": {
        "generated": dt.date.today().isoformat(),
        "qqq_start": str(qqq_dates[0]), "qqq_end": str(qqq_dates[-1]),
        "qqq_cagr": round(float(CAGR_HIST), 4), "qqq_vol": round(VOL_HIST, 4),
        "spx_start": str(spx_dates[0]), "spx_end": str(spx_dates[-1]),
        "nsim": NSIM, "block": BLOCK, "per_year": PER_YEAR,
        "infl": INFL, "base_haircut": -0.02, "amounts": AMOUNTS,
        "horizons": HORIZONS,
    },
    "proj": {}, "risk": {}, "lump": {}, "history": {},
}

rng = np.random.default_rng(SEED)
STATS = {}
for scen, adj in SCEN.items():
    OUT["proj"][scen] = {}
    OUT["risk"][scen] = {}
    for y in HORIZONS:
        g_at, g_end = growth_at_contribs(y, adj, rng)
        s = path_stats(g_at, g_end, contrib=1.0)     # per $1 per 2 weeks
        STATS[(scen, y)] = s
        t = s["terminal"]
        p = pct(t, [5, 10, 25, 50, 75, 90, 95])
        put_in = float(y * PER_YEAR)
        OUT["proj"][scen][y] = {
            "put_in_per1": put_in,
            "p5": p[0], "p10": p[1], "p25": p[2], "med": p[3],
            "p75": p[4], "p90": p[5], "p95": p[6],
            "real_med": p[3] / (1 + INFL) ** y,
            "real_p25": p[2] / (1 + INFL) ** y,
            "p_loss": float((t < put_in).mean()),
            "p_below_infl": float((t < put_in * (1 + INFL) ** (y / 2)).mean()),
            "mult_med": p[3] / put_in,
        }
        OUT["risk"][scen][y] = {
            "dd_med": float(np.median(s["max_dd"])),
            "dd_p25": float(np.percentile(s["max_dd"], 75)),   # milder quartile
            "dd_p75": float(np.percentile(s["max_dd"], 25)),   # worse quartile
            "dd_p95": float(np.percentile(s["max_dd"], 5)),    # 1-in-20 worst
            "under_after_y1": float(s["under_any"].mean()),
            "under_longest_med_months": float(np.median(s["longest_under"])) * 12 / PER_YEAR,
            "under_longest_p90_months": float(np.percentile(s["longest_under"], 90)) * 12 / PER_YEAR,
            "under_by_year": [float(s["under_by_step"][min(k * PER_YEAR - 1, len(s["under_by_step"]) - 1)])
                              for k in range(1, y + 1)],
        }
        del g_at, g_end
    print(f"  scenario {scen:<6} done")

# sanity: reproduce the published card (base case, $1,500)
card = {5: 247855, 10: 641741, 15: 1263880, 20: 2225468, 25: 3689713, 30: 5979102}
print("\nreproduction check vs published card (base case, $1,500/2wk):")
for y, v in card.items():
    got = OUT["proj"]["base"][y]["med"] * BASE_CONTRIB
    print(f"  {y:>2}y  card {v:>11,.0f}   rebuilt {got:>11,.0f}   "
          f"{(got/v-1)*100:+5.1f}%")


# --------------------------------------------------- 2. lump sum vs DCA
# Experiment A - SAME TOTAL DOLLARS. $1 total, either all at t=0 or spread
# evenly across the horizon. This is the textbook comparison.
# Experiment B - the reader's question: put in a lump and never invest again,
# vs. put in nothing up front and contribute steadily.
rngL = np.random.default_rng(SEED + 7)
OUT["lump"] = {}
for y in HORIZONS:
    g_at, g_end = growth_at_contribs(y, -0.02, rngL)
    n = g_at.shape[1]
    # same total dollars = 1.0
    w_dca = (1.0 / n) * (g_end[:, None] / g_at).sum(axis=1)
    w_lump = g_end / g_at[:, 0]            # all in at the first contribution date
    OUT["lump"][y] = {
        "dca": {"p5": pct(w_dca, [5])[0], "p25": pct(w_dca, [25])[0],
                "med": pct(w_dca, [50])[0], "p75": pct(w_dca, [75])[0],
                "p95": pct(w_dca, [95])[0],
                "p_loss": float((w_dca < 1).mean())},
        "lump": {"p5": pct(w_lump, [5])[0], "p25": pct(w_lump, [25])[0],
                 "med": pct(w_lump, [50])[0], "p75": pct(w_lump, [75])[0],
                 "p95": pct(w_lump, [95])[0],
                 "p_loss": float((w_lump < 1).mean())},
        "p_lump_wins": float((w_lump > w_dca).mean()),
        "spread_dca": pct(w_dca, [95])[0] / pct(w_dca, [5])[0],
        "spread_lump": pct(w_lump, [95])[0] / pct(w_lump, [5])[0],
    }
    del g_at, g_end
print("\nlump-vs-DCA (same dollars) done")


# --- Experiment B: "invest once and never again" vs "keep contributing" ---
# Three people, base case. A: one lump of LUMP0 today, never again.
# B: nothing up front, CONTRIB every 2 weeks.  C: both.
LUMP0 = 39000.0            # one year's worth of the headline plan
rngB = np.random.default_rng(SEED + 11)
OUT["lump_b"] = {"lump0": LUMP0, "contrib": BASE_CONTRIB, "by_year": {}}
for y in HORIZONS:
    g_at, g_end = growth_at_contribs(y, -0.02, rngB)
    per1 = (g_end[:, None] / g_at).sum(axis=1)          # DCA terminal per $1/2wk
    mult = g_end / g_at[:, 0]                           # lump multiple
    A = LUMP0 * mult
    B = BASE_CONTRIB * per1
    C = A + B
    def cell(w, paid):
        q = np.percentile(w, [5, 25, 50, 75, 95])
        return {"p5": float(q[0]), "p25": float(q[1]), "med": float(q[2]),
                "p75": float(q[3]), "p95": float(q[4]), "paid": paid,
                "p_loss": float((w < paid).mean()),
                "floor_per_dollar": float(q[0]) / paid}
    OUT["lump_b"]["by_year"][y] = {
        "A_lump_only": cell(A, LUMP0),
        "B_dca_only": cell(B, BASE_CONTRIB * PER_YEAR * y),
        "C_both": cell(C, LUMP0 + BASE_CONTRIB * PER_YEAR * y),
        "p_B_beats_A": float((B > A).mean()),
        "per_dollar_A": float(np.median(A)) / LUMP0,
        "per_dollar_B": float(np.median(B)) / (BASE_CONTRIB * PER_YEAR * y),
    }
    del g_at, g_end
# how long before the steady contributor's median passes the one-off lump?
rngX = np.random.default_rng(SEED + 13)
cross = []
for y in range(1, 9):
    g_at, g_end = growth_at_contribs(y, -0.02, rngX)
    A = LUMP0 * np.median(g_end / g_at[:, 0])
    B = BASE_CONTRIB * np.median((g_end[:, None] / g_at).sum(axis=1))
    cross.append({"y": y, "A": float(A), "B": float(B)})
    del g_at, g_end
OUT["lump_b"]["crossover"] = cross
OUT["lump_b"]["crossover_year"] = next((c["y"] for c in cross if c["B"] > c["A"]), None)
print("lump-vs-DCA (invest once vs keep going) done; contributor overtakes "
      f"the one-off ${LUMP0:,.0f} in year {OUT['lump_b']['crossover_year']}")


# --- Entry-date luck: what DCA actually buys, measured on real history ---
# For every possible start date in QQQ's life with a full 10y ahead:
#   LUMP  = the whole sum in on day one
#   DCA12 = the same sum spread over the first 12 months, then held
#   DCA   = the same sum spread evenly across all 10 years
# The spread of outcomes ACROSS START DATES is the entry-date luck.
def entry_luck(dates, px, years=10):
    n = int(years * 252)
    L, D12, DF = [], [], []
    for st in range(0, len(px) - n, 21):
        seg = px[st:st + n + 1]
        L.append(seg[-1] / seg[0])
        p12 = seg[:min(252, len(seg)):DAYS_PER_C]
        D12.append((np.sum(1.0 / p12) / len(p12)) * seg[-1])
        pf = seg[::DAYS_PER_C]
        DF.append((np.sum(1.0 / pf) / len(pf)) * seg[-1])
    return np.array(L), np.array(D12), np.array(DF)

OUT["entry_luck"] = {}
for name, dd, pp in (("qqq", qqq_dates, qqq_px), ("spx", spx_dates, spx_px)):
    L, D12, DF = entry_luck(dd, pp, 10)
    OUT["entry_luck"][name] = {
        "n_starts": len(L),
        "lump": {"worst": float(L.min()), "med": float(np.median(L)),
                 "best": float(L.max()), "p_loss": float((L < 1).mean()),
                 "spread": float(L.max() / L.min())},
        "dca12": {"worst": float(D12.min()), "med": float(np.median(D12)),
                  "best": float(D12.max()), "p_loss": float((D12 < 1).mean()),
                  "spread": float(D12.max() / D12.min())},
        "dca_full": {"worst": float(DF.min()), "med": float(np.median(DF)),
                     "best": float(DF.max()), "p_loss": float((DF < 1).mean()),
                     "spread": float(DF.max() / DF.min())},
    }
    print(f"  entry-date luck {name}: {len(L)} start dates, 10y ahead - "
          f"lump worst {L.min():.2f}x best {L.max():.2f}x (spread {L.max()/L.min():.1f}x)  |  "
          f"spread-over-10y worst {DF.min():.2f}x best {DF.max():.2f}x (spread {DF.max()/DF.min():.1f}x)")



# ------------------------------------------- 3. real drawdowns / recovery
def drawdowns(dates, px, min_depth):
    """Every peak-to-trough decline >= min_depth, with recovery time."""
    out, peak, peak_i = [], px[0], 0
    i = 1
    n = len(px)
    while i < n:
        if px[i] >= peak:
            peak, peak_i = px[i], i
            i += 1
            continue
        # find the trough of this decline (until price regains the peak)
        j = i
        trough, trough_i = px[i], i
        while j < n and px[j] < peak:
            if px[j] < trough:
                trough, trough_i = px[j], j
            j += 1
        depth = trough / peak - 1
        if depth <= -min_depth:
            recovered = j < n
            out.append({
                "peak": str(dates[peak_i]), "trough": str(dates[trough_i]),
                "depth": round(float(depth), 4),
                "to_trough_m": round((dates[trough_i] - dates[peak_i]).days / 30.44, 1),
                "recovered": str(dates[j]) if recovered else None,
                "recover_m": round((dates[j] - dates[trough_i]).days / 30.44, 1) if recovered else None,
                "total_m": round((dates[j] - dates[peak_i]).days / 30.44, 1) if recovered else None,
                "peak_i": peak_i, "trough_i": trough_i, "end_i": j if recovered else n - 1,
            })
        if j >= n:
            break
        peak, peak_i = px[j], j
        i = j + 1
    return out


def contributor_breakeven(px, start_i, step=DAYS_PER_C, settle_years=20):
    """Someone who starts contributing at the PEAK and never stops.

    Returns (first, final):
      first - months until the account is first worth more than the money
              paid in.  A sharp bounce can produce a flatteringly small
              number here, which is why `final` exists.
      final - months until the account is above contributions and STAYS
              above for the rest of a 20-year window.  This is the
              honest "you were definitively past it by" number.
    """
    idx = np.arange(start_i, len(px), step)
    if len(idx) < 3:
        return None, None
    p = px[idx]
    shares = np.cumsum(1.0 / p)
    value = shares * p
    paid = np.arange(1, len(p) + 1, dtype=float)
    under = value < paid
    under[0] = False                      # day one is not a drawdown
    hit = np.where(~under)[0]
    hit = hit[hit > 0]
    first = round(float(hit[0]) * 12.0 / PER_YEAR, 1) if len(hit) else None

    win = min(len(p), int(settle_years * PER_YEAR))
    u = under[:win]
    last = np.where(u)[0]
    if len(last) == 0:
        final = first
    elif last[-1] >= win - 1:
        final = None                       # still underwater at window end
    else:
        final = round(float(last[-1] + 1) * 12.0 / PER_YEAR, 1)
    return first, final


qqq_dd = drawdowns(qqq_dates, qqq_px, 0.15)
spx_dd = drawdowns(spx_dates, spx_px, 0.20)
for d in qqq_dd:
    d["contrib_be_m"], d["contrib_final_m"] = contributor_breakeven(qqq_px, d["peak_i"])
for d in spx_dd:
    d["contrib_be_m"], d["contrib_final_m"] = contributor_breakeven(spx_px, d["peak_i"])
OUT["history"]["qqq_dd"] = qqq_dd
OUT["history"]["spx_dd"] = spx_dd
print(f"\nQQQ drawdowns >=15%: {len(qqq_dd)}   S&P bears >=20%: {len(spx_dd)}")


# ------------------------------------ 4. rolling windows, 98 years of S&P
def rolling_windows(dates, px, years, step=DAYS_PER_C):
    """For every possible start date, the lump-sum multiple and the
    contributor's multiple over `years`. Contributor buys every `step` days."""
    n_days = int(years * 252)
    lump, dca, starts = [], [], []
    for s in range(0, len(px) - n_days, 21):          # monthly start grid
        seg = px[s:s + n_days + 1]
        lump.append(seg[-1] / seg[0])
        p = seg[::step]
        shares = np.cumsum(1.0 / p)
        dca.append(shares[-1] * seg[-1] / len(p))
        starts.append(str(dates[s]))
    return np.array(lump), np.array(dca), starts


OUT["history"]["rolling"] = {}
for y in [10, 15, 20, 25, 30]:
    lump, dca, starts = rolling_windows(spx_dates, spx_px, y)
    wi = int(np.argmin(dca))
    OUT["history"]["rolling"][y] = {
        "n": len(lump),
        "lump_pos": float((lump > 1).mean()),
        "lump_med_cagr": float(np.median(lump) ** (1 / y) - 1),
        "lump_worst": float(lump.min()),
        "dca_pos": float((dca > 1).mean()),
        "dca_med": float(np.median(dca)),
        "dca_worst": float(dca.min()),
        "dca_worst_start": starts[wi],
        "dca_p5": float(np.percentile(dca, 5)),
    }
    print(f"  S&P rolling {y:>2}y: {len(lump):>4} windows  "
          f"lump positive {(lump>1).mean():6.1%}   "
          f"DCA above contributions {(dca>1).mean():6.1%}   "
          f"worst DCA {dca.min():.2f}x ({starts[wi]})")

# the same, on QQQ's own life
OUT["history"]["rolling_qqq"] = {}
for y in [10, 15, 20]:
    lump, dca, starts = rolling_windows(qqq_dates, qqq_px, y)
    if len(lump) == 0:
        continue
    OUT["history"]["rolling_qqq"][y] = {
        "n": len(lump), "lump_pos": float((lump > 1).mean()),
        "dca_pos": float((dca > 1).mean()),
        "dca_worst": float(dca.min()), "dca_med": float(np.median(dca)),
        "dca_worst_start": starts[int(np.argmin(dca))],
    }


# ============================================================= 5. 156 years
# Everything above this point uses QQQ (27 years, price series already
# dividend-adjusted).  This block uses Shiller's monthly S&P 500 series,
# 1871-2026, with dividends reinvested AND a CPI column, so crashes can be
# scored the way an investor actually experiences them: in real money.
import pandas as pd

sh = pd.read_csv(f"{ROOT}/data/etfs_extended/SPX_monthly_tr.csv",
                 index_col=0, parse_dates=True)
m_dates = np.array([d.date() for d in sh.index])
tr_nom = sh["TR"].values
tr_real = (sh["TR"] / sh["CPI"]).values
MPY = 12                                    # monthly contributions here

def m_breakeven(series, start_i, settle_months=240):
    """Months until a monthly contributor starting at the peak is above the
    money paid in and stays there for the rest of a 20-year window."""
    p = series[start_i:]
    if len(p) < 6:
        return None, None
    shares = np.cumsum(1.0 / p)
    value = shares * p
    paid = np.arange(1, len(p) + 1, dtype=float)
    under = value < paid
    under[0] = False
    hit = np.where(~under)[0]; hit = hit[hit > 0]
    first = int(hit[0]) if len(hit) else None
    win = min(len(p), settle_months)
    last = np.where(under[:win])[0]
    if len(last) == 0:
        final = first
    elif last[-1] >= win - 1:
        final = None
    else:
        final = int(last[-1] + 1)
    return first, final

def m_drawdowns(dates, series, min_depth):
    out, peak, peak_i, i, n = [], series[0], 0, 1, len(series)
    while i < n:
        if series[i] >= peak:
            peak, peak_i = series[i], i; i += 1; continue
        j = i; trough, trough_i = series[i], i
        while j < n and series[j] < peak:
            if series[j] < trough: trough, trough_i = series[j], j
            j += 1
        depth = trough / peak - 1
        if depth <= -min_depth:
            rec = j < n
            fi, fin = m_breakeven(series, peak_i)
            out.append({"peak": str(dates[peak_i])[:7], "trough": str(dates[trough_i])[:7],
                        "depth": round(float(depth), 4),
                        "to_trough_m": int(trough_i - peak_i),
                        "lump_total_m": int(j - peak_i) if rec else None,
                        "recovered": str(dates[j])[:7] if rec else None,
                        "contrib_first_m": fi, "contrib_final_m": fin})
        if j >= n: break
        peak, peak_i = series[j], j; i = j + 1
    return out

OUT["history"]["spx_tr_nominal"] = m_drawdowns(m_dates, tr_nom, 0.25)
OUT["history"]["spx_tr_real"] = m_drawdowns(m_dates, tr_real, 0.25)
print(f"\n156y S&P total return: {len(OUT['history']['spx_tr_nominal'])} declines >=25% nominal, "
      f"{len(OUT['history']['spx_tr_real'])} real")
print("  nominal, dividends reinvested:")
for x in OUT["history"]["spx_tr_nominal"]:
    print(f"    {x['peak']} {x['depth']:6.1%}  lump even after {str(x['lump_total_m']):>4}m "
          f"({(x['lump_total_m'] or 0)/12:4.1f}y)   contributor past it {str(x['contrib_final_m']):>4}m")

def m_rolling(series, years, step=1):
    n = years * 12
    L, D = [], []
    for st in range(0, len(series) - n, step):
        seg = series[st:st + n + 1]
        L.append(seg[-1] / seg[0])
        D.append(np.sum(1.0 / seg[:-1]) * seg[-1] / n)
    return np.array(L), np.array(D)

OUT["history"]["rolling_tr"] = {}
print("\n  rolling windows, S&P total return, 1871-2026:")
for y in [10, 15, 20, 25, 30]:
    Ln, Dn = m_rolling(tr_nom, y)
    Lr, Dr = m_rolling(tr_real, y)
    OUT["history"]["rolling_tr"][y] = {
        "n": len(Ln),
        "lump_pos": float((Ln > 1).mean()), "dca_pos": float((Dn > 1).mean()),
        "lump_pos_real": float((Lr > 1).mean()), "dca_pos_real": float((Dr > 1).mean()),
        "dca_med": float(np.median(Dn)), "dca_worst": float(Dn.min()),
        "dca_med_real": float(np.median(Dr)), "dca_worst_real": float(Dr.min()),
        "lump_worst_cagr": float(Ln.min() ** (1 / y) - 1),
        "lump_med_cagr": float(np.median(Ln) ** (1 / y) - 1),
        "lump_worst_cagr_real": float(Lr.min() ** (1 / y) - 1),
    }
    print(f"    {y:>2}y  n={len(Ln):>5}  lump positive {(Ln>1).mean():6.1%} "
          f"(real {(Lr>1).mean():6.1%})   contributor above contributions "
          f"{(Dn>1).mean():6.1%} (real {(Dr>1).mean():6.1%})   worst real DCA {Dr.min():.2f}x")

with open(f"{ROOT}/docs/cheatsheet_data.json", "w") as f:
    json.dump(OUT, f, separators=(",", ":"))
with open(f"{ROOT}/docs/cheatsheet_data.js", "w") as f:
    f.write("window.CS=")
    json.dump(OUT, f, separators=(",", ":"))
    f.write(";")
print(f"\nwrote docs/cheatsheet_data.json "
      f"({os.path.getsize(ROOT + '/docs/cheatsheet_data.json')/1024:.0f} KB)")
