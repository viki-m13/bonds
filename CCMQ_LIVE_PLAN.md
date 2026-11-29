# CCMQ → live: pre-registered plan (committed BEFORE any result below is run)

*2026-11-29. Goal: make the CCMQ backtest behave like the live book would, then
improve it, without contaminating the evidence. Everything in §1–§3 was frozen
in git before any of the runs in §4 were executed.*

## 1. Live-faithful engine (`corps/research/ccmq_live.py`)

Strategy logic is unchanged from `ccmq_validate.py` (same candidate scan, filters,
score, 75 slots, ≤5 new entries/day, 1 bond per issuer, 30-day cooldown,
540-day time exit, central default/panel-exit conventions). The engine changes
are the gaps between the old backtest and a live book:

| gap | old backtest | live-faithful engine |
|---|---|---|
| capital | unitless NAV | **AUM0 = $10M** start; position $ = NAV × AUM0 / K |
| regime data | median credit spread computed from the TRACE panel | **FRED ICE BofA HY OAS** (`BAMLH0A0HYM2`), 10d/120d averages, **2-day publication lag** |
| entry size | unconstrained | skip if order > **20% of the entry day's TRACE $ volume** |
| entry cost | ask VWAP + 1/8 | ask VWAP + 1/8 + **impact 1.0 pt × √(order / day $ volume)** |
| exit execution | whole position at the first bid print | sell ≤ 20% of each day's $ volume across successive bid prints (max 20 prints, remainder at the last), each slice at bid − 1/8 − impact |
| NAV marks | daily VWAP **mid** | **bid** prints (liquidation value) |
| Sharpe | monthly on smoothed marks | monthly on bid marks **and** Geltner-unsmoothed |

The impact coefficient (1.0 pt at 100% of daily volume, so 0.45 pt at 20%) is
a conservative assumption, not a fitted number. Sensitivity at 0.5 and 2.0 is
reported.

## 2. Improvement candidates (pre-registered)

Baseline for every comparison is **LF-0**: CCMQ on the live-faithful engine
with the FRED regime (thresholds unchanged at 1.03 entry pause and 1.08 exit).

* **I1 staged exit.** Each position is split into two half-lots. One exits
  when the regime ratio exceeds 1.06, the other above 1.10, replacing the
  single 1.08 exit. Motivation: smaller fire-sale blocks and less whipsaw.
* **I2 rate overlay.** When 10-year Treasury yields (FRED `DGS10`, 2-day lag)
  have a 10-day average more than 0.30 pp above their 120-day average, new
  entries are restricted to ≤ 5 years to maturity. Motivation: the regime
  tracks credit, not rates, and 2022 was the main loss.
* **I3 inverse-volatility sizing.** Position size = NAV/K ×
  clip(0.03 / vol90, 0.5, 2.0). The constant 0.03 is the median 90-day
  volatility of IS fills. Motivation: equal-risk slots.

## 3. Admission rules and protocol

* Selection on **IS entries 2003-01-01 … 2015-12-31 only**.
* A candidate is admitted if, versus LF-0 on IS, it raises **both** CAGR and
  monthly Sharpe on bid marks, **and** its monthly Sharpe is not lower in
  either IS half (2003–09, 2010–15).
* Admitted candidates are combined. The combination is run **once** on OOS
  2016-01-01 … 2025-03-31 and reported as printed, alongside LF-0.
* Disclosure: the 2016–2025 window has been seen before (CCMQ was published on
  it), so the OOS look is a sanity check, not clean proof. The clean test is
  the first OSBAP release after 2025-03.

## 4. Results (run after the commit that froze §1–§3)

### 4a. Engine walk, IS 2003–2015: what the live frictions cost

| step | CAGR | Sharpe (m) | Sharpe unsmoothed | max DD |
|---|--:|--:|--:|--:|
| old engine (panel regime, mid marks, no caps) | +7.16% | 1.30 | 0.83 | −8.8% |
| + FRED HY-OAS regime (2-day lag) | +7.65% | 1.41 | 0.86 | −6.3% |
| + bid marks | +7.64% | 1.40 | 0.87 | −6.3% |
| + $10M AUM, 20% volume caps, impact 1.0 pt (**LF-0**) | **+7.58%** | **1.30** | **0.86** | **−8.6%** |

In-sample, the frictions are cheap at $10M. The public FRED regime is at least
as good as the panel-built one.

### 4b. IS screen (admission: IS CAGR and Sharpe both up, neither IS half worse)

| candidate | IS CAGR | IS Sharpe | 2003–09 Sharpe | 2010–15 Sharpe | verdict |
|---|--:|--:|--:|--:|---|
| LF-0 | +7.58% | 1.30 | 1.38 | 1.19 | baseline |
| I1 staged exit | +7.72% | 1.33 | 1.35 | 1.35 | **rejected** (2003–09 Sharpe lower) |
| I2 rate overlay | +7.66% | 1.31 | 1.38 | 1.24 | **admitted** |
| I3 inverse-vol sizing | +6.70% | 1.15 | 1.26 | 1.00 | **rejected** |

### 4c. Single OOS look, 2016-01 → 2025-03, live-faithful engine

| book | CAGR | Sharpe (m) | Sharpe unsmoothed | Sharpe (annual) | max DD |
|---|--:|--:|--:|--:|--:|
| LF-0 | +5.07% | 0.64 | 0.52 | 0.44 | −12.8% |
| **LF-0 + I2 rate overlay (CCMQ-L)** | **+5.17%** | **0.67** | **0.54** | **0.47** | **−12.0%** |
| CCMQ-L, impact 0.5 pt | +5.52% | 0.74 | 0.61 | 0.52 | −11.5% |
| CCMQ-L, impact 2.0 pt | +4.52% | 0.51 | 0.41 | 0.37 | −13.1% |
| CCMQ-L, $25M AUM | +4.83% | 0.56 | 0.49 | 0.44 | −11.6% |
| CCMQ-L, $100M AUM | +4.46% | 0.47 | 0.44 | 0.44 | −9.1% |

Benchmarks over the same window: HYG +5.1% / −22% DD, LQD +2.9% / −25% DD,
T-bills +2.1%.

### 4d. What this means

* **Out of sample, the live frictions cost about 0.6 points of CAGR**:
  +5.71% (old engine) → +5.07% (live-faithful), or about 0.9 points against
  the FRED-regime version on the old engine (+6.02%). Planning numbers should
  come from this engine, not the old one.
* **The pre-registered improvements added little.** Only the rate overlay
  survived (+0.1 point OOS, slightly lower drawdown). The strategy is near its
  plateau on this data; more parameter work would mostly fit noise.
* **Live planning numbers (CCMQ-L): about +4.5–5.5% CAGR, Sharpe 0.45–0.6
  (unsmoothed / annual), max drawdown −12 to −13%, capacity ~$25M before
  returns fall off noticeably.**

## 5. What still separates this from live trading

1. **Daily TRACE data feed (blocker).** The public OSBAP panel ends
   2025-03-31 and is refreshed about once a year. Live selection needs daily
   per-bond customer bid/ask/volume, from FINRA (TRACE subscription), WRDS or
   a vendor, mapped into the panel schema (`six, date, mid, s_px, p_px, cs,
   qvolume, dv, matf`). The regime already runs on FRED.
2. **One code path for backtest and live.** A daily signal script should call
   the same candidate scan, filters, score and regime code to emit tomorrow's
   limit orders and exits. Without that, live and backtest drift apart.
3. **Paper trading.** Run the signal script for 3–6 months, log the limit
   orders placed, which filled and at what price, and compare each against
   what the engine assumed (fill rate, slippage vs. the 1/8 + impact model,
   exit days needed). Only then size up.
4. **Fresh out-of-sample.** Rerun the frozen CCMQ-L on the first OSBAP release
   past 2025-03, untouched.
