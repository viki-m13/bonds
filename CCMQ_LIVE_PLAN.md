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

## 4. Results

*(filled in after the runs; see below)*
