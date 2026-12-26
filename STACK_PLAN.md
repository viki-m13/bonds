# STACK: bond carry + credit-timed leverage + closed-end-fund discount sleeve (pre-registration)

*2026-12-26. Committed BEFORE the fund sleeve, or the combination, was run on any date after 2015-12-31.*

## Frozen spec
1. **Bond book**: HAVEN's universe, ranking, regime and costs, unchanged (`HAVEN_PLAN.md`).
2. **Credit-timed leverage (new)**: 2x bond exposure while HY OAS (10d average) > 5% AND its 10d/120d ratio < 1.0; otherwise 1x.
   Borrowing at T-bills + 1%.
3. **Haven**: 10y Treasury futures, 50% of NAV, while the ratio > 1.03. Unchanged.
4. **Fund sleeve (new)**: ~134 listed closed-end bond funds with daily NAV. Score = how far today's discount is below its own
   1-year average, in standard deviations, minus the average score of its fund type. Weekly: long the 20 cheapest, short the 20
   richest, keep a name until it ranks worse than 40th. Signal from close t-1, traded at close t. Funds under $0.2m/day excluded.
   Sleeve = 50% of NAV long and 50% short. Costs: 20bp per trade per side, 5%/yr borrow fee on shorts, 0.3% financing.
* **STACK** = 1+2+3+4. **STACK-1x** = same without step 2.

## Search log, 2003-2015 only (~145 trials in this round, scripts exp5-exp8, cef1-cef5)
Rejected: fast 20-60 day bond reversal (loses at real costs), rate hedges, 1.2-4y bonds, multi-asset trend overlay (raises CAGR,
lowers Sharpe; pre-2003 evidence good, 2010-15 negative), long-only and ETF-hedged fund sleeves (large residual risk),
3-speed fund signals (higher Sharpe but 20x turnover, dead at 40bp).
**Data error caught:** Yahoo shows phantom dividends for one fund (DHY, +126% to +850% every year). Rule: drop any fund with an implied
12-month yield above 25%.

## Known weaknesses, stated in advance
* Fund list = funds I could name that still have Yahoo data: survivorship bias, direction unclear (many dead funds merged or
  liquidated at NAV, which pays discount buyers and hurts shorts).
* Short availability and the 5% fee are ASSUMPTIONS. No borrow data.
* In-sample the sleeve loses a third of its return with one extra day of delay, most of it with five, and 40% at 40bp.
* Median fund trades ~$1m/day. At $10M NAV each position is ~$250k. This does not scale.

## Tests
A. Sleeve alone 2016-01..2024-12 (unseen) and 2025-01..2026-12-23 (unseen, opened last). B. STACK in both windows (bond data end
2025-11-28). C. Sleeve stresses: 40bp, 10% fee, one-day delay, and random long/short picks.
**Pass** = sleeve Sharpe > 0.5 in 2016-2024, above 95% of random picks, still positive at 40bp, AND positive in 2025-26.
No changes after this commit.

---
# Results (added after the frozen runs; the spec above was not changed)

One import name clash was fixed after the freeze (`final_stack.py` crashed before the random-pick test). No rule changed.

## Frozen runs
| | 2016-2024 funds / 2016-2025Q1 bonds | **Opened last: 2025 on** |
|---|---|---|
| Fund sleeve alone (excess, per $1 long/$1 short) | **+8.4%/yr, Sharpe 1.32**, DD -11% | **+2.7%/yr, Sharpe 0.59**, DD -4% (2 years) |
| ... at 40bp a trade | +4.2%, 0.67 | -1.2%, -0.27 |
| ... at 10% borrow fee | +3.4%, 0.54 | -2.2%, -0.48 |
| ... one-day delay | +5.5%, 0.99 | +1.9%, 0.41 |
| Random picks, no borrow fee: 95th pct / max Sharpe (40 seeds) | 0.43 / 0.51 | 0.90 / 1.31 |
| **STACK** | **+13.4%, Sharpe 1.94, DD -4.9%** | **+3.7% in 11 months** (T-bills +3.9%) |
| STACK-1x | +11.0%, 1.90, -4.7% | +3.4% |
| HAVEN | +6.5%, 1.14, -10.5% | +4.2% |
| CCMQ-L | +5.4%, 0.75, -11.3% | **+6.0%** |

**Verdict: passes its pre-registered rule** (Sharpe > 0.5, beats 95% of random picks, positive at 40bp in 2016-2024, positive in 2025-26).
The 2025-26 pass is weak: inside the range of random picks, and negative at 40bp or a 10% fee.

## Post-hoc checks (no spec change)
* Not a data artifact: 2016-24 Sharpe is 1.43 ignoring all dividends, 1.25 without 17 funds with NAV jumps, 1.32 without the top five
  contributors. Corporate funds alone 0.85, municipal alone 0.74: breadth matters.
* **Rebalance-day luck.** Five start days: 2016-24 +7.3% to +8.6%, 2025-26 +1.7% to +4.9%, all positive. Trade a fifth each day.
  Tranched sleeve: 2005-15 +7.5% / 1.16, 2016-24 +8.2% / 1.39, 2025-26 +3.3% / 0.71.
* **With the tranched sleeve, 2016-01 to 2025-11: STACK +12.2%, Sharpe 1.71 (1.41 stale-price corrected), DD -5.5%; STACK-1x +10.1%,
  1.72 (1.58), -4.7%; CCMQ-L +5.6%, 0.74 (0.60), -11.3%.**
* The sleeve pays in bursts (2008-09, 2020-23) and was flat in 2014-19 and 2024-25.

## Before real money
1. **Borrow**: get actual fees and share availability from a broker for the ~40 most-often-shorted funds. This can kill the sleeve.
2. **Fills**: closing-auction trades at 20bp in funds trading ~$1m a day. Paper trade.
3. **Size**: about $250k per name at $10M NAV. Plausible at $1-5M, doubtful at $10M, no at $50M.
4. The bond book still needs a daily TRACE feed. **The fund sleeve does not**: it runs on free daily prices and NAVs today.
5. Planning range: discount the backtest by about half for borrow, fills and decay. STACK roughly +7-9%, Sharpe about 1.

Reproduce: `cef_build.py` documents the Yahoo pull; data in `corps/data/cef_daily.parquet`. `final_stack.py val|holdout`,
`stack_diag.py`, `stack_phase.py`.
