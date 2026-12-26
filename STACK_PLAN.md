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
