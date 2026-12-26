# HAVEN: corporate bond carry with a Treasury haven (pre-registration)

*2026-12-26. Committed BEFORE this spec is run on any date after 2015-12-31.*

## Data
OSBAP 2026 release (daily TRACE panel to 2025-11-28; point-in-time issue size, PERMNO, industry), FRED, Ken French
industry returns. Research file is cut at 2025-03-31. **2025-04-01 → 2025-11-28 has never been looked at by anyone in
this project.** It is opened once, by `final.py`.

## Frozen spec
1. **Universe** (yesterday's print): 2-10y to maturity, price 60-108, credit spread 1.5-20%, >=9 prints in 90d,
   >= $0.1M/day average volume, 90d price vol <= 10%, price above its 60d median.
2. **Rank**: yield to maturity / 90d price volatility (floor 1%). Up to 5 buys a day, 75 target slots, 1 bond per issuer.
3. **Regime** (FRED HY OAS, 10d/120d, 2-day lag; unchanged from CCMQ-L): no buys above 1.03, sell all above 1.08. 540d max hold.
4. **Haven (new)**: whenever the ratio is above 1.03, hold 10y Treasury futures worth 50% of NAV; otherwise none.
5. **HAVEN** = unlevered bonds. **HAVEN-1.5** = same with 1.5x bond exposure financed at T-bills + 1%.
Costs: ask + 1/8 / bid - 1/8, 1.0pt x sqrt(order/day volume), 20% of daily volume both ways, $10M, bid marks.

## How it was chosen (in-sample 2003-2015, ~110 trials, all in `corps/research/v3/`)
Rejected: industry equity momentum, entry discount, issuer-sibling lag, fair-value spread, bond age (real bond-level
signals, no portfolio gain); walk-forward LightGBM/ridge (failed walk-forward); multi-speed/VIX/BBB regimes; stop-losses;
always-on Treasury trend. Not chosen although better in-sample: haven 100%, thresholds 1.02/1.05, regime 15/200.
The haven rule was confirmed on 1986-2002 (BAA-10y spread; data not used before): 10y excess return +7.4%/yr while on
vs +3.7%/yr always long.

## Disclosures
* 2016-2025Q1 was seen by earlier strategies here. While testing the haven on BAA spreads I also printed that rule's
  2016-2025Q1 result (+3.3%/yr while on), so the haven leg is not blind there. Validation, not proof.
* The holdout is 8 months: enough to catch a broken strategy, not enough to prove a good one.

## Decision rule
HAVEN replaces CCMQ-L only if, on 2016-2025Q1 in the same engine, it has a higher stale-price-corrected Sharpe AND a
drawdown no worse. Holdout is reported whatever it shows. No changes after this commit.

---
# Results (added after the frozen runs; nothing above was changed)

All rows: same engine, $10M, bid marks. "Sharpe c." is corrected for stale prices.

| | IS 2003-15 | 2016-2025Q1 | **Holdout 2025-04..11 (total)** | 2016-2025-11 |
|---|---|---|---|---|
| HAVEN | +8.5% / 1.27 / -5% | **+6.3% / 0.81 / -10.5%** | **+3.9%** / DD -2.2% | +6.3% / 0.82 / -10.5% |
| HAVEN-1.5 | +10.7% / 1.08 / -7% | +7.7% / 0.75 / -14.8% | +4.0% / DD -2.2% | +7.6% / 0.75 / -14.8% |
| HAVEN without the haven leg | +6.7% / 0.84 / -6% | +6.1% / 0.83 / -8.5% | +4.4% / DD -0.8% | +6.1% / 0.84 / -8.5% |
| CCMQ-L | +7.5% / 0.89 / -9% | +5.2% / 0.55 / -11.3% | **+6.6%** / DD -0.9% | +5.6% / 0.60 / -11.3% |
| HYG | | +5.1% / 0.44 / -22% | +6.7% / DD -3.9% | |
| T-bills | | +2.1% | +2.8% | |

(CAGR / Sharpe c. / max drawdown, except the holdout column.)

**Decision rule: passed** (0.81 vs 0.55, drawdown -10.5% vs -11.3%; block bootstrap P = 0.98, not adjusted for the search).
**Holdout: failed to confirm.** HAVEN trailed CCMQ-L by 2.6 points in 8 months (monthly t = -1.9) and trailed HYG. In
2016-2025Q1 it lagged CCMQ-L by that much in about 8% of 8-month windows, so this is unusual but not decisive.

What each piece did:
* **Broader, safer book** (spread from 1.5% instead of 3%, ranked by yield/volatility): the durable gain in 2016-2025Q1.
  Random picks from the same universe: +3.3%, Sharpe c. 0.20 (best of 20 seeds 0.27).
* **Haven leg**: worked 1986-2002 and 2003-2015, then added little. 2016-2025Q1: +0.3 pt CAGR, no Sharpe gain, deeper
  drawdown; +0.7%/yr per unit notional, not distinguishable from randomly shifted timing (p = 0.28). Lost money in the
  holdout: April 2025 pushed rates and spreads up together, as in 2022.
* **Leverage** raises CAGR, not Sharpe, and did nothing in the holdout.

Stress, 2016-2025Q1: impact 2x +5.6% / 0.62; every buy at its limit +5.7% / 0.68; $50M +5.4% / 0.61; $100M +4.6% / 0.50.

**Status: do not switch yet.** Paper-trade HAVEN beside CCMQ-L. Dropping the haven leg looks better after 2015, but that is
hindsight: it needs its own test on data after 2025-11.

Reproduce: download the two daily parquet parts from openbondassetpricing.com/data, put `corps/data/french_ff30_daily.zip` at
`$V3_CACHE/../ff30.zip`, then `build_flat.py`, `feats.py`, `feats2.py`, `final.py val`, `final.py holdout`, `post.py`.
New months are committed as `corps/data/osbap2026_new_2025-04_2025-11.parquet`.
