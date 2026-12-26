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
