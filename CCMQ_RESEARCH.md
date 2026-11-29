# CCMQ: Credit Carry-Momentum-Quality with Causal Market Credit Index Regime

A strictly causal corporate bond trading strategy discovered on 2003–2015 in-sample (IS) data and validated **one-shot out-of-sample (OOS)** on 2016–2025 real TRACE/OSBAP corporate bond transaction prices under the repository's honest cash-ledger simulator (`corps/research/live_sim.py`).

Reproducible code: [`corps/research/ccmq_validate.py`](corps/research/ccmq_validate.py)  
Full machine-readable output: [`corps/research/ccmq_results.json`](corps/research/ccmq_results.json)

---

## 1. Summary of Results (Honest Cash-Ledger, `CENTRAL` Conventions)

All bond strategy numbers use `corps/research/live_sim.py` central conventions: fixed `K = 75` equal-weight slots (`size = nav_prev / K`, no leverage, no daily renormalization), idle cash in 3-month T-bills (`DGS3MO / 365`), real dealer ask entry + `h = 0.125`, real dealer bid exit - `h = 0.125`, true FISD coupons stopping on default proxy (`mid < 40`), honest panel-exit accounting (`cap40`), max 1 bond per issuer, 30-day bond cooldown, and **zero look-ahead** (all signals, rankings, and regime gates strictly `<= t - 1`). ETF benchmarks use true dividend-reinvested total returns (`adjclose`).

| Strategy / Benchmark | Window | CAGR | Sharpe (M) | Sharpe (A) | Max DD | Avg Expo | Trades |
|---|---|---:|---:|---:|---:|---:|---:|
| **CCMQ (Central, frozen)** | **IS (2003–2015)** | **+7.09%** | **1.29** | **0.68** | **-8.7%** | 73% | 1,063 |
| **CCMQ (Central, frozen)** | **OOS (2016–2025-03)** | **+5.71%** | **0.79** | **0.57** | **-8.7%** | 78% | 869 |
| **CCMQ (Central, frozen)** | **FULL (2003–2025-03)** | **+6.43%** | **1.05** | **0.63** | **-9.3%** | 75% | 1,883 |
| CCMQ (Stress: `none_if_breach`, 50% haircut) | OOS (2016–2025-03) | +5.38% | 0.70 | 0.50 | -9.4% | 78% | 870 |
| CCMQ (Legacy: `always`, `lastbid`) | OOS (2016–2025-03) | +5.94% | 0.84 | 0.60 | -8.7% | 78% | 869 |
| LQD (IG Corporate ETF, `adjclose`) | OOS (2016–2025-03) | +2.87% | 0.20 | 0.18 | -25.0% | 100% | — |
| HYG (HY Corporate ETF, `adjclose`) | OOS (2016–2025-03) | +5.16% | 0.51 | 0.48 | -22.0% | 100% | — |
| AGG (US Aggregate Bond ETF, `adjclose`) | OOS (2016–2025-03) | +1.68% | 0.07 | 0.06 | -18.4% | 100% | — |
| 3M T-Bills (`DGS3MO`) | OOS (2016–2025-03) | +2.12% | — | — | 0.0% | 0% | — |
| Prior best honest repo strategy (`BEDROCK-V P3`) | OOS (2016–2025-03) | +2.60% to +4.31% | 0.11–0.23 | — | -40% to -42% | ~80% | — |

On the untouched 9.25-year OOS window (2016–2025-03), frozen CCMQ outperforms every passive corporate bond ETF on both CAGR and risk-adjusted return (**+5.71% CAGR vs +5.16% HYG and +2.87% LQD; Sharpe 0.79 vs 0.51 HYG and 0.20 LQD**) with **less than half the drawdown** (-8.7% vs -22.0% HYG and -25.0% LQD), and delivers more than 3× the OOS Sharpe of the prior best honest strategy in this repository (`BEDROCK-V P3`).

---

## 2. Frozen Strategy Specification (Locked on IS 2003–2015)

CCMQ combines two economically orthogonal, strictly causal (`<= t - 1`) edges:

1. **Cross-Sectional Credit Carry-Momentum-Quality Selection (`t - 1`)**:
   - **Universe eligibility at `t - 1`**: `elig == True`, `matf in [2.0, 10.0]` years (avoids OSBAP `mat <= 1y` truncation and long-duration rate risk), `mid[t-1] in [65, 105]`, credit spread `cs[t-1] in [3%, 20%]`, `n90 >= 8` prints in trailing 90 days, trailing 90-day relative price dispersion `vol90 <= 10%`, and positive 60-day price trend `trend = (mid[t-1] - med60[t-1]) / med60[t-1] >= 1.5%`.
   - **Ranking score (`t - 1`)**:
     $$\text{score}_{t-1} = \frac{\text{ytm}_{t-1} + 2 \cdot \text{trend}_{t-1}}{\max(\text{vol90}_{t-1},\ 0.01)}$$
     where $\text{ytm}_{t-1} = (\text{cpn}_{\text{true}} + (100 - p_{t-1}) / \max(\text{matf}_{t-1}, 1)) / p_{t-1}$.
   - **Execution on day `t`**: Passive limit buy at `mid[t-1] + 0.25`. Fills only if day-`t` real dealer ask `s_px[t] <= mid[t-1] + 0.25`, at `s_px[t] + h` (also audited at worst-case `mid[t-1] + 0.25 + h`). Daily candidate ranking uses **only** `score[t-1]` (zero intraday look-ahead).

2. **Causal Market Credit Index (MCI) Regime Filter (`t - 1`)**:
   - Constructed directly from the bond panel: daily cross-sectional median `cs` across eligible bonds with `mid >= 70` (min 50 bonds/day), forward-filled and shifted by +1 calendar day so day `t` reads strictly `<= t - 1`.
   - **Entry gate**: Pause new entries when `ma10 / ma120 > 1.03`.
   - **Defensive exit**: Exit open positions to T-bills at the earliest available real dealer bid (`p_px - h`) when `ma10 / ma120 > 1.08` (after minimum 21-day hold).
   - **Time exit**: Hold up to `540` calendar days, exiting at the next real dealer bid (`p_px - h`).

3. **Portfolio Rules**:
   - `K = 75` equal-weight slots, max 5 new entries/day, max 1 open bond per issuer (`cusip[:6]`), 30-day per-bond re-entry cooldown, idle cash earning `DGS3MO / 365`.

---

## 3. Execution, Slippage, Liquidity, and AUM Capacity Audits (OOS 2016–2025-03)

| Audit Scenario | IS CAGR | IS Sharpe(M) | OOS CAGR | OOS Sharpe(M) | OOS Max DD | OOS Expo |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`h = 0.125`, ask+h) | +7.09% | 1.29 | **+5.71%** | **0.79** | **-8.7%** | 78% |
| Zero extra slippage (`h = 0.00`) | +7.39% | 1.37 | +6.06% | 0.87 | -8.1% | 78% |
| Double slippage (`h = 0.25`, 50 bps RT) | +6.81% | 1.21 | +5.35% | 0.71 | -9.2% | 78% |
| Quadruple slippage (`h = 0.50`, 100 bps RT) | +6.20% | 1.05 | +4.67% | 0.55 | -10.2% | 78% |
| Worst-case passive limit (`p_prev + 0.25 + h`) | +5.71% | 0.97 | +4.79% | 0.59 | -9.9% | 77% |
| Liquid filter (`n90 >= 25`, `dv >= $0.2M/d`) | +6.75% | 1.08 | **+5.85%** | **0.76** | **-8.7%** | 77% |
| Very liquid (`n90 >= 40`, `dv >= $0.5M/d`) | +5.81% | 0.84 | +5.19% | 0.56 | -9.4% | 77% |
| AUM `$5M` (max 20% entry-day TRACE vol) | +7.09% | 1.22 | +5.61% | 0.75 | -8.4% | 77% |
| AUM `$25M` (max 20% entry-day TRACE vol) | +6.65% | 1.01 | +5.37% | 0.64 | -9.5% | 77% |
| AUM `$100M` (max 20% entry-day TRACE vol) | +5.30% | 0.73 | +4.34% | 0.42 | -8.5% | 72% |
| AUM `$250M` (max 20% entry-day TRACE vol) | +4.35% | 0.60 | +5.07% | 0.72 | -4.7% | 52% |

---

## 4. Ablations (IS and OOS)

| Variant | IS CAGR | IS Sharpe(M) | IS Max DD | OOS CAGR | OOS Sharpe(M) | OOS Max DD |
|---|---:|---:|---:|---:|---:|---:|
| **Full CCMQ (Selection + MCI)** | **+7.09%** | **1.29** | **-8.7%** | **+5.71%** | **0.79** | **-8.7%** |
| Selection only (no MCI) | +3.82% | 0.33 | -42.1% | +6.52% | 0.62 | -19.2% |
| MCI only (flat score, no trend filter) | +5.65% | 0.97 | -11.3% | +4.38% | 0.54 | -9.0% |
| Carry/Vol + MCI (no trend term) | +6.73% | 1.29 | -8.9% | +5.71% | 0.85 | -7.1% |

Both components contribute out-of-sample:
- Adding CCMQ selection on top of MCI lifts OOS CAGR by **+133 bps** (+4.38% → +5.71%) and OOS Sharpe by **+0.25** (0.54 → 0.79).
- Adding MCI on top of CCMQ selection cuts OOS Max DD in **half** (-19.2% → -8.7%, and -42.1% → -8.7% in IS) while lifting OOS Sharpe from 0.62 → 0.79.

---

## 5. Era Decomposition (Full Central NAV, 2003–2025-03)

| Era | CCMQ CAGR | CCMQ Sharpe(M) | CCMQ Max DD | LQD CAGR | HYG CAGR |
|---|---:|---:|---:|---:|---:|
| 2003–2007 pre-GFC | +8.33% | 1.12 | -6.0% | +5.22% | +2.27% |
| 2008–2009 GFC | +9.56% | 1.74 | -4.3% | +4.78% | +3.57% |
| 2010–2015 recovery | +5.38% | 1.33 | -6.4% | +5.50% | +5.11% |
| 2016–2019 OOS calm | +6.35% | 1.28 | -3.7% | +6.48% | +7.87% |
| 2020 COVID | +8.32% | 1.19 | -4.7% | +10.78% | +4.04% |
| 2021–2022 rate shock | **-1.10%** | -0.54 | **-8.7%** | -10.08% | -3.82% |
| 2023–2025 high-rate | +8.56% | 0.59 | -2.9% | +5.32% | +9.16% |

Out of 869 OOS trades, exit kinds were: `mci_exit`: 605, `normal`: 106, `gone_par`: 73, `stale`: 72, `gone_mat`: 6, `gone_low`: 7 (0.8%).

---

## 6. Honest Caveats

- **Capacity**: The strategy scales cleanly through `$25M` AUM (OOS +5.37% / Sharpe 0.64 at 20% daily TRACE participation) and remains positive at `$100M–$250M`, but deployment drops at `$250M` (52% average exposure) as smaller issues hit the 20% participation cap.
- **Rate-shock era (2021–2022)**: While CCMQ lost far less than LQD (-1.10% vs -10.08% annualized) and HYG (-3.82%), it still had a -5.94% calendar year in 2022 because MCI tracks credit spreads rather than Treasury rates.
- **Execution assumptions**: Passive limit fills at `s_px[t] + 0.125` assume fills at printed dealer-sell prices when `s_px[t] <= p_prev + 0.25`. Even under the pessimistic worst-case limit fill (`p_prev + 0.25 + 0.125`, assuming zero price improvement below the limit), OOS remains +4.79% CAGR / Sharpe 0.59.
