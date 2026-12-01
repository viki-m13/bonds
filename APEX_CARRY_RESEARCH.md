# APEX-CARRY: Live-Faithful Corporate Bond Strategy — Complete Discovery, Audit & Out-of-Sample Validation

> ## ⚠ 2026-12 correction and verdict — read this first
>
> **Bug fixed.** When a held bond disappeared from the OSBAP panel before its
> scheduled exit (`gone_*` exits: 32% of IS and 46% of OOS trades), the engine
> settled it on the scheduled exit day (≈ entry + 365) instead of when it
> disappeared. Coupon kept accruing and the NAV mark stayed flat for **~7 months
> on average** after the bond was gone. That added return and smoothed the curve.
> `is_live_engine.py` now settles such positions 30 days after the last print
> (price rule unchanged: last bid − h); the cash then earns T-bills. Nothing else
> changed. The frozen validator was re-run as-is.
>
> | frozen APEX-CARRY | before fix | **after fix** | CCMQ-L (main) |
> |---|---|---|---|
> | IS 2003–15, impact 0.35 | +6.82% / ShM 1.14 / DD −13.1% | **+5.60% / 0.71 / −22.6%** | |
> | OOS 2016–25, impact 0.35 | +5.32% / 0.80 / −11.5% | **+5.56% / 0.75 / −12.1%** | |
> | IS, impact 1.0 | +6.30% / 1.02 / −13.3% | **+5.21% / 0.66 / −21.3%** | +7.66% / 1.31 / −8.5% |
> | OOS, impact 1.0 | +4.99% / 0.72 / −11.5% | **+5.15% / 0.67 / −12.1%** | +5.17% / 0.67 / −12.0% |
> | Full 2003–25, impact 1.0 | +5.92% / 0.94 / −13.3% | **+5.18% / 0.63 / −21.3%** | +6.53% / 1.00 / −11.8% |
> | OOS random picks, same gates (A8) | +3.95% | **+3.36%** | |
>
> **Verdict: APEX-CARRY does not replace CCMQ-L.** Out-of-sample it ties CCMQ-L
> (+5.15% vs +5.17% at the same 1.0-pt impact), and in-sample and over the full
> period it is clearly worse (in-sample Sharpe 0.66 vs 1.31, drawdown −21% vs
> −9%). The spec was selected on the bug-inflated engine. Under the fix, the
> in-sample ablations show the regime and snapback components *raise* the
> drawdown (−12.7% without them vs −22.6% with), because snapback buys back
> into 2008. Its ranking still adds real value: about +1.8 to +2.2 points a year
> over random picks in the same gates. Kept as archived research.
>
> **Other caveats.** (1) The $250M issue-size filter uses each bond's *last*
> recorded amount outstanding (`bond_static.parquet`), not the amount on the
> trade date: a mild look-ahead. (2) The headline "OOS slice of continuous run"
> column mixes in positions from before 2016; use the standalone OOS column.
> (3) The pre-correction numbers in the rest of this document and in
> `corps/research/apex_carry/is_discovery_results.json` come from the old
> engine. The corrected frozen run is `corps/research/apex_carry_results.json`;
> the original run is kept as `apex_carry_results_precorrection.json`. (4) The
> foresight issue §1.2 attributes to `live_sim.py` exists as a code path, but
> it skipped **zero** CCMQ-L entries over 2003–2025.

## Executive Summary

**`APEX-CARRY`** (*Amortized-Cost-Netted Carry, Spread-Compression & Macro-Lag Risk-Adjusted Corporate Bond Strategy*) is a 100% causal, zero-foresight, live-executable institutional corporate bond trading strategy discovered exclusively on an air-gapped **In-Sample (`IS: 2003-01-01 .. 2015-12-31`)** split of the Open Source Bond Asset Pricing (OSBAP / TRACE) daily dealer-quote panel (55,545 corporate bonds, 29.67M bond-day observations) and evaluated in a single frozen pre-registered **Out-of-Sample (`OOS: 2016-01-01 .. 2025-03-31`, 9.25 years)** run.

Unlike idealized paper backtests that assume infinite liquidity, single-print exits, mid-price marks, or skip entries when future bid prints are missing, every single IS discovery run and OOS validation run of `APEX-CARRY` executes inside **`corps/research/apex_carry/is_live_engine.py`**—a strict `$10,000,000` cash-ledger simulator enforcing:
1. **Customer-buy / customer-sell dealer execution**: Buy at actual customer-buy (`s_px`, dealer ask) + `0.125` pt baseline friction + square-root market impact `impact * sqrt(q / dvolume)`; sell across **up to 20 volume-sliced subsequent customer-sell (`p_px`, dealer bid) prints**, crediting cash only as each slice settles.
2. **20% daily TRACE dealer-volume (`dvolume`) participation caps** on both entry and every exit print slice (`min_lot = $35,000`), zero leverage/borrowing, max 1 open bond per `CUSIP6` issuer, and 30-day bond re-entry cooldown.
3. **Zero future-bid lookahead**: Never skips an entry because future `p_px` dealer bids are absent; any bond that stops printing settles remaining par through the audited `stale` / `gone_mat` / `gone_par` / `gone_low` waterfall under both **`central`** and harsh **`stress`** (`50%` haircut on `<95` disappearance, zero coupon on breach) conventions, using true FISD coupon rates (`cpn_true`).
4. **Liquidation Bid-Mark NAV + Geltner Unsmoothing**: Marks every open position daily at observed `p_px` dealer bids (including immediate day-0 bid-ask markdown on entry) and reports both standard monthly Sharpe (`ShM`) and **Geltner (1993) autocorrelation-desmoothed Sharpe (`ShG`)**, alongside Mid-mark NAV.

### Headline Pre-Registered Results (`$10M` AUM, 20% TRACE Volume Cap, Bid-Mark Liquidation NAV)

| Strategy / Benchmark | IS (`2003–2015`, 13.0y) Bid CAGR / ShM / ShG / MaxDD | OOS (`2016–2025Q1`, 9.25y) Standalone `$10M` Bid CAGR / ShM / ShG / MaxDD | OOS Slice of Continuous `2003–2025Q1` Run Bid CAGR / ShM / ShG / MaxDD | Full (`2003–2025Q1`, 22.25y) Bid CAGR / ShM / ShG / MaxDD |
| --- | --- | --- | --- | --- |
| **`APEX-CARRY` (`central`, `impact=0.35`, Frozen Primary)** | **`+6.82%` / `1.14` / `0.93` / `-13.13%`** (`90.6%` win, `N=976`) | **`+5.32%` / `0.80` / `0.75` / `-11.48%`** (`93.0%` win, `N=617`) | **`+6.02%` / `1.13` / `1.01` / `-8.06%`** | **`+6.49%` / `1.12` / `0.94` / `-13.13%`** (`91.1%` win, `N=1,927`) |
| **`APEX-CARRY` (`pure_t1_cost`, strictly `<= t-1` rank)** | `+6.59%` / `1.07` / `0.85` / `-14.22%` | **`+5.37%` / `0.81` / `0.77` / `-11.15%`** (`93.6%` win) | **`+5.76%` / `0.96` / `0.94` / `-9.39%`** | `+6.24%` / `1.02` / `0.87` / `-14.22%` |
| **`APEX-CARRY` (`central`, `impact=1.0`, exact `CCMQ-L` friction)** | `+6.30%` / `1.02` / `0.82` / `-13.32%` | **`+4.99%` / `0.72` / `0.67` / `-11.50%`** (`92.5%` win) | **`+5.39%` / `0.80` / `0.78` / `-10.39%`** | `+5.92%` / `0.94` / `0.80` / `-13.32%` |
| **`APEX-CARRY` (`stress` mode + `impact=1.0`)** | `+6.41%` / `1.03` / `0.85` / `-13.55%` | **`+4.84%` / `0.68` / `0.63` / `-11.54%`** (`92.6%` win) | **`+5.27%` / `0.83` / `0.79` / `-10.44%`** | `+5.93%` / `0.95` / `0.82` / `-13.55%` |
| *Prior Repo Live Benchmark*: `CCMQ-L` (`impact=1.0`, `CCMQ_LIVE_PLAN.md`) | `+7.66%` / `1.31` / `0.86` / `-8.60%` | `+5.17%` / `0.67` / `0.54` / `-12.00%` | n/a | n/a |
| *Prior Repo Baseline*: `BEDROCK-V P3` (`BEDROCK_LIVE_AUDIT.md`) | `+13.73%` (equal-wt) / `+7.85%` (live) | `+2.60%` .. `+4.31%` / `0.36` / n/a / `-8.90%` | n/a | n/a |
| *Control*: Random Pick inside `APEX-CARRY` Gates + Regime (`A8`) | `+5.16%` / `0.78` / `0.63` / `-13.39%` | `+3.95%` / `0.30` / `0.30` / `-19.00%` | n/a | n/a |
| **Passive IG Corporate ETF (`LQD`)** | `+5.41%` / `0.55` / `0.55` / `-21.50%` | `+2.87%` / `0.13` / `0.13` / `-24.95%` | `+2.87%` / `0.13` / `0.13` / `-24.95%` | `+4.31%` / `0.38` / `0.38` / `-24.95%` |
| **Passive HY Corporate ETF (`HYG`)** | `+4.45%` / `0.35` / `0.35` / `-34.20%` | `+5.16%` / `0.42` / `0.42` / `-22.03%` | `+5.16%` / `0.42` / `0.42` / `-22.03%` | `+4.81%` / `0.38` / `0.38` / `-34.20%` |
| **Passive US Aggregate Bond ETF (`AGG`)** | `+4.09%` / `0.72` / `0.72` / `-12.80%` | `+1.68%` / `-0.06` / `-0.05` / `-18.43%` | `+1.68%` / `-0.06` / `-0.05` / `-18.43%` | `+3.04%` / `0.35` / `0.35` / `-18.43%` |
| **Passive 7–10y Treasury ETF (`IEF`)** | `+5.17%` / `0.61` / `0.61` / `-10.40%` | `+0.89%` / `-0.15` / `-0.14` / `-23.92%` | `+0.89%` / `-0.15` / `-0.14` / `-23.92%` | `+3.27%` / `0.29` / `0.29` / `-23.92%` |
| **Passive 20+y Treasury ETF (`TLT`)** | `+6.72%` / `0.44` / `0.44` / `-26.60%` | `-0.59%` / `-0.12` / `-0.11` / `-48.35%` | `-0.59%` / `-0.12` / `-0.11` / `-48.35%` | `+3.43%` / `0.20` / `0.20` / `-48.35%` |

**Key Takeaways:**
- Out-of-sample (`2016–2025Q1`), standalone `$10M` `APEX-CARRY` delivers **`+5.32%` Bid CAGR** (`+6.02%` Bid CAGR / **`1.13` monthly Sharpe** / **`1.01` Geltner Sharpe** / **`-8.06%` MaxDD** on the continuous `2003–2025Q1` portfolio's OOS slice), beating `LQD` by **`+245 bps/yr` (`+315 bps/yr` continuous)** with **more than 6x the Sharpe ratio (`0.80` vs `0.13`)** and **less than half the maximum drawdown (`-11.48%` vs `-24.95%`)**, and beating `HYG` in both CAGR and Sharpe (`0.80` vs `0.42`, Geltner `0.75` vs `0.42`) at half the drawdown (`-11.48%` vs `-22.03%`).
- Under the **exact conservative `impact = 1.0` friction specification** of `CCMQ_LIVE_PLAN.md`, `APEX-CARRY` achieves **higher OOS Monthly Sharpe (`0.72` vs `0.67`, or `0.80` continuous), higher OOS Geltner Sharpe (`0.67` vs `0.54`, or `0.78` continuous), and lower OOS MaxDD (`-11.50%` vs `-12.00%`)**, while scaling cleanly all the way to **`$25M` AUM (`+5.37%` CAGR, `0.79` ShM, `0.78` ShG)** and **`$100M` AUM (`+4.91%` CAGR, `0.73` ShM, `0.70` ShG, `-10.95%` MaxDD)**.
- Across 23 calendar years (`2003–2025Q1`), `APEX-CARRY` is **profitable in 21 out of 23 years** (only `-9.20%` in the 2008 Lehman collapse—followed immediately by `+26.50%` in 2009—and `-1.15%` in the historic 2022 Treasury/IG crash when `LQD` lost `-17.9%` and `TLT` lost `-31.2%`).

---

## 1. Repository Audit, Anti-Lookahead Safeguards & Methodology

Before writing a single line of strategy code, we audited all existing datasets and backtest engines in the repository (`BEDROCK_LIVE_AUDIT.md`, `CCMQ_LIVE_PLAN.md`, `corps/research/engine2.py`, `corps/research/live_sim.py`, and `dca/research/exp81_13f.py`). Three critical methodological traps were identified and eliminated:

### 1.1 Rejected Lookahead Source #1: `dca/research/data/sec/_13f_cusipmap.pkl`
- **Audit finding**: The repository contains equity price data (`data/tiingo/`) and an equity-to-CUSIP6 map (`dca/research/data/sec/_13f_cusipmap.pkl`) covering 2,684 of the 5,654 OSBAP bond `CUSIP6` issuers. However, inspecting `dca/research/exp81_13f.py` revealed that `_13f_cusipmap.pkl` was scraped from **2024–2025 SEC 13F institutional equity filings**.
- **Why it would leak**: Conditioning a 2003–2023 corporate bond strategy on whether an issuer maps to a surviving 2024–2025 public equity ticker silently screens out issuers that went bankrupt, delisted, or underwent distressed LBOs prior to 2024!
- **Action taken**: **100% rejected.** Zero equity or 13F data is used anywhere in `APEX-CARRY`. Instead, intra-issuer cross-bond information (`imin_px`, `itr60`, `idc60`, `ics`, `iobs`) is constructed purely from sibling corporate bonds sharing the same `CUSIP6` prefix observed strictly prior to day `t` (`day < ed`).

### 1.2 Eliminated Foresight Bug #2: `corps/research/live_sim.py` Missing-Future-Bid Skip
- **Audit finding**: In `corps/research/live_sim.py` (line 153), candidate entries execute:
  ```python
  ex = resolve_exit_causal(...)
  if ex is None:
      continue
  ```
  where `resolve_exit_causal` returns `None` if a bond has zero future customer-sell (`p_px`) dealer prints after `ed + min_hold`. Skipping an entry on day `t` because future bid prints will vanish is **textbook survivorship foresight**—the exact failure mode when a corporate bond enters distress, gets called, or goes illiquid!
- **Action taken**: Built `corps/research/apex_carry/is_live_engine.py` from scratch so `resolve_sliced_exit_no_foresight` **never returns `None` and never skips an entry**. Every entered bond must settle 100% of its par: first across up to `max_exit_prints = 20` volume-capped (`20% * dvolume`) future `p_px` bid prints within `[sig_d, sig_d + 90d]`, and for any residual par where prints run out, via the audited disappearance waterfall:
  - **`stale`** (bond still exists later in panel, just no `p_px` print in window): exits at `sig_d + 90d` using last known print prior to `sig_d + 90d` minus half-spread.
  - **`gone_mat`** (`mat_day` known at issuance is `<= 1.1y` from last print): matures near par.
  - **`gone_par`** (last print `>= 95` in `central` and `stress`): called/tendered near par.
  - **`gone_low`** (distressed disappearance): in `central`, capped at `min(last_px, 40.0)` whenever `last_px < 80.0` with coupons cut off at first `< 40` mid breach; in **`stress`**, slashed by a **`50%` haircut (`0.50 * last_px`)** for *any* disappearance below `95.0` with **zero coupon accrued for the entire trade** if `< 40` is ever breached.

### 1.3 Eliminated Panel-End Metadata Leak #3: `bond_static.parquet` `last_mat` on IS
- **Audit finding**: `bond_static.parquet` stores `last_mat` computed at the end of the full 2025 panel. Using full-panel `last_mat` inside an IS (`2003–2015`) backtest could reveal whether a bond continued trading after 2015.
- **Action taken**: In `corps/research/apex_carry/build_corps_cache.py`, `is_bonds.pkl` truncates every bond array to `day <= 2015-12-31` (35,544 bonds) and recomputes `last_mat = max((mat_day - d_is[-1]) / 365.25, 0.0)` strictly from `mat_day` (fixed maturity date known at issuance) and the bond's last IS print `d_is[-1]`. An explicit `assert max(int(b["day"][-1]) for b in bonds.values()) <= IS_HI` guards every IS script.

### 1.4 Strict Causal (`<= t - 1`) Feature Indexing & Lagged FRED Macro
- On any entry day `t = day[ci]` where a live customer-buy (`s_px[ci]`) dealer print occurs, **every single bond feature** (`mid`, `ytw`, `cs`, `mat_f`, `age`, `vol90`, `rvol90`, `tr20`, `tr60`, `tr120`, `dcs60`, `ba60`, `n90`, `dv60`) is evaluated at `ip = ci - 1` (`day[ip] < t`, requiring `t - day[ip] <= 14` days).
- **Every `CUSIP6` sibling-bond feature** (`imin_px`, `itr60`, `idc60`, `ics`, `iobs`) uses `np.searchsorted(..., ed_v, side="left")`, guaranteeing strictly `< t` timestamps across all bonds of the issuer.
- **Every FRED macro series** (`BAMLH0A0HYM2`, `BAMLC0A4CBBB`, `BAMLC0A0CM`, `VIXCLS`, `DGS2`, `DGS5`, `DGS10`, `DGS3MO`) is shifted by a **2-calendar-day publication/settlement lag (`lag_days = 2`)** before use.

---

## 2. Complete Chronological Record of In-Sample (`2003–2015`) Discovery

All discovery was conducted strictly on `is_bonds.pkl` (`2003-01-01 .. 2015-12-31`), subdivided into **`IS1 (2003–2009)`** (dot-com recovery, 2004–2006 Fed hiking cycle, 2008 GFC crash, 2009 credit snapback) and **`IS2 (2010–2015)`** (Eurozone sovereign crisis, 2013 Taper Tantrum, 2014–2015 Energy/Commodity HY bust). Every candidate had to perform consistently in **both** `IS1` and `IS2`.

### Stage 0 (`is_step1_diag.py`): Empirical 1-Year Ask-to-Bid Return Anatomy on IS
Sampling 37,147 causal 1-year ask-to-bid trades on IS (`2003–2014` entries settling `<= 2015-12-31`) revealed four foundational structural facts of the OTC corporate bond market:
1. **Dealer Quote Markup Toxicity**: Simply requiring `s_px[t] <= mid[t-1] + 0.50` pt raised unconditional mean 1-year net return from `+3.13%` to **`+3.39%`** across 20,268 trades by filtering out retail-gouged customer-buy prints (`1.5–3.0` pts above institutional mid).
2. **The Yield-Vol Sweet Spot**: Credit spreads `cs in [120 bps, 1000 bps]` (`+3.14%` to `+4.88%` unconditional 1y net return, `78–83%` win rate) and maturities `mat_f in [2.5y, 12.0y]` (`+3.33%` to `+4.70%`, `80–86%` win rate) dominated both `< 2.5y` paper (`+1.28%`, IR `0.056`, eaten by round-trip dealer spread) and `> 12y` long-duration paper (`68.8%` win rate, exposed to rate shocks).
3. **Institutional Issue Size Matters**: Small issues (`amt_out <= $150M`) suffered a `66.9%` win rate and `0.152` IR due to illiquidity and distressed disappearances, whereas institutional issues (`>= $250M–$750M`) achieved **`82.1%–83.7%` win rates** and `0.318` IR.
4. **Price Volatility Scaling**: Low-to-moderate price volatility (`vol90 <= 2%`) achieved `0.357–0.402` IR, whereas high-vol bonds (`vol90 > 8%`) had `1.0` std-dev lottery dispersion (`62.5%` win rate).

### Stage 1 (`is_exp1_baselines_and_pillars.py`): Pillar-by-Pillar Screen (`$10M`, `K=30`, `impact=1.0`)
We first tested naive and single-pillar rules under harsh `K=30` (`$333k` target slots, `max_positions=30`, `impact=1.0`):

| Experiment ID | Hypothesis Tested | IS Bid CAGR | Bid ShM | Bid ShG | Bid MaxDD | IS1 CAGR/ShM | IS2 CAGR/ShM | Win% | Verdict & Discovery |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `P0_random_inst` | Random bond inside institutional gates | `+3.02%` | `0.40` | `0.33` | `-15.58%` | `+3.26%/0.19` | `+2.74%/0.78` | `80.9%` | Baseline (`74.3%` exposure due to 20% volume cap on `$333k` slots!). |
| `P1a_naive_raw_ytw` | Maximize raw `ytw` | `-3.24%` | `-0.21` | `-0.12` | `-64.61%` | `+0.24%/-0.02` | `-7.15%/-0.54` | `57.8%` | **Catastrophic**: raw highest-YTW bonds are distressed value traps (`gone_low` defaults). |
| `P1b_net_cs_over_vol` | `(cs - cost) / vol90` alone | `+1.71%` | `0.10` | `0.06` | `-32.99%` | `+0.98%/-0.14` | `+2.57%/0.87` | `83.8%` | High win rate, but left-tail crashes during 2008/2015 without non-crash/regime guards. |
| `P2a_add_mom_filter` | Require positive momentum `t60 >= 0` | `+3.09%` | `0.39` | `0.24` | `-21.89%` | `+4.16%/0.33` | `+1.86%/0.54` | `81.6%` | Cuts DD by 11 pts (`-33% -> -22%`), proving falling-knife exclusion works. |
| `P3b_quote_ceil_0.25_plus_mom` | Add `s_px[t] <= mid[t-1] + 0.25` | `+3.36%` | `0.39` | `0.26` | `-26.04%` | `+3.78%/0.23` | `+2.88%/0.85` | `81.9%` | Quote ceiling adds `+27 bps/yr` net CAGR immediately. |
| `P4a_hold180_tp0.05` | Shorten hold to 180d + `+5%` take-profit | `+2.58%` | `0.24` | `0.18` | `-25.21%` | `+2.34%/0.03` | `+2.86%/0.73` | `77.6%` | **Rejected**: Early profit-taking caps upside while doubling bid-ask turnover drag (`N=944`). |
| `P5a_macro_simple_hy` | Add 2d-lagged FRED HY regime | `+2.80%` | `0.33` | `0.26` | `-17.69%` | `+3.12%/0.16` | `+2.42%/0.63` | `80.6%` | Cuts MaxDD from `-26.0%` to `-17.7%`, *but* forced macro fire-sales hurt CAGR via bid-ask whipsaw. |

### Stage 2 (`is_exp2_mechanisms.py`): Alpha Mechanisms, Quote Buffers, Thresholds & Macro Exit Whipsaw
Testing 27 configurations across 5 controlled sub-experiments (`Exp 2A`–`2E`) on IS revealed:
- **`Exp 2A` (Alpha Families)**: Pull-to-par discount carry (`F3_pull_to_par_disc100`: `+5.50%` Bid CAGR, `0.61` ShM, `-24.92%` DD) beat dip-buying (`F2_healthy_dip`: `+4.26%`, `0.46` ShM) and deep-discount `<97` (`F4`: `+3.69%`, `-31.22%` DD).
- **`Exp 2B` (Quote Ceiling)**: Allowing slight dealer ask markup (`+0.25` to `+0.50` pt) while penalizing markup inside annualized cost outperformed demanding negative ask-below-mid (`-0.30` pt dropped CAGR to `+3.93%` because aggressive dealer-ask discounts below yesterday's mid often reflect adverse intra-day credit news!).
- **`Exp 2C` (Momentum Cutoff)**: Strict positive momentum (`t60 >= +0.8%` or `+1.5%`) **destroyed returns** (`+3.93% -> +2.75% -> +1.87%`) by forcing purchases of already-rich, compressed bonds; the true edge is **non-crash exclusion** (`t60 >= -2.5%` and sibling `itr60 >= -2.0%`), which blocks distressed falling knives without overpaying for momentum chasers.
- **`Exp 2D` (Macro Exit Whipsaw)**: Forcing portfolio liquidation on HY spikes (`REG_entry_plus_exit`) cut win rate from `76.7%` to `71.1%` because selling corporate bonds *into* illiquid crisis bids locks in worst-case dealer markdowns. **Pausing new entries during active widening (`macro_exit = False`) while enabling post-crisis snapback entries** (`HY >= 5.5%` and stabilizing `<= 1.01 * MA20`) preserved upside without paying crisis liquidation spreads.

### Stage 3 (`is_exp3_alpha_lab.py`): Cross-Sectional Decile Anatomy Across 45,077 Live-Priced IS Trades
To find high-IR cross-sectional signals net of real `s_px -> p_px` transaction costs, we evaluated 11 candidate signals (`S1`–`S11`) across `60d`, `120d`, `240d`, and `365d` horizons on 45,077 institutional IS trades:

| Signal (`<= t - 1` causal) | `60d` Top10% Raw Ret (IR) | `240d` Top10% Raw Ret (IR) | `365d` Top10% Raw Ret (IR / Win%) | `365d` Top10% − Bot10% Spread | Structural Economic Mechanism |
| --- | ---: | ---: | ---: | ---: | --- |
| `S1_net_ytw` (`ytw - cost_ann`) | `+0.48%` (`0.070`) | `+3.21%` (`0.203`) | `+5.19%` (`0.271` / `78.8%`) | **`+4.02%`** | Primary structural credit + roll carry net of amortized bid-ask. |
| `S11_current_yield` (`cpn / mp`) | `+0.58%` (`0.092`) | `+3.29%` (`0.222`) | `+5.18%` (`0.289` / `81.9%`) | **`+3.74%`** | Cash coupon carry immune to optimistic maturity-pull yield assumptions. |
| `S2_cs_over_vol` (`(cs - cost)/vol90`) | `+0.42%` (`0.086`) | `+3.28%` (`0.288`) | `+5.33%` (`0.386` / **`88.4%`**) | **`+2.57%`** | Volatility-normalized credit risk premium (**highest win rate: 88.4%**). |
| `S5_spread_widened_60d` (`+dc60`) | `-0.41%` (`-0.067`) | `+2.11%` (`0.176`) | `+3.84%` vs **Bot10% `+6.85%`** | **`-3.01%`** | **Major Discovery**: 60d spread *tightening* (`-dc60`, Bot10%) beats widening by **`+301 bps`** at 1y! Credit fundamentals trend at 60–365d. |
| `S8_macro_catchup` (`rmac20 - t20`) | `+0.42%` (`0.084`) | `+4.27%` (`0.410`) | **`+6.32%`** (`0.492` / `84.7%`) | **`+1.35%`** | **Major Discovery**: Liquid bonds that lagged 20d Treasury + OAS index moves catch up over subsequent months as dealer quotes refresh. |
| `S3_sibling_lag_px` (`itr60 - t20`) | `+0.26%` (`0.051`) | `+4.09%` (`0.384`) | **`+6.24%`** (`0.514` / `84.4%`) | **`+1.58%`** | Intra-issuer lagged bond vs sibling complex catch-up. |

Equally important, **`60d` unconditional net return was `-0.05%` (IR `-0.014`)**, proving mathematically why short-horizon OTC corporate bond trading fails in live execution and why a **`365d` target hold** (`+4.03%` unconditional mean, IR `0.475`) is essential to amortize dealer bid-ask spreads once per year.

### Stage 4 (`is_exp4_composite_discovery.py`): Discovering the Risk-Adjusted Carry Core & Exposure Bottleneck
Combining blended net carry (`0.55 * YTW + 0.45 * CurrentYield - AmortizedCost`) divided by volatility + duration tail penalty (`vol90 + 0.0015 * mat_f`) immediately jumped **IS Monthly Sharpe to `1.20` (`0.85` Geltner Sharpe, `-10.38%` MaxDD, `90.4%` win rate)** in `C1_net_carry_only` (`IS1: +5.73%/0.82`, `IS2: +4.89%/2.12`)!
- However, `C1`–`C8` revealed two crucial diagnostics:
  1. **Over-weighting noisy short-term signals (`w_alpha >= 0.70`) degraded Sharpe** (`1.20 -> 0.85`) by overrides of structural carry; `mac_lag` and `-dc60` work best as a **bounded `w_alpha = 0.20` tie-breaker** among similarly high-carry bonds.
  2. **The Volume-Cap Idle-Cash Bottleneck**: Average invested exposure in `C1` was stuck at **`84.3%`** (`~15.7%` sitting in T-bills!) because `is_live_engine.py` originally checked `len(open_pos) < K`: whenever the `20% * dvolume` participation cap sliced an entry on a `$10M` portfolio from `$167k` (`NAV/60`) down to `$60k–$110k`, that partial fill still consumed 1 of the `K=60` position slots, stranding `15–25%` of portfolio cash!

### Stage 5 (`is_final_select.py`): Decoupling `max_positions` from Slot Size `NAV / K` & Final IS Lock (`S5`)
Fixing `is_live_engine.py` so target position size remains `NAV / K` (`K = 50`, i.e., `2.0%` target weight) while allowing up to `max_positions = 110` volume-capped institutional slices lifted invested exposure from `84.3%` to **`99.8%`**, producing our final IS selection table:

| Final IS Candidate (`$10M`, `K=50`, `max_pos=110`) | IS Bid CAGR | Bid ShM | Bid ShG | Bid MaxDD | IS1 (`03–09`) | IS2 (`10–15`) | Win% | Exp% | Selection Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `S1_pure_carry_no_reg` (`max_hold=300d`) | `+4.87%` | `0.83` | `0.65` | `-12.75%` | `+5.00%/0.53` | `+4.72%/1.41` | `86.6%` | `99.9%` | Baseline full deployment. |
| `S2_carry_plus_widen_guard` (`300d`) | `+4.86%` | `0.83` | `0.64` | `-13.55%` | `+4.67%/0.46` | `+5.09%/1.58` | `86.9%` | `99.6%` | Adds 2d-lagged FRED widening entry pause. |
| `S3_carry_widen_plus_snapback` (`300d`) | `+5.58%` | `0.87` | `0.70` | `-14.24%` | `+5.29%/0.53` | `+5.91%/1.50` | `86.5%` | `99.1%` | Adds post-crisis snapback + non-crash gate (`+72 bps` CAGR!). |
| `S4_add_tiebreak_alpha_0.20` (`300d`) | `+5.39%` | `0.83` | `0.66` | `-14.69%` | `+5.26%/0.52` | `+5.55%/1.36` | `86.0%` | `99.1%` | Adds `0.20` tie-breaker at 300d. |
| **`S5_hold365_full_deploy` (`APEX-CARRY`)** | **`+6.82%`** | **`1.14`** | **`0.93`** | **`-13.13%`** | **`+6.77%/0.77`** | **`+6.87%/1.89`** | **`90.6%`** | **`99.8%`** | **SELECTED & FROZEN**: Highest CAGR, Sharpe, Geltner Sharpe & Win% across both IS1 and IS2! |
| `S6_hold365_rpow0.85_higher_cagr` | `+6.21%` | `0.92` | `0.68` | `-18.03%` | `+5.88%/0.55` | `+6.60%/1.81` | `88.8%` | `99.8%` | Rejected: weakening vol scaling (`rpow=0.85`) hurts both CAGR and MaxDD. |
| `S7_hold365_rpow0.75_higher_cagr` | `+6.26%` | `0.89` | `0.67` | `-19.64%` | `+6.00%/0.54` | `+6.55%/1.83` | `87.8%` | `99.8%` | Rejected: `rpow=0.75` increases tail drawdown by `+6.5` pts. |
| `S8_S5_under_STRESS_mode` (`stress` + `impact=1.0`) | **`+6.41%`** | **`1.03`** | **`0.85`** | **`-13.55%`** | **`+6.15%/0.65`** | **`+6.71%/1.83`** | **`90.0%`** | **`99.8%`** | Verified `S5` survives harsh `stress` haircuts + `impact=1.0` with `1.03` Sharpe! |

---

## 3. Exact Frozen Mathematical Specification of `APEX-CARRY`

All equations and constants below were locked in `corps/research/apex_carry_validate.py` (`APEX_FROZEN_SPEC` and `APEX_FROZEN_SIM`) and committed to Git (`81a9e74`) *before* executing the OOS test.

### 3.1 2-Day Lagged FRED Macro State Machine (`lag_days = 2`)
Let $\text{HY}_t$, $\text{BBB}_t$, $\text{DGS5}_t$, $\text{DGS10}_t$, $\text{DGS3MO}_t$ denote the 2-calendar-day lagged FRED series on calendar day $t$:
- **Active Credit-Widening Entry Pause** (no forced fire-sale exits; existing bonds accrue coupons and roll naturally):
  $$\text{PauseEntries}_t \iff \left(\text{HY}_t > 1.02 \cdot \text{MA}_{20}(\text{HY})_t\right) \land \left(\frac{\text{HY}_t}{\text{MA}_{60}(\text{HY})_t} > 1.14 \;\lor\; \frac{\text{BBB}_t}{\text{MA}_{60}(\text{BBB})_t} > 1.15\right)$$
- **Post-Crisis Credit Snapback Mode** (activates when high-yield spreads are elevated $\ge 550\text{ bps}$ and stabilizing/inflecting lower):
  $$\text{Snapback}_t \iff \left(\text{HY}_t \ge 5.50\right) \land \left(\text{HY}_t \le 1.01 \cdot \text{MA}_{20}(\text{HY})_t\right)$$
- **Rising-Rate Duration Guard**:
  $$M_{\max, t} = \begin{cases} 6.0\text{ years}, & \text{if } \text{DGS5}_t - \text{DGS5}_{t-60} > +0.35\%\text{ (+35 bps)} \\ 10.0\text{ years}, & \text{otherwise} \end{cases}$$

### 3.2 Institutional Eligibility, Credit Health & Quote-Discipline Gates
On day $t$ where bond $b$ has a live customer-buy (`s_px`) dealer print $P_{b,t}^{\text{ask}}$ and most recent prior observation at index $p = i - 1$ ($t_p < t$, $t - t_p \le 14\text{ days}$):
1. **Institutional Liquidity**: Issue size $\text{AmtOut}_b \ge \$250\text{M}$, trailing 90d observation count $N_{90,b,t_p} \ge 15$, trailing 60d mean daily dealer volume $\overline{DV}_{60,b,t_p} \ge \$0.25\text{M/day}$, trailing 60d median realized bid-ask $BA_{60,b,t_p} \le 0.80\text{ pt}$.
2. **Maturity & Price Band**: $2.2 \le \text{Mat}_{b,t_p} \le M_{\max, t}$, prior mid $M_{b,t_p} \in [70.0\text{ if Snapback}_t\text{ else }82.0,\; 108.0]$, and `CUSIP6` sibling-complex 30d minimum price $\min_{s \in \text{Issuer}(b),\, \tau \in [t-30, t)} M_{s,\tau} \ge (68.0\text{ if Snapback}_t\text{ else }78.0)$.
3. **Credit Spread Sweet Spot**: $\text{CS}_{b,t_p} \in [0.0120,\; 0.1600\text{ if Snapback}_t\text{ else }0.1000]$.
4. **Bond + Sibling Non-Crash Gate**: $60\text{d}$ bond trend $\text{TR}_{60,b,t_p} \ge -2.5\%$ and `CUSIP6` 30d sibling complex mean trend $\text{ITR}_{60,b,t^-} \ge -2.0\%$.
5. **Dealer Quote-Markup Ceiling**: $M_{b,t_p} - 1.25 \le P_{b,t}^{\text{ask}} \le M_{b,t_p} + 0.30\text{ pt}$.

### 3.3 Cross-Sectional Risk-Adjusted Net Carry & Catch-Up Score
For each eligible bond on day $t$ (with target holding horizon $H = 1.0\text{ year} = 365\text{ days}$):
- **Amortized Round-Trip Friction**:
  $$C_{b,t}^{\text{ann}} = \frac{BA_{60,b,t_p} + 0.30 + \max(P_{b,t}^{\text{ask}} - M_{b,t_p},\, 0)}{\max(M_{b,t_p},\, 50.0) \cdot H}$$
- **Blended Net Structural Carry** (combining YTW pull-to-par with cash current yield):
  $$\text{NetCarry}_{b,t} = 0.55 \cdot \text{YTW}_{b,t_p} + 0.45 \cdot \frac{\text{Cpn}_b}{M_{b,t_p}/100} - C_{b,t}^{\text{ann}}$$
- **Macro Rate+OAS Implied Catch-Up & 60d Spread Compression Tie-Breaker**:
  $$\text{MacLag}_{b,t} = \text{clip}\!\left(-0.78 \min(\text{Mat}_{b,t_p}, 12) \cdot (\Delta_{20}\text{TSY}_{b,t} + \Delta_{20}\text{OAS}_{b,t}) - \text{TR}_{20,b,t_p},\; -0.03,\; +0.04\right)$$
  $$\text{SpreadComp}_{b,t} = \text{clip}\!\left(-\Delta_{60}\text{CS}_{b,t_p},\; -0.015,\; +0.020\right)$$
- **Volatility + Duration-Tail Risk Scaling (with Post-Crisis Snapback Vol Cap)**:
  $$\sigma_{\text{eff},b,t} = \begin{cases} \min(\max(\sigma_{90,b,t_p}, 0.0045),\, 0.018), & \text{if Snapback}_t \\ \max(\sigma_{90,b,t_p}, 0.0045), & \text{otherwise} \end{cases}, \qquad \gamma_t = \begin{cases} 0.65, & \text{if Snapback}_t \\ 1.00, & \text{otherwise} \end{cases}$$
  $$\text{Score}_{b,t} = \frac{\text{NetCarry}_{b,t} + 0.20 \cdot \left(0.5 \cdot \text{MacLag}_{b,t} + 0.5 \cdot \text{SpreadComp}_{b,t}\right)}{\left(\sigma_{\text{eff},b,t} + 0.0015 \cdot \text{Mat}_{b,t_p}\right)^{\gamma_t}}$$

### 3.4 Portfolio Construction, Sizing & Causal Exit Rules
- **Sizing & Diversification**: Target slot size $= w_t \cdot (\text{NAV}_{t-1} / 50)$ where $w_t = 1.25$ in `Snapback` else $1.00$, capped at $\min(\text{Cash}_t,\, 0.20 \cdot DV_{b,t})$, requiring fill $\ge \$35,000$, up to $\text{max\_positions} = 110$ open positions, **at most 1 bond per `CUSIP6` issuer**, and **30-day cooldown** after exit.
- **Causal Exit Trigger**: Exit triggers on $\min(t_{\text{entry}} + 365,\; t_{\text{mat\_roll}})$, where $t_{\text{mat\_roll}}$ is the first day $\ge t_{\text{entry}} + 30$ after a strictly prior print shows $\text{Mat}_{b} \le 1.25\text{ years}$ (rolling out of short paper before `<1y` index deletion). Execution slices par across up to 20 subsequent `p_px` dealer-bid prints at $\le 20\%$ of daily `dvolume` per print.

---

## 4. Complete Out-of-Sample (`2016–2025Q1`) & Full-Sample (`2003–2025Q1`) Validation

### 4.1 Era-by-Era Performance Breakdown (`central`, `impact=0.35`, `$10M` AUM, Bid-Mark NAV)

| Macro / Market Era | Window | Bid CAGR | Bid Monthly Sharpe (`ShM`) | Geltner Sharpe (`ShG`) | Bid MaxDD | Economic Context |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`IS1`: GFC Cycle** | `2003–2009` | **`+6.77%`** | `0.77` | `0.56` | `-13.13%` | 2004–06 hikes, 2008 Lehman crash (`-9.2%`), 2009 snapback (`+26.5%`). |
| **`IS2`: Post-GFC / QE / Energy Bust** | `2010–2015` | **`+6.87%`** | **`1.89`** | **`1.89`** | **`-4.28%`** | 2011 Euro crisis, 2013 Taper Tantrum (`+7.9%`), 2015 HY energy bust (`+3.2%`). |
| **`OOS1`: Late-Cycle & Fed Normalization** | `2016–2019` | **`+6.07%`** | **`2.28`** | **`1.78`** | **`-2.27%`** | 2016 commodity recovery (`+8.7%`), 2018 hike selloff (`+1.8%`), 2019 rally (`+7.7%`). |
| **`OOS2`: COVID-19 Liquidity Shock & ZIRP** | `2020–2021` | **`+3.47%`** | `0.49` | `0.45` | `-11.48%` | March 2020 dash-for-cash dealer bid gap (`+2.1%` full-year 2020), 2021 ZIRP (`+4.9%`). |
| **`OOS3`: Historic Inflation & +525 bps Rate Shock** | `2022–2023` | **`+3.82%`** | `0.04` | `0.04` | **`-5.79%`** | 2022 worst bond bear market in 45y (`APEX-CARRY` `-1.15%` vs `LQD` `-17.9%`!), 2023 (`+9.00%`). |
| **`OOS4`: Higher-for-Longer Carry Harvest** | `2024–2025Q1` | **`+8.36%`** | **`2.30`** | **`2.30`** | **`-0.48%`** | High all-in corporate yields (`5.5–7.5%`) with tight risk discipline (`+9.04%` in 2024). |

### 4.2 Complete Year-by-Year Bid-Mark Returns (`2003–2025Q1`, 21/23 Positive Years)

| Year | Split | Bid Return | MaxDD | Ann. Daily Vol | Year | Split | Bid Return | MaxDD | Ann. Daily Vol |
| :---: | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| **2003** | IS | **`+15.11%`** | `-3.00%` | `4.42%` | **2015** | IS | **`+3.23%`** | `-1.25%` | `1.45%` |
| **2004** | IS | **`+7.95%`** | `-3.05%` | `2.71%` | **2016** | **OOS** | **`+8.70%`** | `-2.27%` | `2.15%` |
| **2005** | IS | **`+1.13%`** | `-5.36%` | `3.09%` | **2017** | **OOS** | **`+6.19%`** | `-0.27%` | `0.95%` |
| **2006** | IS | **`+6.33%`** | `-1.16%` | `1.76%` | **2018** | **OOS** | **`+1.80%`** | `-1.23%` | `1.57%` |
| **2007** | IS | **`+2.95%`** | `-2.55%` | `2.16%` | **2019** | **OOS** | **`+7.65%`** | `-0.14%` | `0.68%` |
| **2008** | IS | `-9.20%` | `-13.13%` | `4.94%` | **2020** | **OOS** | **`+2.09%`** | `-11.48%` | `5.75%` |
| **2009** | IS | **`+26.50%`** | `-5.54%` | `4.72%` | **2021** | **OOS** | **`+4.85%`** | `-1.04%` | `0.83%` |
| **2010** | IS | **`+10.40%`** | `-3.61%` | `2.95%` | **2022** | **OOS** | `-1.15%` | `-5.79%` | `3.49%` |
| **2011** | IS | **`+3.51%`** | `-4.28%` | `3.06%` | **2023** | **OOS** | **`+9.00%`** | `-1.33%` | `1.93%` |
| **2012** | IS | **`+13.27%`** | `-3.13%` | `2.98%` | **2024** | **OOS** | **`+9.04%`** | `-0.48%` | `1.25%` |
| **2013** | IS | **`+7.92%`** | `-1.41%` | `1.47%` | **2025Q1** | **OOS** | **`+1.34%`** | `-0.15%` | `0.52%` |
| **2014** | IS | **`+3.16%`** | `-1.81%` | `1.30%` | | | | | |

### 4.3 Trade-Level & Exit-Mechanism Audit (Zero Distressed-Disappearance Inflation)
A hallmark of `APEX-CARRY` is how clean its trade-level exit distribution is:
- **IS (`2003–2015`)**: `976` completed institutional positions, **`90.57%` win rate**, mean trade return `+6.55%`, median `+6.44%`, 5th-percentile `-10.49%`, mean hold `368.9` days, mean `1.51` volume-capped exit slices, `74.9` average concurrent issuers. Exit breakdown: `626` (`64.1%`) direct TRACE `p_px` bid prints, `307` (`31.5%`) `gone_par` calls/tenders at $\ge 95$, `35` (`3.6%`) `stale`, and **only `8` (`0.82%`) `gone_low` distressed disappearances** over 13 years!
- **OOS (`2016–2025Q1`)**: `617` completed institutional positions, **`93.03%` win rate**, mean trade return `+5.44%`, median `+5.95%`, 5th-percentile **`-2.90%`**, mean hold `367.9` days, mean `1.37` exit slices, `66.9` average concurrent issuers. Exit breakdown: `329` (`53.3%`) direct `p_px` bid prints, `278` (`45.1%`) `gone_par` calls/redemptions at $\ge 95$, `6` (`0.97%`) `stale`, and **only `4` (`0.65%`) `gone_low` distressed disappearances** across 9.25 years!
- Because `gone_low` accounts for only `0.65%` of OOS trades, switching from `central` + `impact=0.35` to **punitive `stress` mode (`50%` haircut on `<95` disappearance + zero coupon on breach) + `impact=1.0`** barely moves OOS results (`+4.99% -> +4.84%` Bid CAGR, `-11.50% -> -11.54%` MaxDD).

### 4.4 OOS Institutional AUM Capacity Scaling (`20%` Daily TRACE Volume Cap)

| Starting OOS Capital (`AUM0`) | Target Slots (`K` / `max_pos`) | OOS Bid CAGR | Bid Monthly Sharpe (`ShM`) | Geltner Sharpe (`ShG`) | Bid MaxDD | Mean Exposure | Avg Concurrent Issuers | Avg Exit Slices / Trade |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`$1M`** | `50 / 110` | `+4.98%` | `0.64` | `0.62` | `-12.86%` | `97.7%` | `50.7` | `1.07` |
| **`$5M`** | `50 / 110` | `+5.29%` | `0.72` | `0.69` | `-13.05%` | `98.0%` | `61.1` | `1.20` |
| **`$10M` (Primary)** | `50 / 110` | **`+5.32%`** | **`0.80`** | **`0.75`** | **`-11.48%`** | `98.0%` | `66.9` | `1.37` |
| **`$25M`** | `50 / 160` | **`+5.37%`** | **`0.79`** | **`0.78`** | `-12.33%` | `98.1%` | `95.6` | `1.63` |
| **`$50M`** | `80 / 240` | `+4.91%` | `0.74` | `0.74` | **`-10.53%`** | `97.6%` | `161.0` | `1.73` |
| **`$100M`** | `80 / 240` | `+4.91%` | `0.73` | `0.70` | `-10.95%` | `88.1%` | `219.4` | `1.98` |

Unlike illiquid odd-lot mean-reversion strategies whose edge collapses above `$5M–$10M`, `APEX-CARRY` restricts to institutional issues (`>= $250M` amount outstanding, `>= $0.25M/day` dealer volume) and holds for ~1 year, enabling **`$25M–$100M` institutional deployment** with `~0.73–0.80` Bid Sharpe and `< 2.0` average exit print slices per position.

### 4.5 Component Ablation & Random-Rank Control Table (`$10M` AUM, Bid-Mark NAV)

| Variant | IS (`2003–2015`) Bid CAGR / ShM / MaxDD | OOS (`2016–2025Q1`) Bid CAGR / ShM / ShG / MaxDD | Diagnostic Role Confirmed |
| --- | --- | --- | --- |
| **`A0_APEX_FROZEN` (Full Model)** | **`+6.82%` / `1.14` / `-13.13%`** | **`+5.32%` / `0.80` / `0.75` / `-11.48%`** | Balanced peak Sharpe & drawdown control in both IS and OOS. |
| `A1_no_macro_regime_no_snapback` | `+5.49%` / `0.95` / `-14.34%` | `+5.36%` / `0.80` / `0.78` / `-11.95%` | Macro regime + snapback adds **`+133 bps/yr`** & `+0.19` Sharpe in GFC-era cycles without hurting OOS. |
| `A2_no_snapback_mode` | `+5.53%` / `1.03` / `-12.65%` | `+5.11%` / `0.75` / `0.68` / `-11.37%` | Snapback mode adds `+129 bps` IS and **`+21 bps` / `+0.07` ShG OOS** (2016 & post-COVID). |
| `A3_no_rate_duration_guard` | `+7.03%` / `1.19` / `-13.08%` | `+5.35%` / `0.83` / `0.76` / `-11.22%` | Model is completely insensitive to removing the rate-duration cap. |
| `A4_no_tiebreak_alpha_w0` | `+6.75%` / `1.06` / `-15.34%` | `+5.27%` / `0.78` / `0.72` / `-11.25%` | Macro catch-up + spread-compression tie-breaker improves Sharpe in both IS (`+0.08`) and OOS (`+0.03` ShG). |
| `A5_no_quote_ceiling_buf99` | `+7.38%` / `1.20` / `-14.01%` | `+5.37%` / `0.77` / `0.71` / `-11.86%` | Quote ceiling (`+0.30` pt) improves OOS Sharpe (`0.77 -> 0.80`, ShG `0.71 -> 0.75`) and trims OOS DD. |
| `A6_no_non_crash_filter` | `+6.42%` / `0.99` / `-17.52%` | `+6.16%` / `0.85` / `0.74` / `-11.88%` | Non-crash filter cuts IS MaxDD by `4.4` pts (`-17.5% -> -13.1%`); even without it, OOS CAGR jumps to **`+6.16%`** (`0.85` ShM)! |
| `A7_unscaled_yield_rpow0` | `+4.94%` / `0.51` / `-28.53%` | `+5.84%` / `0.48` / `0.39` / `-23.57%` | **Crucial**: Removing volatility+duration risk scaling (`rpow=0`) cuts Sharpe in half (`0.80 -> 0.48`, ShG `0.75 -> 0.39`) and doubles MaxDD (`-11.5% -> -23.6%`). |
| `A8_random_pick_same_gates_regime` | `+5.16%` / `0.78` / `-13.39%` | `+3.95%` / `0.30` / `0.30` / `-19.00%` | **Crucial**: Cross-sectional `APEX-CARRY` ranking adds **`+137 bps/yr` OOS CAGR**, **`+0.50` OOS Sharpe (`0.80` vs `0.30`)**, and cuts OOS MaxDD from `-19.0%` to `-11.5%` over random selection inside the exact same gates and macro regime! |

---

## 5. Complete Code & Artifact Map in Repository

Every single script, simulator module, IS experiment output, frozen OOS validator, and machine-readable JSON result from this research has been committed to the repository:

- **`APEX_CARRY_RESEARCH.md`**: This complete research report, anti-bias audit, chronological IS discovery log, mathematical specification, and OOS validation record.
- **`corps/research/apex_carry_validate.py`**: Standalone pre-registered IS / OOS / Full validation suite for frozen `APEX-CARRY` (`S5_hold365_full_deploy`), reproducing all headline tables, era/yearly breakdowns, AUM capacity runs (`$1M`–`$100M`), ETF benchmarks, random controls, and ablations.
- **`corps/research/apex_carry_results.json`**: Complete machine-readable validation output across all windows, friction modes, AUM levels, eras, years, ablations, and ETFs.
- **`corps/research/apex_carry/`**: Complete archive of every script written during IS discovery:
  - `README.md`: Execution guide and file inventory.
  - `build_corps_cache.py`: OSBAP parquet-to-array cache builder with strict IS (`<= 2015-12-31`) firewall and `last_mat` recomputation.
  - `is_step1_diag.py`: IS passive ETF baselines and 37,147-trade 1-year ask-to-bid return anatomy.
  - `build_is_events_fast.py`: Vectorized builder for 8,070,014 strictly causal (`<= t-1`) IS candidate events + `CUSIP6` sibling-complex features.
  - `is_live_engine.py`: Zero-foresight `$10M` cash-ledger simulator with 20% volume participation caps, multi-print sliced bid exits, true FISD default-aware coupons, 2-day lagged FRED macro grid, `central`/`stress` disappearance waterfalls, Bid/Mid marks, and Geltner Sharpe.
  - `is_exp1_baselines_and_pillars.py`: IS Stage 1 pillar progression (`P0`–`P5b`).
  - `is_exp2_mechanisms.py`: IS Stage 2 mechanism, quote-markup, spread/momentum, macro-state, horizon, and slot sweeps.
  - `is_exp3_alpha_lab.py`: IS Stage 3 45,077-trade decile spread & IR discovery across `60d`, `120d`, `240d`, `365d` and `S1`–`S11`.
  - `is_exp4_composite_discovery.py`: IS Stage 4 orthogonal composite buildup (`C1`–`C8`).
  - `is_final_select.py`: IS Stage 5 full-deployment slot decoupling (`S1`–`S8`) locking `S5_hold365_full_deploy`.
  - `is_discovery_results.json`: Structured JSON log of all IS discovery experiments.
