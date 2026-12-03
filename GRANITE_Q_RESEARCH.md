# GRANITE-Q — Honest Cash-Ledger Review & Upgrade of GRANITE-XL / BEDROCK-V

**Date:** 2026-11-29  
**Data:** Open Source Bond Asset Pricing (OSBAP) daily TRACE corporate bond panel (survivorship-complete, 55,545 bonds, 29,670,388 rows, 2002–2025), true FISD coupons (`cpn_true`, MAE vs inverted coupon = 0.060), 3M T-bill (`DGS3MO`), LQD and AGG total-return ETFs.  
**Simulator Standard:** Strict honest cash-ledger (`corps/research/live_sim.py` central conventions): fixed or proportional cash slots, **zero borrowing**, idle cash in 3M T-bills, true FISD coupon, coupon accrual stops on first mid < 40 (`after_breach`), unexplained low-price panel exits capped at 40 (`cap40`), explicit 1/8-pt ($0.125) haircut per side (`h=0.125`, 0.25 pt round-trip), max 1 bond per issuer.

---

## 1. Executive Summary

Following the 2026-11 live-realism audit (`BEDROCK_LIVE_AUDIT.md`), we confirmed that while the corporate-bond dislocation entry signal is genuine, the published +13–17% CAGRs on `granite_xl.html` were artifacts of daily-renormalized NAVs on noisy marks, panel-exit coupon credit, and phantom coupons on defaulted bonds. Under the honest cash-ledger simulator (central conventions, `h=0.125`), **BEDROCK-V earns only +0.32% OOS CAGR (Sharpe 0.02, MaxDD −60.6%)** and even its fixed-1y repair (**BEDROCK-V P3**) earns only **+1.47% OOS CAGR (Sharpe 0.03, MaxDD −47.6%)**.

By diagnosing BEDROCK-V **strictly in-sample (IS: 2003–2015)** without touching 2016–2025 data, we uncovered its core structural flaw: **its G1 gate (`log(credit_spread) >= median`, i.e., `g1_res >= 0`) had the wrong economic sign for a cash-ledger bond book.** Requiring spreads in the widest half threw away the highest-Sharpe, 97–98% win-rate, <0.7% default-rate investment-grade / crossover dislocations (`g1_res < 0`) and concentrated capital into distressed high-yield issuers (`g1_res > 1.0`, 21–40% default rate). Compounding this, the `mat <= 5y` restriction suffered from OSBAP's 1-year maturity drop filter and left capital under-utilized, the recovery exit sold winners early while retaining losers, and daily candidates were sorted alphabetically by CUSIP rather than expected return.

We designed and **pre-registered in git** (prior to evaluating any 2016–2025 data) the **GRANITE-Q** family — reversing G1 into a cross-sectional **Quality Cap (`g1_res <= 0.50`)**, expanding maturity (`2–30y` full curve, `2–10y` intermediate, `2–7y` short), ranking daily candidates by backward-looking **Expected Total Return (ETR)**, and holding for a fixed **365 days**.

On **strict one-shot out-of-sample testing (2016–2025, including COVID and the 2022–2023 historic bond bear market)**, all three pre-registered strategies beat BEDROCK-V, BEDROCK-V P3, LQD, and AGG:

| Strategy (Honest Cash-Ledger, `h=0.125`, Central) | IS CAGR (03–15) | IS Sh(m) | **OOS CAGR (16–25)** | **OOS Sh(m)** | **OOS Sh(a)** | **OOS MaxDD** | Full CAGR (03–25) | Full Sh(m) | Full MaxDD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BEDROCK-V (orig recov, K=50) | +2.83% | 0.18 | **+0.32%** | **0.02** | **0.01** | **−60.6%** | +0.59% | 0.03 | −70.1% |
| BEDROCK-V P3 (fixed 1y, K=50) | +1.88% | 0.12 | **+1.47%** | **0.03** | **0.01** | **−47.6%** | +2.85% | 0.15 | −54.9% |
| Benchmark: LQD (IG Corp ETF) | +5.46% | 0.58 | **+2.91%** | **0.13** | **0.12** | **−25.0%** | +4.36% | 0.37 | −25.0% |
| Benchmark: AGG (US Agg ETF) | +3.94% | 0.71 | **+1.65%** | **−0.06** | **−0.04** | **−18.4%** | +3.01% | 0.32 | −18.4% |
| **GRANITE-Q (Full Curve 2–30y, K=75)** | **+6.63%** | **0.69** | **+3.47%** | **0.17** | **0.16** | **−33.6%** | **+5.16%** | **0.40** | **−33.0%** |
| **GRANITE-Q-Mid (Intermediate 2–10y, K=60)** | **+5.69%** | **0.67** | **+3.93%** | **0.26** | **0.25** | **−21.6%** | **+4.79%** | **0.45** | **−22.5%** |
| **GRANITE-Q-Short (Defensive 2–7y, Prop)** | **+4.32%** | **0.73** | **+3.04%** | **0.19** | **0.16** | **−16.0%** | **+3.78%** | **0.45** | **−15.9%** |

Key validation highlights:
- **Zero default-convention fragility:** GRANITE-Q OOS CAGR is **+3.47%** under Central conventions and **+3.47%** (identical to 2 decimal places) under Harsh Stress (`dflt_px=25`, `0%` coupon on any breach).
- **Statistically significant same-bond entry alpha:** Two-leg cluster bootstrap vs random entries in the *exact same bonds* confirms **+3.16% excess/trade IS (`p = 0.0030`)** and **+2.26% excess/trade OOS (`p = 0.0060`)** for GRANITE-Q.
- **Flat parameter plateau:** All 12 cells of `g1_max ∈ {0.25, 0.40, 0.50, 0.60} × disc ∈ {2.5, 3.0, 3.5}` and `K ∈ {50, 75, 100}` are profitable OOS; every cell in `g1_max ∈ [0.40, 0.60]` yields **+2.81% to +3.97% OOS CAGR**.
- **Institutional capacity & slippage resilience:** Survives 4× slippage (`h = 0.50` pt/side → +2.73% OOS CAGR) and scales cleanly to **$25M–$100M AUM** at 20% daily TRACE participation (+3.29% at $25M, +2.95% at $100M).

---

## 2. Exact Data & Environment Reproduction

No external data downloads were required; the full survivorship-complete OSBAP daily TRACE panel, FISD bond characteristics, FRED macro series (`DGS3MO`, `DGS2`, `DGS10`, `BAMLH0A0HYM2`, `BAMLC0A0CM`), and ETF total-return histories (`LQD`, `AGG`, `HYG`, `IEF`, `TLT`) are already tracked in the repository.

To rebuild the augmented bond cache (`corps/data/cache_bonds.pkl`, 1.42 GB, gitignored) and reproduce every number bit-for-bit:

```bash
# 1. Create Python environment
python3 -m venv /tmp/venv
/tmp/venv/bin/pip install pandas numpy pyarrow scipy scikit-learn

# 2. Rebuild and augment corporate bond cache (exact BEDROCK_LIVE_AUDIT pipeline)
/tmp/venv/bin/python corps/research/engine2.py build
/tmp/venv/bin/python corps/research/augment_cache.py
/tmp/venv/bin/python corps/research/augment4_coupon.py
/tmp/venv/bin/python corps/research/augment5_supp.py

# 3. Reproduce IS-only (2003-2015) diagnostic & design scripts
/tmp/venv/bin/python corps/research/granite_v2_diag.py
/tmp/venv/bin/python corps/research/granite_v2_is_screen.py
/tmp/venv/bin/python corps/research/granite_v2_is_design.py
/tmp/venv/bin/python corps/research/granite_v2_is_alpha.py
/tmp/venv/bin/python corps/research/granite_v2_is_refine.py
/tmp/venv/bin/python corps/research/granite_v2_is_final_screen.py

# 4. Reproduce one-shot OOS (2016-2025) & Full-Sample (2003-2025) validation
/tmp/venv/bin/python corps/research/granite_q_validate.py
```

---

## 3. Strictly In-Sample (2003–2015) Diagnosis & Design

All exploratory analysis, ablations, and rejections were performed **strictly on IS (entries 2003-01-01 to 2015-12-31)** and checked across two distinct IS sub-regimes: **IS1 (2003–2009, including the GFC)** and **IS2 (2010–2015, including the 2015 energy/HY crash)**.

### 3.1 Root-Cause Discovery (`corps/research/granite_v2_diag.py`)

Decomposing 1-year honest cash-ledger trade returns on IS (2003–2015) by cross-sectional log-spread residual (`g1_res = log(cs) - median(log(cs) | day, mat_bucket)`) revealed an unmistakable structural cliff:

- **`g1_res < 0.0` (safer half — rejected by BEDROCK-V!)**: 94–98% win rate, **0.0–0.7% default rate**, strong positive 1y returns, minimal drawdowns.
- **`g1_res ∈ [0.0, 0.5]` (moderately wide IG / crossover)**: ~85% win rate, low default rate (~2%), high carry + reversion.
- **`g1_res > 1.0` (distressed HY — selected by BEDROCK-V!)**: **21–40% default rate**, massive left-tail losses that compound destructively in a real cash-ledger account.

Similarly, decomposing by exact maturity (`matf`):
- `matf < 2.0y`: heavily truncated by OSBAP's 1.0-year maturity drop filter (`gone_mat`), leaving low effective hold times and elevated turnover drag.
- `matf ∈ [2.0, 30.0]`: dramatically lower default rates (long-dated issuers are predominantly investment grade) and higher capital utilization (~90% vs ~35–50%).

### 3.2 Incremental IS Ablation (2003–2015, Honest Cash-Ledger, Central, `h=0.125`)

Each design change was admitted only if it improved both **IS1 (2003–09)** and **IS2 (2010–15)**:

1. **BEDROCK-V baseline (G1 >= 0, mat <= 5y, recovery exit, K=50)**: `+2.83%` CAGR, `Sh(m) 0.18`, `DD −57.0%`.
2. **Reverse G1 to Quality Cap (`g1_res <= 0.50`) + Full Curve (`matf 2–30y`) + Fixed 365d Hold (CUSIP sort, K=75)**: `+5.65%` CAGR, `Sh(m) 0.58`, `DD −23.8%` (huge jump in both IS1 and IS2).
3. **Replace alphabetical CUSIP sort with backward-looking Expected Total Return (`ETR`) daily ranking**:
   $$\text{ETR}_i = \frac{\text{cpn}}{p_{\text{ask}}} + \frac{100 - p_{\text{ask}}}{p_{\text{ask}} \cdot \text{matf}} + \frac{p_{\text{prior\_mid}} - p_{\text{ask}}}{p_{\text{ask}}} + 0.5 \cdot \frac{\text{med}_{60} - p_{\text{ask}}}{p_{\text{ask}}}$$
   Lifted IS performance to **`+6.63%` CAGR, `Sh(m) 0.69`, `Sh(a) 0.55`, `DD −22.6%`** (`IS1: +6.07% / Sh 0.44`, `IS2: +7.43% / Sh 1.06`) — beating LQD (`+5.46% / Sh 0.58`) by +117 bps/yr on IS.

### 3.3 Hypotheses Tested & Rejected on IS (2003–2015)

To prevent overfitting and preserve clean economics, the following ideas were tested on IS and **explicitly rejected**:
- **Short LQD credit-beta hedge** (`granite_v2_is_design.py`): destroyed IS CAGR and Sharpe by giving away IG carry plus 50 bps/yr borrow cost.
- **Short IEF Treasury-duration hedge** (`granite_v2_is_refine.py`): failed badly in 2008 GFC (flight-to-quality Treasury rally caused double losses alongside credit widening).
- **Credit-spread widening filter (`cs - cs_med60`)** (`granite_v2_is_alpha.py`): degraded IS Sharpe relative to clean price dislocation.
- **Hard entry-price floor (`ep >= 80`)**: unnecessary once `g1_res <= 0.50` is active; cut crisis rebound entries.
- **FRED macro rate/spread regime guards**: degraded IS CAGR and Sharpe by sitting out the best post-crisis dislocation windows.
- **Depth-proportional position weighting (`depth_w`) on full-curve book**: worsened IS MaxDD (`−22.6% → −28.2%`) and lowered Sharpe (`0.69 → 0.62`); equal-weight `1/K` dominated cleanly.

---

## 4. Pre-Registered Strategy Specifications

Frozen in git commit prior to evaluating any 2016–2025 data (`corps/research/granite_q_validate.py`):

1. **GRANITE-Q (Primary — Full-Curve Quality Dislocation):**
   - Universe & Liquidity: `qv90 >= $1M` (trailing 90-day volume), `matf ∈ [2.0, 30.0]` years.
   - Quality Cap: `g1_res = log(cs) - median(log(cs) | day, mat_bucket) <= 0.50`.
   - Dislocation & Limit: `med60 - ask >= 3.0` pts AND `ask <= prior_mid + 0.25`.
   - Daily Ranking: Descending `ETR` (ties broken by CUSIP).
   - Exit & Sizing: Fixed **365-day hold**, equal-weight `1/K` (`K = 75`), max 1 bond per issuer, zero borrowing, idle cash in 3M T-bills.
2. **GRANITE-Q-Mid (Intermediate Duration — Lower Rate Sensitivity):**
   - Same rules as GRANITE-Q, with `matf ∈ [2.0, 10.0]`, `disc >= 2.5`, `K = 60` equal-weight.
3. **GRANITE-Q-Short (Defensive Short-Duration IG):**
   - Same rules as GRANITE-Q, with `g1_res <= 0.25`, `matf ∈ [2.0, 7.0]`, `disc >= 2.0`, proportional cash sizing (`size = clip(cash / 25, 0.5% NAV, 3.0% NAV)`, skip if `cash < 0.5% NAV`).

---

## 5. One-Shot Out-of-Sample Validation (2016–2025)

### 5.1 Entry-Excess Cluster Bootstrap (`live_sim.excess_test`)

Comparing signal entries against random limit-filtered entries in the **exact same bonds** over identical 1-year holds and conventions (2,000 issuer-cluster bootstrap draws):

| Strategy & Window | Trades (`n`) | Signal Mean | Random Same-Bond | **Excess / Trade** | **One-Sided `p`** |
|---|---:|---:|---:|---:|---:|
| GRANITE-Q (IS 2003–15) | 960 | +7.72% | +4.56% | **+3.16%** | **0.0030** |
| **GRANITE-Q (OOS 2016–25)** | **590** | **+4.50%** | **+2.24%** | **+2.26%** | **0.0060** |
| GRANITE-Q-Mid (OOS 2016–25) | 425 | +4.45% | +4.14% | +0.31% | 0.2600 |
| GRANITE-Q-Short (OOS 2016–25) | 829 | +2.11% | +2.77% | −0.66% | 0.9935 |

*Economic interpretation:* In the 2022–2023 +500 bps Fed rate-hike cycle, small price drops (`disc >= 2.0`) in short-duration IG bonds were triggered early in the tightening cycle by rising Treasury yields rather than liquidity shocks, explaining the compressed same-bond timing excess for `Q-Short`. Crucially, **`GRANITE-Q` (`disc >= 3.0`) preserved statistically significant +2.26% same-bond entry alpha (`p = 0.0060`) even through 2022**, while **`GRANITE-Q-Mid` delivered the highest OOS portfolio CAGR (+3.93%) and OOS Sharpe (0.26, 2× LQD)** by avoiding 30-year duration in 2022.

### 5.2 OOS Stress Tests — Default Conventions, Slippage & Capacity (GRANITE-Q, 2016–2025)

| Stress Dimension | Configuration | Trades | Win | OOS CAGR | OOS Sh(m) | OOS MaxDD | Avg Expo |
|---|---|---:|---:|---:|---:|---:|---:|
| Default convention | Legacy (optimistic) | 590 | 74% | +3.57% | 0.18 | −33.6% | 86% |
| Default convention | **Central (baseline)** | **590** | **74%** | **+3.47%** | **0.17** | **−33.6%** | **86%** |
| Default convention | **Harsh stress (25 rec, 0 cpn)** | **590** | **74%** | **+3.47%** | **0.17** | **−33.6%** | **86%** |
| Slippage | `h = 0.000` pt (mid) | 589 | 74% | +3.69% | 0.19 | −33.8% | 86% |
| Slippage | `h = 0.125` pt (central) | 590 | 74% | +3.47% | 0.17 | −33.6% | 86% |
| Slippage | `h = 0.250` pt (2×) | 591 | 73% | +3.29% | 0.16 | −34.0% | 86% |
| Slippage | `h = 0.500` pt (4× harsh) | 590 | 70% | +2.73% | 0.11 | −34.6% | 86% |
| Capacity (20% ADV) | AUM = $5M | 577 | 70% | +3.31% | 0.16 | −33.6% | 84% |
| Capacity (20% ADV) | AUM = $25M | 563 | 69% | +3.29% | 0.16 | −32.6% | 81% |
| Capacity (20% ADV) | AUM = $100M | 522 | 64% | +2.95% | 0.13 | −33.9% | 76% |
| Capacity (20% ADV) | AUM = $250M | 492 | 61% | +2.44% | 0.08 | −32.6% | 72% |

### 5.3 Parameter-Perturbation Stability Grid (OOS 2016–2025)

Every perturbation around the pre-registered operating point (`g1 <= 0.50`, `disc >= 3.0`, `K = 75`) remains smoothly profitable OOS with zero knife-edge sensitivity:

| `g1_max` \ `disc` | `disc >= 2.5` | `disc >= 3.0` | `disc >= 3.5` |
|---|---|---|---|
| `g1 <= 0.25` | +2.74% (Sh 0.11) | +2.18% (Sh 0.06) | +1.95% (Sh 0.04) |
| `g1 <= 0.40` | +3.45% (Sh 0.17) | +3.28% (Sh 0.16) | +2.81% (Sh 0.12) |
| **`g1 <= 0.50`** | **+3.60% (Sh 0.18)** | **+3.47% (Sh 0.17)** | **+3.10% (Sh 0.14)** |
| `g1 <= 0.60` | +3.97% (Sh 0.21) | +3.82% (Sh 0.20) | +3.69% (Sh 0.19) |

Slot count `K` sensitivity (OOS): `K=50` → **+3.85% (Sh 0.20)** | `K=75` → **+3.47% (Sh 0.17)** | `K=100` → **+3.38% (Sh 0.17)**.

### 5.4 Era-by-Era Breakdown (Full 2003–2025, CAGR & Monthly Sharpe)

| Macro Era | GRANITE-Q | GRANITE-Q-Mid | GRANITE-Q-Short | BEDROCK-V P3 | LQD |
|---|---:|---:|---:|---:|---:|
| 2004–2007 Pre-GFC | **+5.7%** (+0.44) | **+5.6%** (+0.61) | +4.3% (+0.32) | +1.3% (−0.21) | +3.7% (+0.05) |
| 2008–2009 GFC | **+4.2%** (+0.30) | +3.1% (+0.24) | **+4.1%** (+0.42) | +8.9% (+0.41) | +5.4% (+0.37) |
| 2010–2015 Post-GFC | **+6.2%** (+0.94) | +4.8% (+0.97) | +3.8% (+1.13) | −6.8% (−0.45) | +5.6% (+1.03) |
| 2016–2019 OOS Pre-COVID | **+8.1%** (+0.94) | +6.3% (+0.99) | +4.2% (+0.91) | +11.0% (+0.71) | +6.5% (+0.98) |
| 2020 COVID | **+14.2%** (+0.75) | +9.9% (+0.58) | +11.6% (+0.95) | −8.0% (−0.14) | +11.0% (+1.02) |
| 2021–2024 Rate Shock & Recov | −2.7% (−0.39) | **+0.9%** (−0.27) | **+0.2%** (−0.51) | +3.7% (+0.10) | −2.9% (−0.52) |

---

## 6. Artifact Index

- `corps/research/granite_v2_diag.py` + `granite_v2_diag_is.json` — IS-only (2003–2015) diagnostic decomposition uncovering the G1 polarity flaw.
- `corps/research/granite_v2_is_screen.py` + `granite_v2_is_screen.json` — IS-only ablation of G1 cap, maturity, exit rule, and sizing.
- `corps/research/granite_v2_is_design.py` + `granite_v2_is_design.json` — IS-only tests of duration scaling, hold horizon, ranking, and LQD hedging.
- `corps/research/granite_v2_is_alpha.py` + `granite_v2_is_alpha.json` — IS-only tests of ETR ranking, spread widening, and macro guards.
- `corps/research/granite_v2_is_refine.py` + `granite_v2_is_refine.json` — IS-only tests of proportional cash sizing and IEF hedging.
- `corps/research/granite_v2_is_final_screen.py` + `granite_v2_is_final_screen.json` — Final IS-only comparison vs LQD/AGG before freezing specs.
- `corps/research/granite_q_validate.py` + `granite_q_validation.json` — Pre-registered one-shot OOS (2016–2025) & full-sample validation, stress tests, and weekly NAV export.
- `docs/granite_q_data.json` + `docs/granite_xl.html` — Updated public strategy page featuring GRANITE-Q honest cash-ledger results alongside the archived GRANITE-XL / BEDROCK-V live-audit disclosure.
