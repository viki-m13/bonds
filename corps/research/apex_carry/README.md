# `corps/research/apex_carry` — Complete In-Sample Discovery & Live-Faithful Engine Archive

This directory contains the complete, chronologically ordered research code, live-faithful simulator, and In-Sample (`2003-01-01 .. 2015-12-31`) experiment log that produced **`APEX-CARRY`**, prior to running the single frozen Out-of-Sample (`2016-01-01 .. 2025-03-31`) validation in `corps/research/apex_carry_validate.py`.

## File Inventory & Execution Order

| File | Purpose |
| --- | --- |
| `build_corps_cache.py` | Loads all 29.67M rows / 55,545 bonds from `corps/data/panel/` + `panel_supp/` + `bond_static.parquet` and writes both the strictly air-gapped IS cache (`is_bonds.pkl`, 35,544 bonds truncated to `<= 2015-12-31` with `last_mat` recomputed strictly from `mat_date - d_is[-1]`) and `full_bonds.pkl` (55,542 bonds) to `$APEX_CACHE_DIR` (default `/tmp/corps_cache`). |
| `is_step1_diag.py` | **IS Stage 0**: Computes IS (`2003–2015`, `IS1: 2003–2009`, `IS2: 2010–2015`) passive fixed-income ETF benchmarks (`LQD`, `HYG`, `AGG`, `TLT`, `IEF`, `SHY`, `VCSH`, `JNK`) and empirical 1-year ask-to-bid return anatomy across 37,147 sampled IS institutional trades binned by `cs`, `matf`, `mid_prev`, `tr60`, `ba60`, `vol90`, and `amt_out`. |
| `build_is_events_fast.py` | **IS Event Cache Builder**: Vectorized builder generating `is_events_v2.pkl` (8,070,014 strictly causal `<= t-1` candidate entry observations across 3,273 IS trading days), enriched with `CUSIP6` sibling-bond complex features (`imin_px`, `itr60`, `idc60`, `ics`, `iobs`) computed strictly prior to entry day (`side='left'`). |
| `is_live_engine.py` | **Live-Faithful Corporate Bond Cash-Ledger Simulator**: `$10M` AUM cash ledger (zero leverage, 3M T-bill `DGS3MO` on idle cash), `20%` daily TRACE dealer-volume (`dvolume`) participation caps on entry and multi-print volume-sliced dealer-bid exits (`p_px`, up to 20 slices), square-root market impact `h + impact * sqrt(q / dvol)`, true FISD coupons (`cpn_true`) with default breach cutoff, 2-day lagged FRED macro state grid, zero future-bid lookahead (`stale` / `gone_mat` / `gone_par` / `gone_low` waterfall under both `central` and `stress` conventions), and simultaneous Bid-mark + Mid-mark + Geltner-unsmoothed Sharpe reporting. |
| `is_exp1_baselines_and_pillars.py` | **IS Experiment 1 (`P0`–`P5b`)**: Systematic pillar-by-pillar buildup on `$10M` AUM (`K=30`, `impact=1.0`), testing random institutional baseline (`P0`), naive raw YTW trap (`P1a`: `-3.24%` CAGR, `-64.61%` MaxDD), volatility-scaled spread (`P1b`), momentum (`P2a`), sibling curve RV (`P2b`), quote-markup ceiling (`P3a`–`P3b`), profit-taking horizons (`P4a`–`P4b`), and FRED macro regime (`P5a`–`P5b`). |
| `is_exp2_mechanisms.py` | **IS Experiment 2 (`F1`–`F5`, `QB`, `CS`, `MOM`, `REG`, `HOLD`, `SLOTS`)**: Systematic exploration of alpha mechanisms (carry+mom, healthy dip, pull-to-par discount `<100` vs `<97`, barbell), dealer quote-markup sensitivity (`+99` down to `-0.30` pt), OAS & momentum cutoffs, macro regime exit vs entry-only gating, holding horizons (`180d`–`455d`), and slot counts (`K=40..120`). |
| `is_exp3_alpha_lab.py` | **IS Experiment 3 (`S1`–`S11` across `60d`, `120d`, `240d`, `365d`)**: Cross-sectional decile spread and Information Ratio anatomy across 45,077 live-priced IS trades, uncovering (1) 60d spread *tightening* (`-dc60`) beating widening by `+301 bps` at 365d, (2) 20d macro rate+OAS catch-up (`S8: rmac20 - t20`) hitting `+6.32%` / IR `0.492`, (3) sibling complex lag (`S3: itr60 - t20`) hitting `+6.24%` / IR `0.514`, and (4) `60d` turnover failing net of bid-ask (`-0.05%` unconditional mean). |
| `is_exp4_composite_discovery.py` | **IS Experiment 4 (`C1`–`C8`)**: Orthogonal composite signal buildup (`C1_net_carry_only` achieving `1.20` monthly Sharpe, `0.85` Geltner Sharpe, `-10.38%` MaxDD, `90.4%` win rate at `84.3%` exposure; exposing the idle-cash drag when `len(open_pos) < K` caps position count under `20%` volume participation caps). |
| `is_final_select.py` | **IS Experiment 5 (`S1`–`S8`)**: Final IS specification screen decoupling `max_positions = 110` from target slot `NAV / K` (`K = 50`) for ~99.8% capital deployment, selecting **`S5_hold365_full_deploy` (`APEX-CARRY`)** (`+6.82%` Bid CAGR, `1.14` Sharpe, `0.93` Geltner Sharpe, `-13.13%` MaxDD; `+6.41%` / `1.03` Sharpe under `stress` + `impact=1.0`). |
| `is_discovery_results.json` | Machine-readable archive of every IS benchmark, rejected hypothesis, and admitted experiment from Stages 0–5. |

## Reproducing Everything From Scratch

```bash
# 1. Build IS-firewalled and Full OSBAP caches (~28s)
python corps/research/apex_carry/build_corps_cache.py

# 2. (Optional) Re-run any individual IS discovery stage on <= 2015-12-31 data
python corps/research/apex_carry/is_step1_diag.py
python corps/research/apex_carry/build_is_events_fast.py
python corps/research/apex_carry/is_exp1_baselines_and_pillars.py
python corps/research/apex_carry/is_exp2_mechanisms.py
python corps/research/apex_carry/is_exp3_alpha_lab.py
python corps/research/apex_carry/is_exp4_composite_discovery.py
python corps/research/apex_carry/is_final_select.py

# 3. Run the frozen pre-registered IS + OOS + Full validation suite (~42s cached, ~3m cold)
python corps/research/apex_carry_validate.py
```

See [`APEX_CARRY_RESEARCH.md`](../../../APEX_CARRY_RESEARCH.md) at the repository root for the full mathematical specification, audit findings, and complete IS + OOS results tables.
