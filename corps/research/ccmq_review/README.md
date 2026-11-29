# CCMQ independent review (2026-11)

Scripts behind the validation table on `docs/ccmq.html`. They were run from a
scratch directory, so the hard-coded paths at the top of each script must be
pointed at your checkout and scratch folder before re-running.

1. `ccmq_indep.py`: reproduces `ccmq_validate.py`, runs random-ranking controls, regime-threshold and hold perturbations
2. `ccmq_etf.py`: same regime applied to HYG / LQD, and CCMQ regressed on timed and plain HYG
3. `ccmq_fred.py`: stale-mark (Geltner) diagnostics, and the regime rebuilt from FRED ICE OAS
4. `ccmq_plot.py`, `ccmq_pagedata.py`: chart and `docs/ccmq_data.json`
