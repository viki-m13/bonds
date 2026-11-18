# BEDROCK-V / GRANITE-XL — live-realism audit (2026-11)

*Mandate: review the GRANITE / BEDROCK corporate-bond strategy against the data,
download more if needed, improve it, and validate it carefully enough to know
whether it would perform live, net of everything, as modeled.*

## Verdict in one paragraph

**The entry signal is real; the published book returns are not achievable.**
BEDROCK-V's dislocation entries beat random entries in the same bonds by
**+5 to +6% per 1-year hold** under every set of conventions tested,
including the harshest (p<0.0001, IS and OOS). But the published **+13% OOS
CAGR** (live replay) and +16–18% pipeline CAGR were produced by a NAV
construction that a live book cannot replicate, plus two data-handling biases.
Rebuilt as a real cash-ledger book (fixed position sizes, idle cash in
T-bills, no free rebalancing at mid), with honest handling of bonds that
leave the OSBAP panel and no coupons on defaulted bonds, BEDROCK-V earns
**≈ +1 to +2% CAGR OOS with −45 to −55% max drawdown**. The best
pre-registered fix, a plain 1-year hold that replaces the recovery exit,
passed its IS screen and its single OOS look. It roughly doubles that to
**+2.6 to +4.3% OOS CAGR with −40% maxDD** (annual Sharpe ~0.1–0.2).
**That is not a strategy to run with capital at the modeled expectations.**
The +13% figure should be retired.

---

## 1. Data downloaded (committed)

The free OSBAP stage-1 source (`stage1_osbap_0k_volume_2025.zip`, 1.8 GB)
carries fields the original panel build dropped. New, committed:

| file | contents |
|---|---|
| `corps/data/bond_static.parquet` | per bond: **true coupon** (FISD coupon-payment steps), **exact maturity date**, amount outstanding, first/last panel day, exact years-to-maturity at the last row |
| `corps/data/panel_supp/supp_YYYY.parquet` | per bond-day: exact years to maturity, **trade count**, dollar volume, cumulative accrual |
| `corps/scripts/build_osbap_supp.py`, `corps/research/augment5_supp.py` | build + cache attach |

Checks: the recovered coupons from the previous audit (`coupon_inv`) agree
with the true coupons to a median absolute error of **0.06 pt**, so that
audit's real-coupon correction is confirmed. The YTW proxy was off by 1.03 pt
MAE. **No fresher data exists publicly**: the public OSBAP file still ends
2025-03-31. The maintainers' changelog shows internal WRDS runs through
2025-11, but they have not been released. A truly fresh OOS was therefore not
possible.

The source's data report also documents the filters behind two of the
findings below. OSBAP **drops every bond-day with ≤1 year to maturity** and
**every bond without a valid S&P/Moody's rating** (ratings are often withdrawn
after default). Defaulted bonds with a D rating stay in the panel.

## 2. Reproduction

`bedrock_v_final.py` reproduces the published BEDROCK-V numbers exactly from
a freshly rebuilt cache (pipeline full +18.07% / 1.04; live replay OOS +13.32%
/ 0.73, n=3,056). The problems below are not reproduction errors. They come
from modeling conventions.

## 3. Findings, ranked by impact

### F1 (dominant). The NAV was a daily-rebalanced book marked at noisy mids

`engine2.mtm_nav` re-weights the book **every day** across all open positions
(equal or depth weights renormalized) and marks positions at the day's VWAP
mid. That has two consequences:

* **Implicit free rebalancing on noisy, mean-reverting marks** (the
  Blume–Stambaugh effect). When a stale or noisy print drops, the renormalized
  NAV "buys" it at the mark; the bounce books a return no one could trade.
  Same fills, same per-trade returns: **+10.9% CAGR on real mid marks vs
  +2.2% when interior marks are replaced by a straight line from fill to
  fill.** The ~8.7 pp gap is a measurement artifact.
* **Implicit leverage and perfect capital use.** The renormalized NAV is
  always 100% invested in whatever is open. Early in 2003, or in a quiet
  year, 5 positions carry the whole NAV. In a crisis, 400 positions share
  it, and every new entry is funded by selling the others at mid for free.

A live book can't do either. `corps/research/live_sim.py` rebuilds the book as
a cash ledger. Target K positions, each entry sized at NAV/K × depth weight
and taken only if cash covers it. Positions drift with their own marks. Idle
cash earns the 3M T-bill. Exits return cash. Verified against a hand
calculation to 1e-7.

With the **original** (lenient) coupon and exit conventions, the cash book
earns only **+3.8 to +4.4% CAGR**, vs +10.9% for the renormalized NAV on the
same candidates (K=100–200, h=1/8 pt).

Capital timing adds to this. When cash is scarce, a first-come book buys the
**first** days of each dislocation wave, which are the falling knives, and
misses the deeper, better entries later in the wave. The cash book's per-trade
mean (+2.9%) is about half the unconstrained per-trade mean (+5.4%) on
identical candidates.

### F2. Bonds that leave the panel kept earning coupons

When a holding drops out of OSBAP before its exit, the old engine priced the
exit at the last bid but dated it **entry + 455 days**, crediting up to a year
of coupon on a bond it could no longer see. Fill breakdown (live replay):

| exit kind | n | mean/trade (central conv.) | meaning |
|---|--:|--:|---|
| normal (recovery hit) | 3,994 | +11.9% | |
| stale in panel (455d) | 1,475 | −7.7% | |
| gone, ≤1.1y maturity | 148 | −9.7% | index-exclusion truncation (predictable) |
| gone at ≥95 | 140 | +9.5% | call / tender |
| gone below 95 | 264 | large losses | default + rating withdrawal / exchange (not predictable) |

Dating these exits correctly: renormalized OOS CAGR **+13.3% → +9.6%**.

### F3. Phantom coupons on defaulted bonds

OSBAP prices are **clean**, and the engine adds daily coupon accrual. A
defaulted bond trades flat and pays nothing. Buying a bond at 30 with an 8%
coupon credited ~27%/yr of carry that does not exist, and depth weights
doubled the size of exactly those positions. Ratings are excluded from the
public data, so default is proxied by the mid trading below 40:

| conventions | renorm NAV OOS | cash K=100 OOS | cash K=200 OOS | 1y entry excess OOS |
|---|--:|--:|--:|--:|
| legacy (coupon always, panel exits at last bid) | +9.6% | +3.8% | +4.1% | **+5.35%** p<1e-4 |
| **central** (coupon stops at first mid<40; unexplained low exits = min(bid, 40)) | +8.6% | −0.4% | +1.3% | **+5.05%** p<1e-4 |
| stress (no coupon if ever <40; 50% haircut on unexplained exits) | +3.3% | −5.8% | −2.1% | **+4.67%** p<1e-4 |

(The cash books include h = 1/8 pt slippage per side.)

**The excess column barely moves; the absolute columns collapse.** The signal
selects better entries than random within the same bonds. But the bonds it
fishes in (short-dated paper that has just dislocated by ≥3 pts) carry
default losses and low honest carry, so beating them is not enough to make
money.

### F4. Execution and capacity (secondary)

* **Limit fills.** The day's ask VWAP sits on average **1.25 pt** (median
  0.59) below the "prior mid + 0.25" limit. Assuming a passive limit fills
  *at* the limit is the worst case and costs another ~1.5 pp CAGR. RFQ
  execution near the ask print is the realistic middle.
* **Alpha concentrates in thin bonds.** Mean/trade is +12.3% when the entry
  day's TRACE volume is under $0.1mm, vs +4.9% above $2mm. At 20%
  participation, the share of fills that stay feasible falls steadily from
  $25mm to $250mm AUM (`live_audit.json` §4).
* **Single-print entries** (trade count = 1, 12% of fills) earn +6.7%,
  in line with the rest. The signal is not a one-trade artifact.

## 4. Improvement screen (pre-registered, honest simulator)

All rules ran on central conventions with a cash ledger and h = 1/8.
Candidates were restricted to IS entry dates for selection.
Script: `corps/research/live_improve.py`.

| rule | IS K=100 CAGR / Sh(m) / DD | IS K=200 CAGR / Sh(m) / DD | IS verdict |
|---|---|---|---|
| baseline BEDROCK-V | +2.26% / 0.14 / −50% | +0.90% / 0.03 / −43% | |
| P1 pace ≤25 entries / 30d | +1.64% / 0.09 | −0.78% / −0.13 | reject |
| P2 time stop 270d | −1.59% / −0.13 | −1.56% / −0.19 | reject |
| **P3 plain 1y hold** | **+2.74% / 0.17** / −58% | **+3.88% / 0.27** / −47% | **admit** |
| P4 skip ask < 70 | −0.85% / −0.15 | −0.80% / −0.18 | reject |
| P5 depth ≥ 6 pts | −1.40% / −0.11 | −1.50% / −0.16 | reject |

**Single OOS look (2016–2023 entries), P3 vs baseline:**

| | K=100 | K=200 |
|---|---|---|
| baseline | +1.12% CAGR / Sh(m) 0.04 / DD −53% | +1.67% / 0.06 / −46% |
| **P3 plain 1y hold** | **+2.60% / 0.11 / −42%** | **+4.31% / 0.23 / −40%** |

P3 is a genuine, OOS-confirmed improvement. It stops selling winners early and
keeping losers, and it removes the dependence on a mid-price trigger. It
replaces the recovery exit in any future work. It does not rescue the strategy.

## 5. Live planning numbers (replace all earlier ones)

| | published | **honest (this audit)** |
|---|---|---|
| CAGR | +13% OOS (replay), +16.7% (pipeline) | **+1 to +4% OOS** (P3, K=100–200, central conventions); up to ~+4–5% under lenient conventions; negative under stress |
| maxDD | −40% | **−40 to −55%** |
| Sharpe (annual) | ~0.5 | **~0.0–0.2** |
| entry alpha vs same-bond random entry | +7.3% | **+4.7 to +5.4% per 1y hold** (robust) |

Context: the repo's own LQD total-return benchmark is ≈ +4.6% CAGR with a
−25% maxDD over 2002–25. The honest BEDROCK-V book does not beat passive IG
credit on either axis.

## 6. What to do with it

1. **Do not deploy capital on the +13% / +16.7% numbers.** The GRANITE-XL
   page's BEDROCK-V section now carries this warning.
2. **The usable asset is the entry signal, not the book.** It reliably
   identifies bonds trading ~5% cheap to their own future 1-year path. That
   suits (a) an **execution overlay** for a credit allocator who already
   wants to own a bond (buy it on a dislocation day instead of a random day),
   or (b) a **hedged relative-value book** (long dislocated bond, short
   issuer siblings or a credit ETF) that strips the default and beta losses
   F3 exposes. Neither is built here. Both need ratings or default data,
   which the public OSBAP file excludes.
3. **Any future corporate backtest in this repo must use `live_sim.py`**
   (cash ledger, honest panel exits, default-aware coupons), not
   `engine2.mtm_nav`. The renormalized NAV overstates returns by multiples
   on illiquid bonds. The same caution applies to the KEYSTONE-XL muni pages,
   which use the same NAV construction. They have not been re-audited here.

## 7. Files

* `corps/research/live_sim.py` — cash-ledger simulator, convention switches, hold-matched excess test
* `corps/research/live_audit.py` → `live_audit.json` — friction walk (exit dates → default coupons → cash book → slippage/limit → capacity)
* `corps/research/live_audit2.py` → `live_audit2_v.json` — convention sensitivity grid incl. entry-excess tests
* `corps/research/live_improve.py` → `live_improve_is.json`, `live_improve_oos.json` — pre-registered improvement screen + single OOS look
* `corps/scripts/build_osbap_supp.py`, `corps/research/augment5_supp.py`, `corps/data/bond_static.parquet`, `corps/data/panel_supp/`

Reproduce: rebuild the cache (`engine2.py build` → `augment_cache.py` →
`augment4_coupon.py` → `augment5_supp.py`), then run the three audit scripts.
