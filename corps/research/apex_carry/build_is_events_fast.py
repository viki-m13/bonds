"""Fast vectorized builder for strictly causal (<= t-1) IS-only event & issuer complex cache.
STRICT FIREWALL: Uses ONLY /tmp/corps_cache/is_bonds.pkl (<= 2015-12-31).
"""
import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

t0 = time.time()
REPO = Path(__file__).resolve().parents[3]
CACHE_DIR = Path(os.environ.get("APEX_CACHE_DIR", "/tmp/corps_cache"))
sys.path.insert(0, str(REPO / "corps" / "research"))
import engine2 as e2

IS_LO = e2.D("2003-01-01")
IS_HI = e2.D("2015-12-31")

with open(CACHE_DIR / "is_bonds.pkl", "rb") as f:
    bonds = pickle.load(f)

assert max(int(b["day"][-1]) for b in bonds.values()) <= IS_HI, "OOS leak!"

COLS = [
    "ep", "dv_ed", "mp", "yp", "cp", "mfp", "agep", "cpn", "amt",
    "v90", "rv90", "t20", "t60", "t120", "dc60", "ba", "n90", "dv60",
    "imin_px", "itr60", "idc60", "ics", "iobs"
]

print(f"1. Vectorized per-bond causal features on {len(bonds):,} IS bonds...", flush=True)
six_list = list(bonds.keys())
iss_obs = {}
cand_raw = []

for b_id, six in enumerate(six_list):
    b = bonds[six]
    day = b["day"]
    n = len(day)
    mid = b["mid"].astype(np.float64)
    spx = b["s_px"].astype(np.float64)
    ppx = b["p_px"].astype(np.float64)
    ytw = b["ytw"].astype(np.float64) / 100.0
    cs = b["cs"].astype(np.float64)
    matf = b["matf"].astype(np.float64)
    age = b["age"].astype(np.float64)
    dv = np.nan_to_num(b["dv"].astype(np.float64), nan=0.0)

    idx_dt = pd.to_datetime(day, unit="D")
    s_mid = pd.Series(mid, index=idx_dt)
    med20 = s_mid.rolling("20D", min_periods=3).median().to_numpy()
    med60 = s_mid.rolling("60D", min_periods=5).median().to_numpy()
    med120 = s_mid.rolling("120D", min_periods=8).median().to_numpy()
    vol90 = s_mid.rolling("90D", min_periods=5).std().to_numpy() / np.maximum(med60, 1.0)
    rvol90 = s_mid.pct_change().rolling("90D", min_periods=5).std().to_numpy()

    cs60 = pd.Series(cs, index=idx_dt).rolling("60D", min_periods=5).median().to_numpy()
    dcs60 = cs - cs60

    hs_day = np.where(
        np.isfinite(spx) & np.isfinite(ppx),
        np.maximum(spx - ppx, 0.0),
        np.where(
            np.isfinite(spx) & np.isfinite(mid),
            2.0 * np.maximum(spx - mid, 0.0),
            np.where(np.isfinite(ppx) & np.isfinite(mid), 2.0 * np.maximum(mid - ppx, 0.0), np.nan),
        ),
    )
    ba60 = pd.Series(hs_day, index=idx_dt).rolling("60D", min_periods=3).median().to_numpy()

    cdv = np.concatenate([[0.0], np.cumsum(dv)])
    j60 = np.searchsorted(day, day - 60, side="left")
    j90 = np.searchsorted(day, day - 90, side="left")
    idx_self = np.arange(n)
    n90_incl = (idx_self - j90 + 1)
    dv60_incl = (cdv[idx_self + 1] - cdv[j60]) / np.maximum(idx_self - j60 + 1, 1)

    tr20 = (mid - med20) / np.maximum(med20, 1.0)
    tr60 = (mid - med60) / np.maximum(med60, 1.0)
    tr120 = (mid - med120) / np.maximum(med120, 1.0)

    iss = six[:6]
    ok_iss = np.isfinite(mid) & np.isfinite(tr60) & np.isfinite(cs)
    if ok_iss.any():
        iss_obs.setdefault(iss, []).append((
            day[ok_iss],
            mid[ok_iss].astype(np.float32),
            tr60[ok_iss].astype(np.float32),
            np.nan_to_num(dcs60[ok_iss], nan=0.0).astype(np.float32),
            cs[ok_iss].astype(np.float32),
        ))

    # Vectorized candidate rows i >= 5 where s_px[i] is finite in IS
    ci = np.flatnonzero(np.isfinite(spx) & (day >= IS_LO) & (day <= IS_HI))
    ci = ci[ci >= 5]
    if len(ci) == 0:
        continue
    ip = ci - 1
    ed_v = day[ci]
    ok = (
        ((ed_v - day[ip]) <= 14)
        & (n90_incl[ip] >= 5)
        & np.isfinite(mid[ip]) & (mid[ip] >= 45.0) & (mid[ip] <= 135.0)
        & np.isfinite(ytw[ip])
        & np.isfinite(cs[ip]) & (cs[ip] >= 0.002) & (cs[ip] <= 0.35)
        & np.isfinite(matf[ip]) & (matf[ip] >= 1.2) & (matf[ip] <= 40.0)
        & np.isfinite(vol90[ip]) & np.isfinite(tr60[ip])
    )
    if not ok.any():
        continue
    ci = ci[ok]
    ip = ip[ok]
    ed_v = ed_v[ok]
    m_cnt = len(ci)

    rv_v = np.where(np.isfinite(rvol90[ip]), rvol90[ip], vol90[ip])
    t20_v = np.where(np.isfinite(tr20[ip]), tr20[ip], tr60[ip])
    t120_v = np.where(np.isfinite(tr120[ip]), tr120[ip], tr60[ip])
    dc60_v = np.nan_to_num(dcs60[ip], nan=0.0)
    ba_v = np.where(np.isfinite(ba60[ip]), ba60[ip], 0.80)
    age_v = np.where(np.isfinite(age[ip]), age[ip], 2.0)

    F_b = np.empty((m_cnt, 23), dtype=np.float32)
    F_b[:, 0] = spx[ci]
    F_b[:, 1] = dv[ci]
    F_b[:, 2] = mid[ip]
    F_b[:, 3] = ytw[ip]
    F_b[:, 4] = cs[ip]
    F_b[:, 5] = matf[ip]
    F_b[:, 6] = age_v
    F_b[:, 7] = float(b["cpn_true"]) / 100.0
    F_b[:, 8] = float(b["amt_out"])
    F_b[:, 9] = vol90[ip]
    F_b[:, 10] = rv_v
    F_b[:, 11] = t20_v
    F_b[:, 12] = tr60[ip]
    F_b[:, 13] = t120_v
    F_b[:, 14] = dc60_v
    F_b[:, 15] = ba_v
    F_b[:, 16] = n90_incl[ip]
    F_b[:, 17] = dv60_incl[ip]
    cand_raw.append((b_id, iss, ed_v, F_b))

    if (b_id + 1) % 10000 == 0:
        print(f"   {b_id+1:,}/{len(six_list):,} ({time.time()-t0:.1f}s)", flush=True)

print(f"2. Building daily issuer rolling lookup ({len(iss_obs):,} issuers)...", flush=True)
iss_daily = {}
for iss, chunks in iss_obs.items():
    if len(chunks) == 1:
        d_c, m_c, tr_c, dc_c, cs_c = chunks[0]
    else:
        d_c = np.concatenate([c[0] for c in chunks])
        m_c = np.concatenate([c[1] for c in chunks])
        tr_c = np.concatenate([c[2] for c in chunks])
        dc_c = np.concatenate([c[3] for c in chunks])
        cs_c = np.concatenate([c[4] for c in chunks])
        ord_i = np.argsort(d_c, kind="mergesort")
        d_c, m_c, tr_c, dc_c, cs_c = d_c[ord_i], m_c[ord_i], tr_c[ord_i], dc_c[ord_i], cs_c[ord_i]

    # Cumulative sums + unique-day rolling 30D min for O(log M) vectorized queries
    csum_tr = np.concatenate([[0.0], np.cumsum(tr_c, dtype=np.float64)])
    csum_dc = np.concatenate([[0.0], np.cumsum(dc_c, dtype=np.float64)])
    csum_cs = np.concatenate([[0.0], np.cumsum(cs_c, dtype=np.float64)])

    # Collapse per unique day for fast rolling 30D min
    chg = np.flatnonzero(d_c[1:] != d_c[:-1]) + 1
    u_starts = np.concatenate([[0], chg])
    u_d = d_c[u_starts]
    u_min = np.minimum.reduceat(m_c, u_starts)
    rmin30 = pd.Series(u_min, index=pd.to_datetime(u_d, unit="D")).rolling("30D", min_periods=1).min().to_numpy(np.float32)

    iss_daily[iss] = (d_c, csum_tr, csum_dc, csum_cs, u_d, rmin30)
del iss_obs

print(f"3. Vectorized issuer enrichment & sorting ({len(cand_raw):,} active bonds)...", flush=True)
ed_chunks = []
bid_chunks = []
F_chunks = []

for b_id, iss, ed_v, F_b in cand_raw:
    rec = iss_daily.get(iss)
    if rec is not None:
        d_c, csum_tr, csum_dc, csum_cs, u_d, rmin30 = rec
        ia = np.searchsorted(d_c, ed_v - 30, side="left")
        iz = np.searchsorted(d_c, ed_v, side="left")
        cnt = iz - ia
        has = cnt > 0
        safe_cnt = np.maximum(cnt, 1)
        F_b[:, 19] = np.where(has, (csum_tr[iz] - csum_tr[ia]) / safe_cnt, F_b[:, 12])
        F_b[:, 20] = np.where(has, (csum_dc[iz] - csum_dc[ia]) / safe_cnt, F_b[:, 14])
        F_b[:, 21] = np.where(has, (csum_cs[iz] - csum_cs[ia]) / safe_cnt, F_b[:, 4])
        F_b[:, 22] = cnt.astype(np.float32)

        uk = np.searchsorted(u_d, ed_v, side="left") - 1
        ok_u = (uk >= 0) & ((ed_v - u_d[np.maximum(uk, 0)]) <= 30)
        F_b[:, 18] = np.where(ok_u, rmin30[np.maximum(uk, 0)], F_b[:, 2])
    else:
        F_b[:, 18] = F_b[:, 2]
        F_b[:, 19] = F_b[:, 12]
        F_b[:, 20] = F_b[:, 14]
        F_b[:, 21] = F_b[:, 4]
        F_b[:, 22] = 0.0

    ed_chunks.append(ed_v)
    bid_chunks.append(np.full(len(ed_v), b_id, dtype=np.int32))
    F_chunks.append(F_b)

del cand_raw, iss_daily
ed_all = np.concatenate(ed_chunks)
bid_all = np.concatenate(bid_chunks)
F_all = np.vstack(F_chunks)
del ed_chunks, bid_chunks, F_chunks

ord_d = np.argsort(ed_all, kind="mergesort")
ed_all = ed_all[ord_d]
bid_all = bid_all[ord_d]
F_all = F_all[ord_d]

chg_d = np.flatnonzero(ed_all[1:] != ed_all[:-1]) + 1
day_starts = np.concatenate([[0], chg_d]).astype(np.int32)
day_ends = np.concatenate([chg_d, [len(ed_all)]]).astype(np.int32)
u_days = ed_all[day_starts]

out = {
    "six_list": six_list,
    "cols": COLS,
    "u_days": u_days,
    "day_starts": day_starts,
    "day_ends": day_ends,
    "bid": bid_all,
    "F": F_all,
}
out_p = CACHE_DIR / "is_events_v2.pkl"
with open(out_p, "wb") as f:
    pickle.dump(out, f, protocol=5)
print(f"Done in {time.time()-t0:.1f}s! {len(ed_all):,} causal IS candidates across {len(u_days):,} days ({out_p.stat().st_size/1e9:.2f} GB).", flush=True)
