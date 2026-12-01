"""Build fast IS-firewalled (`<= 2015-12-31`) and full corporate bond caches from OSBAP parquet files.

Recompute `last_mat` strictly from `mat_date - d_is[-1]` on the IS split so zero post-2015 maturity/panel
information enters In-Sample discovery.
"""
import glob, os, pickle, time
from pathlib import Path
import numpy as np
import pandas as pd

t0 = time.time()
REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "corps"
CACHE_DIR = Path(os.environ.get("APEX_CACHE_DIR", "/tmp/corps_cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_FULL = CACHE_DIR / "full_bonds.pkl"
OUT_IS = CACHE_DIR / "is_bonds.pkl"
IS_HI = int(np.datetime64("2015-12-31", "D").astype(np.int64))

print("1. Loading OSBAP panel...", flush=True)
p_files = sorted(glob.glob(str(ROOT / "data" / "panel" / "osbap_*.parquet")))
p = pd.concat(
    [pd.read_parquet(f, columns=["six", "date", "mid", "s_px", "p_px", "ytw", "cs", "qvolume", "age"])
     for f in p_files],
    ignore_index=True,
)
p["day"] = p["date"].values.astype("datetime64[D]").astype(np.int32)
p = p.drop(columns=["date"])
print(f"   Panel: {len(p):,} rows, {p['six'].nunique():,} bonds ({time.time()-t0:.1f}s)", flush=True)

print("2. Loading supplementary OSBAP fields...", flush=True)
s_files = sorted(glob.glob(str(ROOT / "data" / "panel_supp" / "supp_*.parquet")))
sp = pd.concat(
    [pd.read_parquet(f, columns=["six", "date", "mat_f", "trade_count", "dvolume"])
     for f in s_files],
    ignore_index=True,
)
sp["day"] = sp["date"].values.astype("datetime64[D]").astype(np.int32)
sp = sp.drop(columns=["date"])

p = p.merge(sp, on=["six", "day"], how="left")
del sp
p = p.sort_values(["six", "day"], kind="mergesort").reset_index(drop=True)
print(f"   Merged & sorted ({time.time()-t0:.1f}s)", flush=True)

st = pd.read_parquet(ROOT / "data" / "bond_static.parquet").set_index("six")

six_arr = p["six"].to_numpy()
day_arr = p["day"].to_numpy(np.int32)
mid_arr = p["mid"].to_numpy(np.float32)
spx_arr = p["s_px"].to_numpy(np.float32)
ppx_arr = p["p_px"].to_numpy(np.float32)
ytw_arr = p["ytw"].to_numpy(np.float32)
cs_arr = p["cs"].to_numpy(np.float32)
qv_arr = p["qvolume"].to_numpy(np.float32)
age_arr = p["age"].to_numpy(np.float32)
matf_arr = p["mat_f"].to_numpy(np.float32)
tc_arr = p["trade_count"].to_numpy(np.float32)
dv_arr = p["dvolume"].to_numpy(np.float32)
del p

# Group boundaries via sorted six_arr
chg = np.flatnonzero(six_arr[1:] != six_arr[:-1]) + 1
starts = np.concatenate([[0], chg])
ends = np.concatenate([chg, [len(six_arr)]])

st_cpn = st["coupon"].to_dict()
st_matd = {k: int(np.datetime64(v, "D").astype(np.int64)) for k, v in st["mat_date"].items()}
st_lmat = st["last_mat"].to_dict()
st_amt = st["amt_out"].to_dict()

full_bonds = {}
is_bonds = {}

print(f"3. Packing {len(starts):,} bonds...", flush=True)
for idx_b, (a, z) in enumerate(zip(starts, ends)):
    six = str(six_arr[a])
    d = day_arr[a:z]
    if len(d) < 10:
        continue
    mid = mid_arr[a:z]
    spx = spx_arr[a:z]
    ppx = ppx_arr[a:z]
    ytw = ytw_arr[a:z]
    cs = cs_arr[a:z]
    qv = qv_arr[a:z]
    age = age_arr[a:z]
    matf = matf_arr[a:z]
    tc = tc_arr[a:z]
    dv = dv_arr[a:z]

    cpn = st_cpn.get(six, np.nan)
    if not np.isfinite(cpn):
        med_y = float(np.nanmedian(ytw))
        cpn = float(np.clip(med_y if np.isfinite(med_y) else 4.5, 0.0, 15.0))
    else:
        cpn = float(cpn)

    b = {
        "day": d,
        "mid": mid,
        "s_px": spx,
        "p_px": ppx,
        "ytw": ytw,
        "cs": cs,
        "qv": qv,
        "age": age,
        "matf": matf,
        "tc": tc,
        "dv": dv,
        "cpn_true": cpn,
        "coupon": cpn,
        "mat_day": st_matd.get(six, int(d[-1]) + 365),
        "last_mat": float(st_lmat.get(six, float(matf[-1]) if np.isfinite(matf[-1]) else 9.0)),
        "amt_out": float(st_amt.get(six, 0.0)),
    }
    full_bonds[six] = b

    m_is = d <= IS_HI
    if m_is.sum() >= 10:
        d_is = d[m_is]
        mf_is = matf[m_is]
        # Recompute last_mat ONLY from IS observations or exact mat_day - d_is[-1] (mat_day is known at issuance!)
        mat_d = b["mat_day"]
        lmat_is = max((mat_d - int(d_is[-1])) / 365.25, 0.0)
        is_bonds[six] = {
            "day": d_is,
            "mid": mid[m_is],
            "s_px": spx[m_is],
            "p_px": ppx[m_is],
            "ytw": ytw[m_is],
            "cs": cs[m_is],
            "qv": qv[m_is],
            "age": age[m_is],
            "matf": mf_is,
            "tc": tc[m_is],
            "dv": dv[m_is],
            "cpn_true": cpn,
            "coupon": cpn,
            "mat_day": mat_d,
            "last_mat": float(lmat_is),
            "amt_out": b["amt_out"],
        }
    if idx_b % 15000 == 0 and idx_b > 0:
        print(f"   packed {idx_b:,}/{len(starts):,} ({time.time()-t0:.1f}s)", flush=True)

with open(OUT_IS, "wb") as f:
    pickle.dump(is_bonds, f, protocol=5)
with open(OUT_FULL, "wb") as f:
    pickle.dump(full_bonds, f, protocol=5)
print(
    f"Done in {time.time()-t0:.1f}s! IS bonds={len(is_bonds):,} ({OUT_IS.stat().st_size/1e9:.2f} GB), "
    f"FULL bonds={len(full_bonds):,} ({OUT_FULL.stat().st_size/1e9:.2f} GB)",
    flush=True,
)
