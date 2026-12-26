"""docs/stack_data.json: every chart series and number shown on docs/stack.html."""
import json; from sim import *; from cef import st as cst
nav, T = pd.read_pickle(os.environ["V3_CACHE"] + "/stack_tr.pkl"); H = Path(__file__).parent; J = lambda n: json.loads((H / n).read_text())
def etf(t): e = pd.read_csv(REPO / f"data/etfs/{t}.csv"); return pd.Series(e.Close.values, pd.to_datetime(e.Date))
out = {"charts": {}, "years": {}, "bench": {}}; Y = {}
for key, nm in (("is", "IS 2003-15"), ("oos", "2016-01..2025-11")):
    d = {k: pd.Series(nav[k, nm]["nav"], pd.to_datetime(nav[k, nm]["day"], unit="D")) for k in ("STACK", "STACK-1x", "CCMQ-L")}; ix = d["STACK"].index
    for t in ("HYG",): s = etf(t).reindex(ix, method="ffill"); f = s.first_valid_index(); d[t] = s / s[f] * d["CCMQ-L"][f]
    for k, s in d.items():
        y = s.resample("YE").last(); y = pd.concat([s.iloc[:1].rename({s.index[0]: pd.Timestamp(f"{s.index[0].year-1}-12-31")}), y]).pct_change(fill_method=None).dropna(); Y.setdefault(k, {}).update({i.year: round(v * 100, 1) for i, v in y.items() if not (k == "HYG" and i.year < 2008)})
    w = pd.DataFrame(d).resample("W-FRI").last(); out["charts"][key] = {"d": [i.strftime("%Y-%m-%d") for i in w.index]} | {k: [None if not np.isfinite(v) else round(float(v), 4) for v in w[k]] for k in w}
    if key == "oos":
        n = d["HYG"] / d["HYG"].iloc[0]; r = dict(day=nav["STACK", nm]["day"], nav=n.to_numpy(), expo=np.ones(len(n)), rf=nav["STACK", nm]["rf"]); q = stats(r); a = n["2024-12-31":]; out["bench"]["HYG"] = {k: float(q[k]) for k in ("cagr", "sh", "dd")} | {"y25": float(a.iloc[-1] / a.iloc[0] - 1)}
w = (1 + T["2005":]).cumprod().resample("W-FRI").last(); out["charts"]["sleeve"] = {"d": [i.strftime("%Y-%m-%d") for i in w.index], "Fund sleeve": [round(float(v), 4) for v in w]}
Y["Fund sleeve"] = {y: round(((1 + T[str(y)]).prod() - 1) * 100, 1) for y in range(2005, 2027)}; out["years"] = Y; out["phase"], out["val"], out["hold"] = J("stack_phase.json"), J("stack_val.json"), J("stack_holdout.json")
(REPO / "docs/stack_data.json").write_text(json.dumps(out, separators=(",", ":"))); P = out["phase"]
for k in ("STACK", "STACK-1x", "CCMQ-L"): print(k, {a: round(P[f"{k} 2016-01..2025-11"][a], 4) for a in ("cagr", "sh", "shu", "dd")}, {a: round(P[f"{k} IS 2003-15"][a], 4) for a in ("cagr", "sh", "dd")})
print("HYG", out["bench"]); print({k: v for k, v in Y.items()}); print("tranched", {k: np.round(P[k]["tranched"], 2).tolist() for k in ("2005-15", "2016-24", "2025-26")}); print({k: round(v["total"], 4) for k, v in out["hold"].items() if isinstance(v, dict) and "total" in v})
