import sys, pickle, json, numpy as np, pandas as pd
sys.path.insert(0,'/home/user/bonds/corps/research')
import engine2 as e2
S='/tmp/claude-0/-home-user-bonds/b8f2cfc6-6f24-51cf-b1fb-1237ebd4ee71/scratchpad/work/'
P=pickle.load(open(S+'ccmq_indep.pkl','rb'))["out"]; E=pickle.load(open(S+'ccmq_etf.pkl','rb'))
lo,hi=e2.D("2003-01-02"),e2.D("2025-03-31"); days=np.arange(lo,hi+1)
def al(d,n,dd=days):
    i=np.clip(np.searchsorted(d,dd,side="right")-1,0,len(n)-1); v=n[i]; return v/v[0]
def etf(sym,dd):
    df=pd.read_csv(f'/home/user/bonds/corps/data/etf/{sym}.csv.gz'); d=np.array([e2.D(x) for x in df.date]); return al(d,df.adjclose.to_numpy(float),dd)
ser={"CCMQ":al(P["ccmq_FULL"]["days"],P["ccmq_FULL"]["nav"]),
     "CCMQ_FRED":al(P["fredhy_FULL"]["days"],P["fredhy_FULL"]["nav"]),
     "RANDOM":np.mean([al(P[f"rand_rank_s{i}_FULL"]["days"],P[f"rand_rank_s{i}_FULL"]["nav"]) for i in range(5)],axis=0),
     "LQD":etf("LQD",days),"TBILL":np.cumprod(1+e2.load_rf(days)/365)}
h0=e2.D("2007-05-01"); d2=np.arange(h0,hi+1); base=ser["CCMQ"][h0-lo]
hy=np.full(len(days),np.nan); hy[h0-lo:]=etf("HYG",d2)*base; ser["HYG"]=hy
ht=np.full(len(days),np.nan); hd,hn=E[("FULL07","HYG","MCI-timed")]; ht[h0-lo:]=al(hd,hn,d2)*base; ser["HYG_TIMED"]=ht
idx=pd.to_datetime(days,unit="D"); df=pd.DataFrame(ser,index=idx).resample("W-FRI").last()
out={"dates":[d.strftime("%Y-%m-%d") for d in df.index]}
for c in df: out[c]=[None if not np.isfinite(v) else round(float(v),4) for v in df[c]]
json.dump(out,open('/home/user/bonds/docs/ccmq_data.json','w'))
print(len(out["dates"]))
