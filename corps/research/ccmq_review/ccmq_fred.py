import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0,'/home/user/ccmq/corps/research')
import engine2 as e2
import ccmq_validate as C
P=pickle.load(open('/tmp/claude-0/-home-user-bonds/b8f2cfc6-6f24-51cf-b1fb-1237ebd4ee71/scratchpad/work/ccmq_indep.pkl','rb'))
# stale-mark diagnostics
for k in ("ccmq_OOS","ccmq_FULL"):
    r=P["out"][k]; m=pd.Series(r["nav"],pd.to_datetime(r["days"],unit="D")).resample("ME").last().pct_change().dropna()
    rho=m.autocorr(1); un=(m-rho*m.shift(1))/(1-rho); un=un.dropna()
    rf=0.021/12 if "OOS" in k else 0.0145/12
    print(k,f"lag1 autocorr={rho:.2f}  raw Sh(m)={(m.mean()-rf)/m.std()*np.sqrt(12):.2f}  Geltner-unsmoothed Sh={(un.mean()-rf)/un.std()*np.sqrt(12):.2f}  unsmoothed maxDD={( (1+un).cumprod()/(1+un).cumprod().cummax()-1).min()*100:.1f}%")
bonds=e2.load_cache()
ev=C.scan_ccmq_candidates(bonds,C.IS_LO,C.OOS_HI)
base={**C.CCMQ_FROZEN,**C.CONVENTIONS["central"]}
def fred_mci(name,lag=2):
    df=pd.read_csv(f'/home/user/bonds/data/fred/{name}.csv'); df.iloc[:,1]=pd.to_numeric(df.iloc[:,1],errors='coerce'); df=df.dropna()
    d=np.array([e2.D(str(x)[:10]) for x in df.iloc[:,0]]); v=df.iloc[:,1].to_numpy(float)
    days=np.arange(C.IS_LO-150,C.OOS_HI+1)
    s=pd.Series(np.nan,index=days); s.loc[d[(d>=days[0])&(d<=days[-1])]]=v[(d>=days[0])&(d<=days[-1])]; s=s.ffill()
    return {"days":days,"d0":int(days[0]),"ma10":s.rolling(10,min_periods=5).mean().shift(lag).to_numpy(),
            "ma120":s.rolling(120,min_periods=40).mean().shift(lag).to_numpy(),"ma20":s.rolling(20,min_periods=10).mean().shift(lag).to_numpy(),"cs":s.shift(lag).to_numpy()}
for name in ("BAMLH0A0HYM2","BAMLC0A0CM"):
    m=fred_mci(name)
    for w,lo,hi in (("IS",C.IS_LO,C.IS_HI),("OOS",C.OOS_LO,C.OOS_HI),("FULL",C.IS_LO,C.OOS_HI)):
        r=C.simulate_ccmq(bonds,ev,m,base,lo,hi); s=C.summarize(r)
        print(f"FRED {name} regime {w:4} cagr={s['cagr']*100:+.2f}% shm={s['sharpe_m']:.2f} sha={s['sharpe_a']:.2f} dd={s['maxdd']*100:.1f}% n={s['n_trades']}",flush=True)
        if w=="FULL" and name=="BAMLH0A0HYM2": P["out"]["fredhy_FULL"]={"days":r["days"],"nav":r["nav"]}
pickle.dump(P,open('/tmp/claude-0/-home-user-bonds/b8f2cfc6-6f24-51cf-b1fb-1237ebd4ee71/scratchpad/work/ccmq_indep.pkl','wb'))
