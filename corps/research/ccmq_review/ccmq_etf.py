import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0,'/home/user/ccmq/corps/research')
import engine2 as e2
P=pickle.load(open('/tmp/claude-0/-home-user-bonds/b8f2cfc6-6f24-51cf-b1fb-1237ebd4ee71/scratchpad/work/ccmq_indep.pkl','rb'))
mci=P["mci"]; out=P["out"]
def etf(sym):
    df=pd.read_csv(f'/home/user/ccmq/corps/data/etf/{sym}.csv.gz'); d=np.array([e2.D(x) for x in df.date]); return d,df.adjclose.to_numpy(float)
def timed(sym,lo,hi,gate=1.03,ex=1.08,cost=0.0005,always=False):
    d,p=etf(sym); days=np.arange(lo,hi+1); i=np.clip(np.searchsorted(d,days,side="right")-1,0,len(p)-1); px=p[i]
    r=np.concatenate([[0],px[1:]/px[:-1]-1]); rf=e2.load_rf(days)/365
    f=mci["ma10"][days-mci["d0"]]; s=mci["ma120"][days-mci["d0"]]; ratio=f/s
    inv=True; nav=np.ones(len(days)); nsw=0
    for t in range(1,len(days)):
        g=r[t] if inv else rf[t]
        nav[t]=nav[t-1]*(1+g)
        if always: continue
        if inv and ratio[t]>ex: inv=False; nav[t]*=1-cost; nsw+=1   # decided on t-1 data, trade at t close
        elif (not inv) and ratio[t]<=gate: inv=True; nav[t]*=1-cost; nsw+=1
    return days,nav,nsw
def st(days,nav):
    p=e2.perf_stats(days,nav,np.concatenate([[0],nav[1:]/nav[:-1]-1])); return p
W={"IS07":(e2.D("2007-05-01"),e2.D("2015-12-31")),"OOS":(e2.D("2016-01-01"),e2.D("2025-03-31")),"FULL07":(e2.D("2007-05-01"),e2.D("2025-03-31"))}
res={}
for w,(lo,hi) in W.items():
    for sym in ("HYG","LQD"):
        for tag,kw in (("buyhold",dict(always=True)),("MCI-timed",{})):
            d,n,ns=timed(sym,lo,hi,**kw); p=st(d,n); res[(w,sym,tag)]=(d,n)
            print(f"{w:6} {sym} {tag:10} cagr={p['cagr']*100:+.2f}% shm={p['sharpe_m']:.2f} sha={p['sharpe_a']:.2f} dd={p['maxdd']*100:.1f}% switches={ns}")
    # CCMQ slice for same window from FULL run
    r=out["ccmq_FULL"]; m=(r["days"]>=lo)&(r["days"]<=hi); n=r["nav"][m]/r["nav"][m][0]; p=st(r["days"][m],n)
    print(f"{w:6} CCMQ (slice of full)  cagr={p['cagr']*100:+.2f}% shm={p['sharpe_m']:.2f} sha={p['sharpe_a']:.2f} dd={p['maxdd']*100:.1f}%")
    # 50/50 timed HYG/LQD
    a=res[(w,"HYG","MCI-timed")][1]; b=res[(w,"LQD","MCI-timed")][1]
pickle.dump(res,open('/tmp/claude-0/-home-user-bonds/b8f2cfc6-6f24-51cf-b1fb-1237ebd4ee71/scratchpad/work/ccmq_etf.pkl','wb'))
# correlation of monthly returns OOS, CCMQ vs timed HYG
r=out["ccmq_OOS"]; c=pd.Series(r["nav"],pd.to_datetime(r["days"],unit="D")).resample("ME").last().pct_change().dropna()
d,n=res[("OOS","HYG","MCI-timed")]; h=pd.Series(n,pd.to_datetime(d,unit="D")).resample("ME").last().pct_change().dropna()
d2,n2=res[("OOS","HYG","buyhold")]; hb=pd.Series(n2,pd.to_datetime(d2,unit="D")).resample("ME").last().pct_change().dropna()
j=pd.concat([c,h,hb],axis=1).dropna(); j.columns=["ccmq","hyg_t","hyg"]
print(j.corr().round(2))
X=np.c_[np.ones(len(j)),j.hyg_t]; b=np.linalg.lstsq(X,j.ccmq,rcond=None)[0]; res_=j.ccmq-X@b
print(f"CCMQ on timed-HYG: beta={b[1]:.2f} alpha={b[0]*1200:+.2f}%/yr t={b[0]/np.sqrt(res_.var(ddof=2)/len(j)):.2f}")
X=np.c_[np.ones(len(j)),j.hyg]; b=np.linalg.lstsq(X,j.ccmq,rcond=None)[0]; res_=j.ccmq-X@b
print(f"CCMQ on HYG: beta={b[1]:.2f} alpha={b[0]*1200:+.2f}%/yr t={b[0]/np.sqrt(res_.var(ddof=2)/len(j)):.2f}")
