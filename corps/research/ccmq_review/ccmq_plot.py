import sys, pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,'/home/user/ccmq/corps/research')
import engine2 as e2
P=pickle.load(open('/tmp/claude-0/-home-user-bonds/b8f2cfc6-6f24-51cf-b1fb-1237ebd4ee71/scratchpad/work/ccmq_indep.pkl','rb'))["out"]
E=pickle.load(open('/tmp/claude-0/-home-user-bonds/b8f2cfc6-6f24-51cf-b1fb-1237ebd4ee71/scratchpad/work/ccmq_etf.pkl','rb'))
def etf(sym,days):
    df=pd.read_csv(f'/home/user/ccmq/corps/data/etf/{sym}.csv.gz'); d=np.array([e2.D(x) for x in df.date]); p=df.adjclose.to_numpy(float)
    i=np.clip(np.searchsorted(d,days,side="right")-1,0,len(p)-1); v=p[i]; return v/v[0]
def al(r,days):
    i=np.clip(np.searchsorted(r["days"],days,side="right")-1,0,len(r["nav"])-1); v=r["nav"][i]; return v/v[0]
def series(lo,hi,with_hyg_timed=True):
    days=np.arange(lo,hi+1); S={}
    S["CCMQ (as committed)"]=al(P["ccmq_FULL"],days)
    S["CCMQ with public FRED HY-OAS regime"]=al(P["fredhy_FULL"],days)
    S["Random bond picks, same filters + regime (5-seed avg)"]=np.mean([al(P[f"rand_rank_s{i}_FULL"],days) for i in range(5)],axis=0)
    if lo>=e2.D("2007-04-15"):
        S["HYG (total return)"]=etf("HYG",days)
        hd,hn=E[("OOS" if lo>=e2.D("2016-01-01") else "FULL07","HYG","MCI-timed")]
        S["HYG timed by the same regime"]=al({"days":hd,"nav":hn},days)
    S["LQD (total return)"]=etf("LQD",days)
    S["3M T-bill"]=np.cumprod(1+e2.load_rf(days)/365)
    return days,S
sty={"CCMQ (as committed)":("#1f5aa6","-",2.4),"CCMQ with public FRED HY-OAS regime":("#6a4c93","--",1.5),
     "Random bond picks, same filters + regime (5-seed avg)":("#7aa6d9","--",1.6),"HYG (total return)":("#f4a261","-",1.6),
     "HYG timed by the same regime":("#e9c46a","--",1.5),"LQD (total return)":("#e76f51","-",1.6),"3M T-bill":("#555555",":",1.3)}
fig,ax=plt.subplots(3,1,figsize=(12,13),dpi=150,gridspec_kw={"height_ratios":[3,1.1,2.6]})
for (lo,hi,a,title) in ((e2.D("2003-01-01"),e2.D("2025-03-31"),ax[0],"CCMQ full period 2003-01 → 2025-03, growth of $1, log scale (HYG lines start 2007)"),):
    days,S=series(lo,hi); idx=pd.to_datetime(days,unit="D")
    for k,v in S.items():
        c,l,w=sty[k]; a.plot(idx,v,color=c,ls=l,lw=w,label=k)
    for k in ("HYG (total return)","HYG timed by the same regime"):
        d2=np.arange(e2.D("2007-05-01"),hi+1); i2=pd.to_datetime(d2,unit="D")
        base=S["CCMQ (as committed)"][d2[0]-lo]
        v=etf("HYG",d2) if k.startswith("HYG (") else al({"days":E[("FULL07","HYG","MCI-timed")][0],"nav":E[("FULL07","HYG","MCI-timed")][1]},d2)
        c,l,w=sty[k]; a.plot(i2,v*base,color=c,ls=l,lw=w,label=k+" (rebased to CCMQ at 2007-05)")
    a.set_yscale("log"); a.axvspan(pd.Timestamp("2016-01-01"),idx[-1],color="#f4f1de",alpha=.6,zorder=0)
    a.set_title(title,fontsize=11); a.legend(fontsize=7.5,loc="upper left"); a.grid(alpha=.3,which="both")
    for k in ("CCMQ (as committed)","Random bond picks, same filters + regime (5-seed avg)","LQD (total return)"):
        v=S[k]; ax[1].plot(idx,(v/np.maximum.accumulate(v)-1)*100,color=sty[k][0],ls=sty[k][1],lw=1.3,label=k)
    d2=np.arange(e2.D("2007-05-01"),hi+1); v=etf("HYG",d2); ax[1].plot(pd.to_datetime(d2,unit="D"),(v/np.maximum.accumulate(v)-1)*100,color=sty["HYG (total return)"][0],lw=1.2,label="HYG")
    ax[1].axvspan(pd.Timestamp("2016-01-01"),idx[-1],color="#f4f1de",alpha=.6,zorder=0); ax[1].set_ylabel("drawdown %"); ax[1].grid(alpha=.3); ax[1].legend(fontsize=7,loc="lower left",ncol=2)
lo,hi=e2.D("2016-01-01"),e2.D("2025-03-31"); days,S=series(lo,hi); idx=pd.to_datetime(days,unit="D"); yrs=(hi-lo)/365.25
for k,v in S.items():
    c,l,w=sty[k]; dd=(v/np.maximum.accumulate(v)-1).min()
    ax[2].plot(idx,v,color=c,ls=l,lw=w,label=f"{k}: CAGR {(v[-1]**(1/yrs)-1)*100:+.1f}%, maxDD {dd*100:.0f}%")
ax[2].set_title("Out-of-sample only (2016-01 → 2025-03), rebased to 1.0",fontsize=11); ax[2].legend(fontsize=7.5,loc="upper left"); ax[2].grid(alpha=.3)
plt.tight_layout(); p='/tmp/claude-0/-home-user-bonds/b8f2cfc6-6f24-51cf-b1fb-1237ebd4ee71/scratchpad/ccmq_equity.png'; plt.savefig(p); print(p)
