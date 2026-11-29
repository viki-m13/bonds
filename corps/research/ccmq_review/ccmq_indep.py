import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0,'/home/user/ccmq/corps/research')
import engine2 as e2, live_sim as ls
import ccmq_validate as C
bonds=e2.load_cache()
mci=C.build_causal_mci(bonds,C.IS_LO,C.OOS_HI)
ev=C.scan_ccmq_candidates(bonds,C.IS_LO,C.OOS_HI)
base={**C.CCMQ_FROZEN,**C.CONVENTIONS["central"]}
out={}
def run(tag,cfg,lo,hi,sfn=C.ccmq_score):
    r=C.simulate_ccmq(bonds,ev,mci,cfg,lo,hi,score_fn=sfn); s=C.summarize(r)
    out[tag]={"days":r["days"],"nav":r["nav"],"s":s,"expo":r["expo"],"kinds":pd.Series([p.kind for p in r["fills"]]).value_counts().to_dict()}
    print(f"{tag:40} cagr={s['cagr']*100:+.2f}% shm={s['sharpe_m']:.2f} sha={s['sharpe_a']:.2f} dd={s['maxdd']*100:.1f}% n={s['n_trades']} expo={s['avg_expo']*100:.0f}%",flush=True)
W={"IS":(C.IS_LO,C.IS_HI),"OOS":(C.OOS_LO,C.OOS_HI),"FULL":(C.IS_LO,C.OOS_HI)}
for w,(lo,hi) in W.items(): run(f"ccmq_{w}",base,lo,hi)
# random ranking within same filters (5 seeds)
for sd in range(5):
    rng=np.random.default_rng(sd)
    run(f"rand_rank_s{sd}_FULL",base,*W["FULL"],sfn=lambda c,y,t,v: rng.random())
# random ranking, no trend filter (universe + regime only)
for sd in range(3):
    rng=np.random.default_rng(100+sd)
    run(f"rand_notrend_s{sd}_FULL",{**base,"min_trend":-1.0},*W["FULL"],sfn=lambda c,y,t,v: rng.random())
# MCI threshold perturbations (FULL)
for g,x in ((1.02,1.06),(1.02,1.08),(1.03,1.06),(1.03,1.10),(1.04,1.08),(1.05,1.10),(None,1.08),(1.03,None)):
    run(f"mci_g{g}_x{x}_FULL",{**base,"mci_gate":g,"mci_exit":x},*W["FULL"])
for f,s in (("ma20","ma120"),):
    run(f"mci_{f}_{s}_FULL",{**base,"mci_fast":f,"mci_slow":s},*W["FULL"])
for hold in (365,720):
    run(f"hold{hold}_FULL",{**base,"hold":hold},*W["FULL"])
pickle.dump({"out":out,"mci":mci},open('/tmp/claude-0/-home-user-bonds/b8f2cfc6-6f24-51cf-b1fb-1237ebd4ee71/scratchpad/work/ccmq_indep.pkl','wb'))
print("DONE")
