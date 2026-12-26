from lab import *
L = Lab(); r = L.r; ind = (r["ind5"] + r["ind21"]) / 2; rv = np.maximum(L.vol, .01)
L.go("S0 CCMQ-L (universe cs<20%)", L.ccmq, L.gate)
g = L.gate; q = L.rk(np.where(g, L.ccmq, np.nan))
for lam in (.5, 1, 2): L.go(f"S1 ccmq + {lam}*industry equity mom", q + lam * ind, g)
L.go("S1b ccmq + edge", q + r["edge"], g); L.go("S1c ccmq + ind + edge", q + ind + r["edge"], g)
L.go("S1d drop bonds in bottom-third industries", L.ccmq, g & (ind > -1/6))
wide = (L.cs >= .015) & (L.vol <= .10) & (L.mat <= 10) & (L.px <= 108)
for nm, gg in (("wide", wide), ("wide,trend>0", wide & (L.tr > 0)), ("cs>3%", L.gate)):
    cv = L.rk(np.where(gg, L.ytm / np.maximum(L.vol, .01), np.nan)); y = L.rk(np.where(gg, L.ytm, np.nan))
    L.go(f"S2 {nm}: carry/vol", cv, gg); L.go(f"S2 {nm}: carry/vol+ind", cv + ind, gg); L.go(f"S2 {nm}: carry/vol+ind+edge", cv + ind + r["edge"], gg)
    L.go(f"S2 {nm}: yield+ind+edge-0.5vol", y + ind + r["edge"] - .5 * r["vol90"], gg)
print("trials", L.nt)
