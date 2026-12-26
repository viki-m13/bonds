from base4 import *
r = L.r; q = L.cs < .12; liq = (L.F[L.j, 11] >= .5) & (L.F[L.j, 2] >= 25) & q & (L.mat <= 10)
rev = r["edge"] + r["sibgap"] + r["ind5"] - r["r5"] - .5 * r["ba60"]
print("fast, stock-like trading of liquid bonds: 60-day max hold, by execution quality (0 = pay full spread, .5 = trade at mid)")
for pi, h, im in ((0, .125, 1.), (0, 0, .35), (.25, 0, .35), (.5, 0, .35), (.5, 0, 0.)):
    for mh in (20, 60): L.go(f"reversal hold {mh} pi={pi} h={h} imp={im}", rev, liq, maxhold=mh, minhold=5, cool=5, maxnew=15, pi=pi, h=h, imp=im)
print("trials", L.nt)
