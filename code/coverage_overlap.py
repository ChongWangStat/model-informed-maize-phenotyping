"""Where the 90% intervals fail, and the calibration the overlapping cameras supply without any manual height.

  1. the frozen model's coverage, by year and by period/date, at four nominal levels
  2. the two components of the error against the manual heights (persistent per plant, per record)
  3. the SAME decomposition from the seven plants that two cameras see, which uses no manual height
  4. the interval inflated by the overlap estimate, scored by coverage, CRPS and the interval score
Nothing here changes an estimate; every number comes from the frozen model's output files."""
import numpy as np, pandas as pd
from scipy import stats
from paths import DATA

F = {y: pd.read_csv(DATA/f"ours_final_{y}.csv", parse_dates=["date"]) for y in (2024, 2021)}
for y, D in F.items():
    D["e"] = D.L_h_cm-D.manual
    D["grp"] = D.date.map(lambda d: "early" if d.day <= 10 else ("mid" if d.day <= 18 else "late")) if y == 2024 else D.date.dt.strftime("%d %b")
def cv(mu, s, y, L): z = stats.norm.ppf(.5+L/2); return 100*float(((mu-z*s <= y) & (y <= mu+z*s)).mean())
def crps(mu, sd, y):
    z = (y-mu)/sd; return float((sd*(z*(2*stats.norm.cdf(z)-1)+2*stats.norm.pdf(z)-1/np.sqrt(np.pi))).mean())
def wis(lo, hi, y, a=.10): return float(((hi-lo)+2/a*(lo-y)*(y < lo)+2/a*(y-hi)*(y > hi)).mean())
def anova(e, g, post=0.0):
    """one-way random effects on e grouped by g, minus the variance the posterior already claims"""
    D = pd.DataFrame(dict(e=e, g=g)); G = D.groupby("g").e; ni = G.size(); mi = G.mean(); N = len(D); k = len(ni)
    ms_w = ((D.e-D.g.map(mi))**2).sum()/(N-k); ms_b = (ni*(mi-D.e.mean())**2).sum()/(k-1); n0 = (N-(ni**2).sum()/N)/(k-1)
    return np.sqrt(max(0., (ms_b-ms_w)/n0)), np.sqrt(max(0., ms_w-post))

print("1. the frozen model's intervals against the manual heights")
for y, D in F.items():
    print(f"   {y}: n {len(D)}  posterior sd {np.sqrt((D.L_sd_cm**2).mean()):.1f} cm  cov50 {cv(D.L_h_cm,D.L_sd_cm,D.manual,.5):.0f}%  "
          f"cov80 {100*float(((D.L_q10_cm<=D.manual)&(D.manual<=D.L_q90_cm)).mean()):.0f}%  cov90 {100*float(((D.L_q05_cm<=D.manual)&(D.manual<=D.L_q95_cm)).mean()):.0f}%  width90 {(D.L_q95_cm-D.L_q05_cm).mean():.1f} cm")
    for g, S in D.groupby("grp", sort=False):
        print(f"       {g:>8}: n {len(S):3d}  cov90 {100*float(((S.L_q05_cm<=S.manual)&(S.manual<=S.L_q95_cm)).mean()):3.0f}%  mean manual {S.manual.mean():5.1f}  bias {S.e.mean():+6.1f}  sd(e) {S.e.std():5.1f}  posterior sd {np.sqrt((S.L_sd_cm**2).mean()):4.1f}")

print("\n2. the error against the manual heights, decomposed (uses the manual heights)")
for y, D in F.items():
    b, w = anova(D.e.values, D.plant.values, (D.L_sd_cm**2).mean())
    S = D.sort_values(["plant", "date"]); e = (S.L_h_cm-S.manual).values; p = S.plant.values
    m = np.array([(e[i], e[i+1]) for i in range(len(e)-1) if p[i] == p[i+1]])
    print(f"   {y}: persistent per plant {b:.1f} cm, per record {w:.1f} cm (total {np.hypot(b,w):.1f});  lag-1 correlation of one plant's errors {np.corrcoef(m[:,0],m[:,1])[0,1]:+.2f} over {len(m)} pairs")

print("\n3. the same decomposition from the two cameras that see the same plant (no manual height is used)")
W = pd.read_csv(DATA/"cross_view_2024.csv", parse_dates=["date"]); W["d"] = W.L1-W.L2
b, w = anova(W.d.values, W.plant.values)
post = float(np.sqrt((F[2024].L_sd_cm**2).mean())); one = np.hypot(b, w)/np.sqrt(2); extra = float(np.sqrt(max(0., one**2-post**2)))
print(f"   {W.plant.nunique()} plants, {len(W)} plant-dates seen twice; mean difference {W.d.mean():+.1f} cm (a camera effect), sd {W.d.std():.1f}")
print(f"   difference: persistent per plant {b:.1f}, per date {w:.1f}  ->  per one view: persistent {b/np.sqrt(2):.1f}, per record {w/np.sqrt(2):.1f}, total {one:.1f} cm")
print(f"   the posterior claims {post:.1f} cm, so the images themselves say it is short by {extra:.1f} cm")
print("   by date: "+"  ".join(f"{d:%d %b} {g.d.std():.0f}" for d, g in W.groupby("date")))

print(f"\n4. the interval inflated by the {extra:.1f} cm the overlap implies (2021 is a held-out season and installation)")
print(f"   {'':46}{'cov50':>7}{'cov80':>7}{'cov90':>7}{'cov95':>7}{'width90':>9}{'CRPS':>7}{'WIS90':>8}")
def row(lab, mu, s, m, lo=None, hi=None):
    lo = mu-1.645*s if lo is None else lo; hi = mu+1.645*s if hi is None else hi
    print(f"   {lab:<46}{cv(mu,s,m,.5):6.0f}%{cv(mu,s,m,.8):6.0f}%{100*float(((lo<=m)&(m<=hi)).mean()):6.0f}%{cv(mu,s,m,.95):6.0f}%{(hi-lo).mean():9.1f}{crps(mu,s,m):7.2f}{wis(lo,hi,m):8.1f}")
for y, D in F.items():
    row(f"{y} longitudinal, as released", D.L_h_cm.values, D.L_sd_cm.values, D.manual.values, D.L_q05_cm.values, D.L_q95_cm.values)
    row(f"{y} longitudinal, overlap-calibrated", D.L_h_cm.values, np.hypot(D.L_sd_cm.values, extra), D.manual.values)
D = F[2021]; ep = float(np.sqrt(max(0., 12.6**2-(D.P_sd_cm**2).mean())))
row("2021 picture alone, as released", D.P_h_cm.values, D.P_sd_cm.values, D.manual.values, D.P_q05_cm.values, D.P_q95_cm.values)
row(f"2021 picture alone, overlap-calibrated ({ep:.1f} cm)", D.P_h_cm.values, np.hypot(D.P_sd_cm.values, ep), D.manual.values)

print("\n5. out-of-sample checks of a component estimated from the MANUAL heights instead")
for cal, test in [(2021, 2024), (2024, 2021)]:
    b, w = anova(F[cal].e.values, F[cal].plant.values, (F[cal].L_sd_cm**2).mean()); ex = np.hypot(b, w); T = F[test]
    print(f"   calibrated on {cal} ({ex:.1f} cm) -> {test}: cov90 {cv(T.L_h_cm,np.hypot(T.L_sd_cm,ex),T.manual,.9):.0f}%")
for y, D in F.items():
    o = [(len(D[D.plant == p]), cv(D[D.plant == p].L_h_cm, np.hypot(D[D.plant == p].L_sd_cm, np.hypot(*anova(D[D.plant != p].e.values, D[D.plant != p].plant.values, (D[D.plant != p].L_sd_cm**2).mean()))), D[D.plant == p].manual, .9)) for p in D.plant.unique()]
    o2 = [(len(D[D.cam == c]), cv(D[D.cam == c].L_h_cm, np.hypot(D[D.cam == c].L_sd_cm, np.hypot(*anova(D[D.cam != c].e.values, D[D.cam != c].plant.values, (D[D.cam != c].L_sd_cm**2).mean()))), D[D.cam == c].manual, .9)) for c in D.cam.unique()]
    print(f"   {y}: leave-one-plant-out {np.average([x[1] for x in o],weights=[x[0] for x in o]):.0f}%   leave-one-camera-out {np.average([x[1] for x in o2],weights=[x[0] for x in o2]):.0f}%")
