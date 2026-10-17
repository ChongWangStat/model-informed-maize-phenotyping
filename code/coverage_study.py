"""Why the 90% intervals under-cover, and what a reference-variation component would do.

The posterior interval describes where the tip is in the frame. The manual height differs from the tip in the frame by
  e_it = a_i + u_it,   a_i ~ (0, tau_plant^2) persistent per plant,  u_it ~ (0, tau_rec^2) per record,
neither of which the images can see. We estimate (tau_plant, tau_rec) from the residuals of ONE season (removing the part
already explained by the posterior sd) and evaluate the widened interval on the OTHER season, and by leave-one-camera-out
within a season. Point estimates never change."""
import numpy as np, pandas as pd
from scipy import stats
from paths import DATA
F = {2024: pd.read_csv(DATA/"ours_final_2024.csv", parse_dates=["date"]), 2021: pd.read_csv(DATA/"ours_final_2021.csv", parse_dates=["date"])}
for y, f in F.items(): f["e"] = f.L_h_cm-f.manual
def components(D):
    """one-way random effects on the error, minus the part the posterior already claims"""
    G = D.groupby("plant").e; ni = G.size(); mi = G.mean(); N = len(D); k = len(ni)
    ms_w = ((D.e-D.plant.map(mi))**2).sum()/(N-k); ms_b = (ni*(mi-D.e.mean())**2).sum()/(k-1); n0 = (N-(ni**2).sum()/N)/(k-1)
    post = (D.L_sd_cm**2).mean()
    return np.sqrt(max(0., (ms_b-ms_w)/n0)), np.sqrt(max(0., ms_w-post))
def cov(D, extra, level):
    z = stats.norm.ppf(0.5+level/2); s = np.sqrt(D.L_sd_cm**2+extra**2)
    return 100*float((((D.L_h_cm-z*s) <= D.manual) & (D.manual <= (D.L_h_cm+z*s))).mean()), float((2*z*s).mean())
print("Posterior intervals as released (quantiles of the particles)")
for y, D in F.items():
    c90 = 100*float(((D.L_q05_cm <= D.manual) & (D.manual <= D.L_q95_cm)).mean()); c80 = 100*float(((D.L_q10_cm <= D.manual) & (D.manual <= D.L_q90_cm)).mean())
    b, w = components(D)
    print(f"  {y}: cov80 {c80:.0f}%  cov90 {c90:.0f}%  mean width90 {(D.L_q95_cm-D.L_q05_cm).mean():.1f} cm | posterior sd {np.sqrt((D.L_sd_cm**2).mean()):.1f} | unexplained plant sd {b:.1f}, record sd {w:.1f} cm")
print("\nWidened by a reference-variation component calibrated on the OTHER season (out-of-sample)")
for cal, test in [(2021, 2024), (2024, 2021)]:
    b, w = components(F[cal]); extra = np.hypot(b, w); D = F[test]
    r = [cov(D, extra, L) for L in (0.5, 0.8, 0.9, 0.95)]
    print(f"  calibrated on {cal} (plant {b:.1f}, record {w:.1f} -> extra {extra:.1f} cm) -> {test}: cov50 {r[0][0]:.0f}%  cov80 {r[1][0]:.0f}%  cov90 {r[2][0]:.0f}% (width {r[2][1]:.0f} cm)  cov95 {r[3][0]:.0f}%")
print("\nLeave-one-camera-out within each season")
for y, D in F.items():
    o = []
    for cam in sorted(D.cam.unique()):
        b, w = components(D[D.cam != cam]); extra = np.hypot(b, w); c, wd = cov(D[D.cam == cam], extra, 0.90); o.append((cam[:12], len(D[D.cam == cam]), c, wd))
    allc = np.average([x[2] for x in o], weights=[x[1] for x in o])
    print(f"  {y}: overall {allc:.0f}% | "+"  ".join(f"{c}:{v:.0f}%" for c, n, v, _ in o))
print("\nFor comparison, the same widening applied to the picture-alone estimate (2021, where its interval exists)")
D = F[2021].copy(); D["e"] = D.P_h_cm-D.manual
c90 = 100*float(((D.P_q05_cm <= D.manual) & (D.manual <= D.P_q95_cm)).mean()); print(f"  picture alone 2021 as released: cov90 {c90:.0f}%")
