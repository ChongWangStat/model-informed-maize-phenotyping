"""The frozen model with the reference layer: the tip a view shows differs from the height a crew records by a
persistent per-plant-view part and a per-image part, both identified from the two cameras that see the same plant
and from no manual measurement. The particle weights never see these, so every estimate is the article's.
Replayed from the recorded numbers (no photograph). Writes results/ours_reference_<year>.csv, compared with data/.
  python run_reference.py              (components from the overlap, as in the article)
  python run_reference.py 9.7 4.0      (ref_b, ref_u in centimetres)"""
import sys, numpy as np, pandas as pd
from scipy import stats
from final_filter_v5 import Data2024, Data2021, to_frame
from final_filter_v10 import run
from run_final import FINAL
from run_replay import load
from paths import DATA, out

def components_from_overlap(path=DATA/"cross_view_2024.csv"):
    """the two components of one view's departure, from the plants two cameras see; no manual height is used"""
    W = pd.read_csv(path); d = (W.L1-W.L2).values; g = W.plant.values
    D = pd.DataFrame(dict(d=d, g=g)); G = D.groupby("g").d; ni = G.size(); mi = G.mean(); N = len(D); k = len(ni)
    msw = ((D.d-D.g.map(mi))**2).sum()/(N-k); msb = (ni*(mi-D.d.mean())**2).sum()/(k-1); n0 = (N-(ni**2).sum()/N)/(k-1)
    post2 = float(((W.s1**2+W.s2**2)/2).mean())
    return float(np.sqrt(max(0., (msb-msw)/n0)/2)), float(np.sqrt(max(0., msw/2-post2)))

_b, _u = components_from_overlap()
REF_B = float(sys.argv[1]) if len(sys.argv) > 1 else _b
REF_U = float(sys.argv[2]) if len(sys.argv) > 2 else _u
print(f"measurement layer from the {pd.read_csv(DATA/'cross_view_2024.csv').plant.nunique()} overlapping plants: "
      f"persistent per plant-view {REF_B:.2f} cm, per image {REF_U:.2f} cm, total {np.hypot(REF_B,REF_U):.2f} cm")
def crps(mu, sd, y):
    z = (y-mu)/sd; return float((sd*(z*(2*stats.norm.cdf(z)-1)+2*stats.norm.pdf(z)-1/np.sqrt(np.pi))).mean())
def wis(lo, hi, y, a=.1): return float(((hi-lo)+2/a*(lo-y)*(y < lo)+2/a*(y-hi)*(y > hi)).mean())
def cov(lo, hi, y): return 100*float(((lo <= y) & (y <= hi)).mean())

for year in (2024, 2021):
    D = Data2024() if year == 2024 else Data2021()
    L = run(D, g0=(4.0/D.scale, 2.0/D.scale), maskdir=None, replay=load(year), verbose=False,
            ref_b=REF_B/D.scale, ref_u=REF_U/D.scale, **FINAL)
    F = to_frame({k: {kk: vv for kk, vv in v.items() if kk != "track"} for k, v in L.items()}, D, "L_")
    for c in ["r05", "r95", "r10", "r90", "r_sd", "dh", "dh_sd", "dh05", "dh95"]: F["L_"+c+"_cm"] = D.scale*F["L_"+c]
    F.to_csv(out(f"ours_reference_{year}.csv"), index=False)
    old = pd.read_csv(DATA/f"ours_reference_{year}.csv", parse_dates=["date"]).merge(F, on=["plant", "date"], suffixes=("", "_new"))
    cols = ["L_h_cm", "L_r05_cm", "L_r95_cm", "L_r10_cm", "L_r90_cm", "L_r_sd_cm", "L_dh_cm", "L_dh05_cm", "L_dh95_cm"]
    print(f"{year}: max |difference| from data/ours_reference_{year}.csv over {', '.join(cols)}: "
          f"{np.nanmax(np.abs(np.c_[[old[c].values-old[c+'_new'].values for c in cols]])):.1e} cm")
    ref = pd.read_csv(DATA/f"ours_final_{year}.csv", parse_dates=["date"])
    m = ref[["plant", "date", "manual", "L_h_cm", "L_sd_cm", "L_q05_cm", "L_q95_cm"]].merge(
        F[["plant", "date", "L_h_cm", "L_q05_cm", "L_q95_cm", "L_r05_cm", "L_r95_cm", "L_r10_cm", "L_r90_cm", "L_r_sd_cm",
           "L_dh_cm", "L_dh_sd_cm", "L_dh05_cm", "L_dh95_cm", "L_dt"]], on=["plant", "date"], suffixes=("0", ""))
    same = float((m.L_h_cm-m.L_h_cm0).abs().max())
    print(f"\n===== {year}: n {len(m)}; the estimates are the article's (max |difference| {same:.1e} cm)")
    print(f"  tip in the frame      cov90 {cov(m.L_q05_cm0, m.L_q95_cm0, m.manual):3.0f}%  width {(m.L_q95_cm0-m.L_q05_cm0).mean():5.1f} cm  "
          f"CRPS {crps(m.L_h_cm, m.L_sd_cm, m.manual):5.2f}  WIS {wis(m.L_q05_cm0, m.L_q95_cm0, m.manual):5.1f}")
    print(f"  plant height          cov80 {cov(m.L_r10_cm, m.L_r90_cm, m.manual):3.0f}%  cov90 {cov(m.L_r05_cm, m.L_r95_cm, m.manual):3.0f}%  width {(m.L_r95_cm-m.L_r05_cm).mean():5.1f} cm  "
          f"CRPS {crps(m.L_h_cm, m.L_r_sd_cm, m.manual):5.2f}  WIS {wis(m.L_r05_cm, m.L_r95_cm, m.manual):5.1f}")
    g = m.date.map(lambda d: "early" if d.day <= 10 else ("mid" if d.day <= 18 else "late")) if year == 2024 else m.date.dt.strftime("%d %b")
    print("    by period: "+"  ".join(f"{k} {cov(S.L_r05_cm, S.L_r95_cm, S.manual):.0f}%" for k, S in m.groupby(g, sort=False)))
    # the growth between two images, where the persistent part cancels
    M = m.sort_values(["plant", "date"]).copy(); M["dm"] = M.groupby("plant").manual.diff(); M["pd_"] = M.groupby("plant").date.diff().dt.days
    M = M[M.L_dh_cm.notna() & M.dm.notna() & (M.pd_ == M.L_dt)]
    print(f"  growth between images: n {len(M)}  bias {(M.L_dh_cm-M.dm).mean():+5.1f} cm  RMSE {np.sqrt(((M.L_dh_cm-M.dm)**2).mean()):5.1f}  "
          f"cov90 {cov(M.L_dh05_cm, M.L_dh95_cm, M.dm):3.0f}%  width {(M.L_dh95_cm-M.L_dh05_cm).mean():5.1f} cm")
