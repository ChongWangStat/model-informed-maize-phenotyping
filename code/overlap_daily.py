"""The persistent and per-image components of one view's error, from every DAY on which two cameras of the same row
photograph the same plant. No manual height is used: the plants are matched across the two cameras by their stakes,
and the two estimates come from the released application's run over all 250 daily images of 2024 (results/app_daily_2024.csv
from run_app_daily.py, copied to data/; the pairs themselves are released as data/overlap_daily_2024.csv). Writes results/overlap_daily_2024.csv, compared with data/.   Usage: python overlap_daily.py"""
import numpy as np, pandas as pd
from paths import DATA, out
R = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"])
R = R[R.groupby("plant").cam.transform("nunique") > 1]                       # the plants two cameras see
col = R.groupby(["plant", "cam"]).x_col.median().reset_index()
H = pd.read_csv(DATA/"app_daily_2024.csv", parse_dates=["date"]); H["cam"] = H.camera_id
tr = H.groupby(["cam", "track"]).agg(x=("x_px", "median"), n=("height_cm", "size")).reset_index()
rows = []
for _, r in col.iterrows():
    T = tr[tr.cam == r.cam].assign(d=lambda T: (T.x-r.x_col).abs()).sort_values("d")
    if len(T) and T.iloc[0].d <= 40: rows.append(dict(plant=r.plant, cam=r.cam, track=T.iloc[0].track, dx=T.iloc[0].d, n=T.iloc[0].n))
M = pd.DataFrame(rows)
print(f"{len(M)} plant-views matched to a track (column difference {M.dx.max():.0f} px at worst)")
E = H.merge(M[["plant", "cam", "track"]], on=["cam", "track"])
W = E.pivot_table(index=["plant", "date"], columns="cam", values="height_cm")
S = E.pivot_table(index=["plant", "date"], columns="cam", values="height_sd_cm")
pairs = []
for (p, d), row in W.iterrows():
    v = row.dropna()
    if len(v) == 2: pairs.append(dict(plant=p, date=d, d=float(v.iloc[0]-v.iloc[1]), sp2=float((S.loc[(p, d)].dropna()**2).mean())))
P = pd.DataFrame(pairs)
def comps(V):
    G = V.groupby("plant").d; ni = G.size(); mi = G.mean(); N = len(V); k = len(ni)
    msw = ((V.d-V.plant.map(mi))**2).sum()/(N-k); msb = (ni*(mi-V.d.mean())**2).sum()/(k-1); n0 = (N-(ni**2).sum()/N)/(k-1)
    return np.sqrt(max(0., (msb-msw)/n0)/2), np.sqrt(max(0., msw/2-V.sp2.mean()))
tb, tu = comps(P)
print(f"{P.plant.nunique()} plants, {len(P)} plant-days with two views; mean difference {P.d.mean():+.1f} cm, sd {P.d.std():.1f}")
print(f"  posterior sd of one view in the daily run {np.sqrt(P.sp2.mean()):.1f} cm")
print(f"  -> persistent per plant-view {tb:.2f} cm, per image {tu:.2f} cm, total extra {np.hypot(tb,tu):.2f} cm")
rng = np.random.default_rng(11); ps = sorted(P.plant.unique()); bs = []
for _ in range(2000):
    pick = rng.choice(ps, len(ps)); V = pd.concat([P[P.plant == q].assign(plant=f"{q}_{i}") for i, q in enumerate(pick)])
    b, u = comps(V); bs.append(np.hypot(b, u))
print(f"  bootstrap over plants: {np.mean(bs):.1f} cm, 90% interval [{np.percentile(bs,5):.1f}, {np.percentile(bs,95):.1f}]")
print("\n  by plant: "+"  ".join(f"{p.split('-')[-1]}:{g.d.mean():+.0f}" for p, g in P.groupby("plant")))
P.to_csv(out("overlap_daily_2024.csv"), index=False)
ref = pd.read_csv(DATA/"overlap_daily_2024.csv", parse_dates=["date"])
print("identical to data/overlap_daily_2024.csv:", ref.shape == P.shape and bool(np.allclose(ref.d, P.d) and np.allclose(ref.sp2, P.sp2)))
