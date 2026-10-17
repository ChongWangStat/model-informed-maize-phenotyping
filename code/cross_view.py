"""Seven plants of 2024 are photographed by both cameras of their row, so the model estimates each of them twice from
two independent views. The agreement between the two estimates is a precision check that uses no manual height.
Writes results/cross_view_2024.csv (rounded to 0.1 cm, as released in data/).   Usage: python cross_view.py"""
import numpy as np, pandas as pd
from paths import DATA, out
R = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"])
F = pd.read_csv(DATA/"ours_final_2024.csv", parse_dates=["date"]).rename(columns={"plant": "uid"})
D = R.merge(F[["uid", "date", "L_h_cm", "L_sd_cm", "P_h_cm"]].rename(columns={"P_h_cm": "Pa"}), on=["uid", "date"])
both = D.groupby(["plant", "date"]).filter(lambda g: g.cam.nunique() == 2)
print(f"{both.plant.nunique()} plants seen by both cameras of their row, {len(both)//2} plant-dates with two estimates")
W = both.sort_values("cam").groupby(["plant", "date"]).agg(L1=("L_h_cm", "first"), L2=("L_h_cm", "last"), P1=("Pa", "first"), P2=("Pa", "last"),
                                                           s1=("L_sd_cm", "first"), s2=("L_sd_cm", "last"), m=("manual", "first")).reset_index()
for lab, a, b in [("longitudinal", "L1", "L2"), ("picture alone", "P1", "P2")]:
    d = (W[a]-W[b]); print(f"  {lab:14s}: mean difference between the two views {d.mean():+5.1f} cm, sd {d.std():5.1f}, mean |difference| {d.abs().mean():5.1f}, max {d.abs().max():5.1f}")
d = W.L1-W.L2; print(f"  implied one-view sd from the two views (RMS difference / sqrt 2): {np.sqrt((d**2).mean())/np.sqrt(2):.1f} cm; the model's own posterior sd is {np.sqrt((F.L_sd_cm**2).mean()):.1f} cm")
d2 = W.P1-W.P2; print(f"  the same for picture alone: {np.sqrt((d2**2).mean())/np.sqrt(2):.1f} cm")
print("\n  by date:"); print(W.assign(diff=W.L1-W.L2).groupby("date").agg(n=("diff", "size"), mean=("diff", "mean"), absmean=("diff", lambda x: x.abs().mean())).round(1).to_string())
W.round(1).to_csv(out("cross_view_2024.csv"), index=False)
print("results/cross_view_2024.csv identical to data/cross_view_2024.csv:", pd.read_csv(out("cross_view_2024.csv")).equals(pd.read_csv(DATA/"cross_view_2024.csv")))
