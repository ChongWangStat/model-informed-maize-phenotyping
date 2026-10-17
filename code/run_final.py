"""The frozen model of the article (default of the released code and of the application), both years, from the photographs.

  final_filter_v9.run with  FINAL = dict(N=20000, p_hid=0.3, g_lin=True, prompt="both")
    * identity: every plant in the frame is tracked; camera pan from the registration prior times the proposal kernel
    * ground: spike-and-slab (70 % visible root is the ground, 30 % hidden base, half-normal 20 px)
    * growth: rate innovation sd proportional to the gap between images
    * prompt: the segmenter prompted from the prediction AND from the tallest box when they differ by more than 15 px; candidates pooled
  2024: the 232 stake-based records (data/validation_stakes_2024.csv).  2021: the 61 records (data/records_2021.csv).
Needs the photographs, the plant-pixel masks (plant_masks.py) and the segmenter weights (downloaded on first use).
Writes results/ours_final_<year>.csv (compared with data/ours_final_<year>.csv), results/per_camera_final.csv, and, for
fig_example.py, the full per-record state (results/final_final_<year>.pkl) and the chosen instance masks (work/sam_masks_final_<year>/).   Usage: python run_final.py [2024,2021]
Importing this module only gives FINAL."""
import sys, pickle, numpy as np, pandas as pd
from final_filter_v5 import Data2024, Data2021, to_frame, report
from final_filter_v9 import run
from paths import DATA, WORK, out
FINAL = dict(N=20000, p_hid=0.3, g_lin=True, prompt="both")

if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2024, 2021]
    def st(e): e = e.dropna(); return pd.Series(dict(n=len(e), bias=e.mean(), RMSE=np.sqrt((e**2).mean()), MAE=e.abs().mean()))
    pcs = []
    for year in years:
        D = Data2024() if year == 2024 else Data2021()
        L = run(D, g0=(4.0/D.scale, 2.0/D.scale), maskdir=WORK/f"sam_masks_final_{year}", **FINAL)
        FL = to_frame({k: {kk: vv for kk, vv in v.items() if kk != "track"} for k, v in L.items()}, D, "L_"); FL["L_track"] = [L[(p, d)].get("track", "") for p, d in zip(FL.plant, FL.date)]
        if year == 2024:      # the flat-prior ablation (picture_alone.py) and the plant's global number come with the records
            R = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"])
            F = FL.merge(R[["uid", "date", "P_h_cm", "global_id", "x_col"]].rename(columns={"uid": "plant"}), on=["plant", "date"])
        else:
            Pc = pd.read_csv(DATA/"ours_v6_2021.csv", parse_dates=["date"]); F = FL.merge(Pc[["plant", "date"]+[c for c in Pc.columns if c.startswith("P_")]], on=["plant", "date"])
        F.to_csv(out(f"ours_final_{year}.csv"), index=False); pickle.dump(L, open(out(f"final_final_{year}.pkl"), "wb"))
        print(f"\n===== {year} frozen model {FINAL}: records {len(F)} found {int(F.L_h.notna().sum())}")
        try: report(F.copy(), year)
        except KeyError: pass                    # the flat-prior columns carry no interval for 2024
        ref = pd.read_csv(DATA/f"ours_final_{year}.csv", parse_dates=["date"]).merge(F[["plant", "date", "L_h_cm"]], on=["plant", "date"], suffixes=("", "_new"))
        print(f"  max |difference| from data/ours_final_{year}.csv: {np.nanmax(np.abs(ref.L_h_cm-ref.L_h_cm_new)):.2e} cm over {len(ref)} records")
        pcs.append(pd.concat([F.assign(e=F.L_h_cm-F.manual).groupby("cam").e.apply(st).unstack().assign(method="longitudinal"),
                              F.assign(e=F.P_h_cm-F.manual).groupby("cam").e.apply(st).unstack().assign(method="picture alone")]).reset_index().assign(year=year))
    pd.concat(pcs).to_csv(out("per_camera_final.csv"), index=False)
