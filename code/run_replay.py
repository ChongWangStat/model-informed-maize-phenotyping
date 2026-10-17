"""Reproduce every estimate of the article from the recorded numbers alone: the pose proposals and, per image,
the frame registration and the segmentation candidate tops (data/replay_<year>.npz). No photograph is read.
Writes results/replay_estimates_<year>.csv and compares every posterior column with data/ours_final_<year>.csv.
Usage: python run_replay.py [2024,2021]"""
import sys, numpy as np, pandas as pd
from final_filter_v5 import Data2024, Data2021, to_frame
from final_filter_v9 import run
from run_final import FINAL
from paths import DATA, out


def load(year):
    z = np.load(DATA/f"replay_{year}.npz", allow_pickle=True)
    reg = {r[0]: (float(r[1]), float(r[2]), float(r[3])) for r in z["reg"]}
    sam = {r[0]: [float(x) for x in r[1].split(";")] if r[1] else [] for r in z["sam"]}
    return dict(reg=reg, sam=sam, size=tuple(int(v) for v in z["size"]))


if __name__ == "__main__":
    ok = True
    for year in ([int(y) for y in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2024, 2021]):
        D = Data2024() if year == 2024 else Data2021()
        L = run(D, g0=(4.0/D.scale, 2.0/D.scale), maskdir=None, replay=load(year), verbose=False, **FINAL)
        F = to_frame({k: {kk: vv for kk, vv in v.items() if kk != "track"} for k, v in L.items()}, D, "L_")
        F.to_csv(out(f"replay_estimates_{year}.csv"), index=False)
        ref = pd.read_csv(DATA/f"ours_final_{year}.csv", parse_dates=["date"])
        cols = [c for c in ["L_h_cm", "L_q05_cm", "L_q95_cm", "L_q10_cm", "L_q90_cm", "L_sd_cm", "L_g"] if c in ref and c in F]
        m = ref[["plant", "date"]+cols].merge(F[["plant", "date"]+cols], on=["plant", "date"], suffixes=("_paper", "_replay"), how="outer", indicator=True)
        d = np.nanmax(np.abs(np.c_[[m[c+"_paper"].values-m[c+"_replay"].values for c in cols]]))
        same_na = all((m[c+"_paper"].isna() == m[c+"_replay"].isna()).all() for c in cols)
        both = bool((m._merge == "both").all())
        ok &= both and same_na and d < 1e-6
        print(f"{year}: {len(m)} records replayed from numbers only; columns {', '.join(cols)}; "
              f"max |difference| {d:.2e}; same records and missing values: {both and same_na}; identical: {both and same_na and d < 1e-6}")
    sys.exit(0 if ok else 1)
