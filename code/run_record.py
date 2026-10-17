"""Record the image-derived quantities of the frozen run, so that the model can be replayed without the photographs:
  reg[date|camera]        = (dy, dx, snr) of the frame registration against the camera's first frame
  sam[camera|date|track]  = the topmost rows of the segmentation candidates of that plant in that image
Together with the pose proposals (numbers, not pixels) these are everything the model takes from a photograph.
Needs the photographs, the plant-pixel masks (plant_masks.py) and the segmenter weights.
Writes results/replay_<year>.npz (compared with data/replay_<year>.npz) and checks the estimates against data/ours_final_<year>.csv.
Usage: python run_record.py [2024,2021]"""
import sys, numpy as np, pandas as pd
from final_filter_v5 import Data2024, Data2021, to_frame
from final_filter_v9 import run
from run_final import FINAL
from paths import DATA, out

years = [int(y) for y in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2024, 2021]
for year in years:
    D = Data2024() if year == 2024 else Data2021()
    rec = dict(reg={}, sam={})
    L = run(D, g0=(4.0/D.scale, 2.0/D.scale), maskdir=None, record=rec, **FINAL)
    F = to_frame({k: {kk: vv for kk, vv in v.items() if kk != "track"} for k, v in L.items()}, D, "L_")
    ref = pd.read_csv(DATA/f"ours_final_{year}.csv", parse_dates=["date"])
    m = ref[["plant", "date", "L_h_cm"]].merge(F[["plant", "date", "L_h_cm"]], on=["plant", "date"], suffixes=("_ref", "_rec"))
    print(f"{year}: recorded {len(rec['reg'])} frames and {len(rec['sam'])} plant-images; "
          f"max |difference| from data/ours_final_{year}.csv: {np.nanmax(np.abs(m.L_h_cm_ref-m.L_h_cm_rec)):.2e} cm over {len(m)} records")
    d0 = sorted(D.rec.date.unique())[0]
    reg = np.array(sorted((k,)+tuple(map(float, v)) for k, v in rec["reg"].items()), dtype=object)
    sam = np.array(sorted((k, ";".join(f"{x:.6f}" for x in v)) for k, v in rec["sam"].items()), dtype=object)
    size = np.array(D.image(D.rec.cam.iloc[0], d0, D.rec[D.rec.date == d0])[1].shape[:2])
    np.savez_compressed(out(f"replay_{year}.npz"), reg=reg, sam=sam, size=size)
    z = np.load(DATA/f"replay_{year}.npz", allow_pickle=True)
    same_sam = len(z["sam"]) == len(sam) and all(a[0] == b[0] and a[1] == b[1] for a, b in zip(z["sam"], sam))
    rz = {r[0]: np.array(r[1:], float) for r in z["reg"]}; rn = {r[0]: np.array(r[1:], float) for r in reg}
    dreg = max(np.nanmax(np.abs(rz[k]-rn[k])) if np.isfinite(rz[k]).any() else 0.0 for k in rz) if rz.keys() == rn.keys() else np.inf
    print(f"  wrote results/replay_{year}.npz; segmentation tops identical to data/replay_{year}.npz: {same_sam}; "
          f"registration max |difference| {dreg:.2e}")
