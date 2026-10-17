"""The application's engine must reproduce the manuscript's estimates and reference intervals exactly when given the
manuscript's inputs (the pose proposals and plant-pixel masks of the 2024 measurement-date images) and the same random stream.
Needs the 2024 photographs (MAIZE_PHOTOS_2024) and the plant-pixel masks (python code/plant_masks.py 2024).
Run from the package folder:  python app/plant_height_app/tests/test_equivalence_paper.py [camera ...]"""
import sys, numpy as np, pandas as pd
from pathlib import Path
PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG/"app")); sys.path.insert(0, str(PKG/"code"))
from plant_height_app.engine.model import run_series, FINAL
from plant_height_app.engine.segmenter import Segmenter
from paths import DATA, WORK, image_2024, weight
from PIL import Image
R = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"])
P = pd.read_csv(DATA/"proposals_2024.csv", parse_dates=["date"])
ref = pd.read_csv(DATA/"ours_final_2024.csv", parse_dates=["date"])
refi = pd.read_csv(DATA/"ours_reference_2024.csv", parse_dates=["date"])
seg = Segmenter(weight("sam"))
rng = np.random.default_rng(FINAL["seed"]); out = []
cams = sorted(R.cam.unique()); only = sys.argv[1:] or cams
for cam in cams:
    if cam not in only: continue
    rec = R[R.cam == cam]; frames = []
    for t in sorted(rec.date.unique()):
        img = rec[rec.date == t].image.iloc[0]; im = np.asarray(Image.open(image_2024(img)).convert("RGB"))
        mask = np.asarray(Image.open(WORK/"kat4ia_masks_2024"/f"{img[:-4]}.png").convert("L")) > 127
        pp = P[(P.camera == cam) & (P.date == t)]; prop = np.c_[pp.x_root.values, pp.y_root.values, pp.y_box_top.values, pp.conf.values]
        frames.append(dict(date=t, name=img, image=im, proposals=prop, plant_mask=mask))
    rows, tracks = run_series(frames, seg, 0.344881, rng=rng, progress=lambda i, n, m: print(cam[:12], m, flush=True))
    F = pd.DataFrame(rows)
    # score exactly as the manuscript: bind each record at its first date to the nearest track within 45 px, keep it
    bound = {}
    for _, r in rec.sort_values("date").iterrows():
        here = F[F.date == r.date]
        if r.uid not in bound:
            if len(here) == 0: continue
            d = (here.x_px-r.x_col).abs(); j = d.idxmin()
            if d[j] <= 45: bound[r.uid] = here.loc[j, "track"]
        u = bound.get(r.uid); hh = here[here.track == u]
        out.append(dict(plant=r.uid, date=r.date, h_app=float(hh.h_px.iloc[0])*0.344881 if len(hh) else np.nan,
                        r05_app=float(hh.r05_px.iloc[0])*0.344881 if len(hh) else np.nan, r95_app=float(hh.r95_px.iloc[0])*0.344881 if len(hh) else np.nan))
O = pd.DataFrame(out).merge(ref[["plant", "date", "L_h_cm"]], on=["plant", "date"]).merge(refi[["plant", "date", "L_r05_cm", "L_r95_cm"]], on=["plant", "date"])
d = (O.h_app-O.L_h_cm).abs(); print(f"\n{len(O)} records compared; point estimate: max |difference| {d.max():.2e} cm; identical: {bool((d < 1e-6).all())}")
di = pd.concat([(O.r05_app-O.L_r05_cm).abs(), (O.r95_app-O.L_r95_cm).abs()]); print(f"reference 90% interval: max |difference| {di.max():.2e} cm; identical: {bool((di < 1e-6).all())}")
