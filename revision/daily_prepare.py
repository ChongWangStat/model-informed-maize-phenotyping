"""Stage 1 of the daily rerun: pose proposals (36 passes) and plant-pixel mask of every 2024 daily image of the six cameras,
by the application's own prepare_frame, cached on disk (work/app_cache_2024). Logs the time of each image."""
import time, sys
from common import *
import numpy as np, pandas as pd
from pathlib import Path
from paths import WORK, PHOTOS_2024
from plant_height_app.engine.proposals import load_detector
from plant_height_app.engine.plantmask import load_mlp
from plant_height_app.engine.pipeline import prepare_frame, date_from_name
class M: pass
m = M(); m.detector = load_detector(POSE); m.mlp = load_mlp(PLANTMOD); m.device = "cpu"
R = pd.read_csv(PKG/"data"/"validation_stakes_2024.csv"); cams = sorted(R.cam.unique()); rows = []
for cam in cams:
    files = sorted(p for p in PHOTOS_2024.rglob("*.JPG") if p.name.startswith(cam+"."))
    files = [p for p in files if date_from_name(p.name) <= pd.Timestamp("2024-07-28")]      # the last manual date; later images are not scored
    for i, p in enumerate(files):
        t0 = time.time(); fr = prepare_frame(m, p.name, p, WORK/"app_cache_2024"); dt = time.time()-t0
        rows.append(dict(cam=cam, name=p.name, sec=dt, n_prop=len(fr["proposals"])))
        print(f"{cam} {i+1}/{len(files)} {p.name} {dt:.1f}s {len(fr['proposals'])} proposals", flush=True)
    pd.DataFrame(rows).to_csv(OUT/"daily_prepare_times_part2.csv", index=False)
print("done")
