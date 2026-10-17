"""The released application over every daily image of the six 2024 cameras (Discussion: "The application's run over all
250 daily images of 2024"). Each camera is analysed in date order by the application's own code path (proposals, plant-pixel
mask, segmenter and the frozen model), exactly as a user would run it.
Writes results/app_daily_2024/<camera>/height_estimates.csv and results/app_daily_2024.csv (all cameras; compared with data/),
from which make_paper.py takes the daily-run numbers and overlap_daily.py the two-camera overlap. The proposals and plant-pixel
mask of each image are cached in work/app_cache_2024/, so an interrupted run resumes.
Needs every 2024 daily image (MAIZE_PHOTOS_2024). About 30 s per image on one laptop core.   Usage: python run_app_daily.py"""
import sys, numpy as np, pandas as pd
from paths import DATA, RESULTS, WORK, PHOTOS_2024, APP, out
sys.path.insert(0, str(APP))
from plant_height_app.engine import Config, Models, analyse, default_metadata

if __name__ == "__main__":
    cams = sorted(pd.read_csv(DATA/"validation_stakes_2024.csv").cam.unique()); models = None; H = []
    for cam in cams:
        f = RESULTS/"app_daily_2024"/cam/"height_estimates.csv"
        if not f.exists():
            models = models or Models("cpu")
            files = sorted(p for p in PHOTOS_2024.rglob("*.JPG") if p.name.startswith(cam+"."))
            meta = default_metadata([p.name for p in files]); meta["camera_id"] = cam
            res = analyse(models, {p.name: p for p in files}, meta, Config(cm_per_px=0.344881, expected_plants_by_camera={cam: 6}, annotate=False, keep_masks=False),
                          progress=lambda stage, i, n, m: print(f"[{stage} {i}/{n}] {m}", flush=True) if stage == "prepare" else None,
                          cache_dir=WORK/"app_cache_2024")
            f.parent.mkdir(parents=True, exist_ok=True); res.heights.to_csv(f, index=False)
            for w in res.warnings: print("warning:", w)
        H.append(pd.read_csv(f))
    A = pd.concat(H, ignore_index=True); A.to_csv(out("app_daily_2024.csv"), index=False)
    print(f"{A.filename.nunique()} images with at least one tracked plant, {len(A)} plant-image rows")
    if (DATA/"app_daily_2024.csv").exists():
        ref = pd.read_csv(DATA/"app_daily_2024.csv")
        print("identical to data/app_daily_2024.csv:", ref.shape == A.shape and bool(np.allclose(ref.height_cm, A.height_cm, atol=1e-6, equal_nan=True)))
