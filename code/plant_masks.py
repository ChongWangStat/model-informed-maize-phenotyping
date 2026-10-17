"""Plant-pixel masks of every image: the KAT4IA classifier (published PlantMod2.hdf5, their 27-feature rule, threshold 0.5),
evaluated in numpy by the application's own implementation (app/plant_height_app/engine/plantmask.py), on the stored frame
(no resize: its pixel scale already matches the authors' working grid, so their pixel-unit thresholds stay in regime).
The masks are used by the model (instance extents) and by the ported KAT4IA and SS-CNN pipelines.
Writes work/kat4ia_masks_<year>/<image>.png.   Usage: python plant_masks.py [2024,2021] [all]
Without "all", only the images of the manual-measurement dates are processed (enough for the model); KAT4IA and SS-CNN
given the images cumulatively need every daily image of 2024."""
import sys, time, numpy as np, pandas as pd
from PIL import Image
from paths import DATA, WORK, PHOTOS_2024, PHOTOS_2021, APP, weight, image_2024
sys.path.insert(0, str(APP))
from plant_height_app.engine.plantmask import load_mlp, plant_mask

years = [int(y) for y in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2024, 2021]
every = "all" in sys.argv[2:]
layers = load_mlp(weight("kat4ia"))
for year in years:
    if year == 2024:
        imgs = sorted(PHOTOS_2024.rglob("*.JPG")) if every else [image_2024(n) for n in sorted(pd.read_csv(DATA/"validation_stakes_2024.csv").image.unique())]
    else:
        imgs = sorted(PHOTOS_2021.glob("*.JPG")) if every else [PHOTOS_2021/n for n in sorted(pd.read_csv(DATA/"records_2021.csv").image.unique())]
    OUT = WORK/f"kat4ia_masks_{year}"; OUT.mkdir(parents=True, exist_ok=True); print(year, len(imgs), "images", flush=True)
    for i, p in enumerate(imgs, 1):
        o = OUT/(p.stem+".png")
        if o.exists(): continue
        t = time.time(); m = plant_mask(np.asarray(Image.open(p).convert("RGB")), layers)
        Image.fromarray((m*255).astype(np.uint8)).save(o)
        print(f"[{i}/{len(imgs)}] {p.name} plant fraction {m.mean():.3f} {time.time()-t:.1f}s", flush=True)
print("done")
