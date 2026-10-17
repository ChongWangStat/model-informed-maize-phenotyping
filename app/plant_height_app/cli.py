"""Command line: analyse dated images of one or more fixed cameras with the released model.

  python -m plant_height_app.cli IMAGE_DIR --out RESULTS_DIR [--dates dates.csv] [--camera-id NAME] [--cm-per-px 0.344881]
                                 [--plants 6] [--particles 20000] [--numbering left_to_right|right_to_left] [--cache DIR]
Dates are read from filenames (YYYY-MM-DD) unless a CSV with columns filename, capture_datetime, camera_id is given.
Writes height_estimates.csv, tracks.csv, images.csv, run_config.json, annotated/*.png and a growth curve per plant in plots/*.png."""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import pandas as pd
try: from .engine import Config, Models, analyse, default_metadata, package
except ImportError: from engine import Config, Models, analyse, default_metadata, package  # type: ignore

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image_dir"); ap.add_argument("--out", required=True); ap.add_argument("--dates"); ap.add_argument("--camera-id", default=None)
    ap.add_argument("--cm-per-px", type=float, default=0.344881); ap.add_argument("--plants", type=int, default=6); ap.add_argument("--particles", type=int, default=20000)
    ap.add_argument("--numbering", default="left_to_right", choices=["left_to_right", "right_to_left"]); ap.add_argument("--cache", default=None); ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-masks", action="store_true", help="do not draw the instance masks on the annotated images")
    ap.add_argument("--no-annotate", action="store_true", help="skip the annotated images; each frame is freed once filtered (long series, least memory)")
    a = ap.parse_args(argv)
    d = Path(a.image_dir); files = sorted([p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")])
    if not files: sys.exit(f"no images in {d}")
    meta = default_metadata([p.name for p in files])
    if a.dates:
        sup = pd.read_csv(a.dates); sup["filename"] = sup.filename.map(lambda s: Path(str(s)).name)
        meta = meta[["filename"]].merge(sup[["filename", "capture_datetime"]+(["camera_id"] if "camera_id" in sup else [])], on="filename", how="left")
        if "camera_id" not in meta: meta["camera_id"] = "camera_1"
        meta["camera_id"] = meta.camera_id.fillna("camera_1"); meta["capture_datetime"] = meta.capture_datetime.fillna("")
    if a.camera_id: meta["camera_id"] = a.camera_id
    t0 = time.time(); models = Models(a.device, progress=lambda m, i, n: print(f"{m} {i/max(n,1):.0%}", end="\r", file=sys.stderr))
    cams = sorted(meta.camera_id.astype(str).unique())
    cfg = Config(cm_per_px=a.cm_per_px, expected_plants_by_camera={c: a.plants for c in cams}, numbering=a.numbering, particles=a.particles, device=a.device, keep_masks=not a.no_masks, annotate=not a.no_annotate)
    def prog(stage, i, n, m): print(f"[{stage} {i}/{n}] {m}", file=sys.stderr, flush=True)
    res = analyse(models, {p.name: p for p in files}, meta, cfg, progress=prog, cache_dir=Path(a.cache) if a.cache else None)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res.heights.to_csv(out/"height_estimates.csv", index=False); res.tracks.to_csv(out/"tracks.csv", index=False); res.images.to_csv(out/"images.csv", index=False)
    (out/"run_config.json").write_text(__import__("json").dumps(res.config, indent=1, default=str)); (out/"warnings.txt").write_text("\n".join(res.warnings))
    (out/"annotated").mkdir(exist_ok=True); (out/"plots").mkdir(exist_ok=True)
    for n, png in res.annotated.items(): (out/"annotated"/(Path(n).stem+".png")).write_bytes(png)
    for cam, d in res.plots.items():
        for k, png in d.items(): (out/"plots"/f"{cam}_{'all_plants' if k == 'all' else f'plant{int(k):02d}'}_growth.png").write_bytes(png)
    (out/"results.zip").write_bytes(package(res))
    H = res.heights; fr = H[H.front_row] if len(H) else H
    print(f"\n{len(files)} images, {len(cams)} camera(s), {H.track.nunique() if len(H) else 0} tracked plants, {fr.plant_id.nunique() if len(fr) else 0} front-row plants reported, {len(H)} plant-image rows, {time.time()-t0:.0f} s")
    for w in res.warnings: print("warning:", w)
    print("results in", out)

if __name__ == "__main__": main()
