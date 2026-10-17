"""Where the package keeps its inputs and outputs. Every script imports its paths from here.

  data/      released inputs and per-record estimates (read only)
  results/   everything the scripts regenerate (created on first use)
  work/      intermediate files of the runs from photographs (plant-pixel masks, caches)
  figures/   the figures of the article as submitted (the figure scripts draw into results/figures/)

Photographs (needed only for the runs from photographs; not redistributable):
  MAIZE_PHOTOS_2024   folder holding the 2024 daily camera images, in any sub-folders (default photographs/2024)
  MAIZE_PHOTOS_2021   folder holding the 2021 images, named <camera>_<YYYY-MM-DD>.JPG (default photographs/2021)
Model weights: the pose detector is in app/models/; the segmenter (Segment Anything ViT-B) and the plant-pixel
classifier (KAT4IA PlantMod2.hdf5) are downloaded into app/models/ on first use and checked against their SHA-256."""
import os, sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
CODE = PKG/"code"
DATA = PKG/"data"
RESULTS = PKG/"results"
WORK = PKG/"work"
FIGURES = PKG/"figures"                         # the figures as submitted; the scripts draw into results/figures/
FIGURES_OUT = RESULTS/"figures"
APP = PKG/"app"
PHOTOS_2024 = Path(os.environ.get("MAIZE_PHOTOS_2024", PKG/"photographs"/"2024"))
PHOTOS_2021 = Path(os.environ.get("MAIZE_PHOTOS_2021", PKG/"photographs"/"2021"))
POSE_WEIGHTS = APP/"models"/"maize_pose_2021_best.pt"
SCALE = {2024: 0.344881, 2021: 0.415886}        # recorded camera geometry, cm per pixel
# the published code of the two comparators (only for the fidelity checks of the ports: kat4ia_seg.py, sscnn_sep.py)
KAT4IA_REPO = Path(os.environ.get("KAT4IA_REPO", PKG/"external"/"Plant-Traits-Extraction"))
SSCNN_REPO = Path(os.environ.get("SSCNN_REPO", PKG/"external"/"Plant-Traits-Extraction-2023"))
SSCNN = dict(name="SS_CNN.hdf5", sha256="4b685e3dc1696aea7696e08f8e4a4350ea42263a3dc3c156823ddd77971d5278",
             url="https://github.com/xingcheg/Plant-Traits-Extraction-2023/raw/HEAD/SS_CNN.hdf5")


def weight(key):
    """Verified local path of a weight file ("pose", "sam", "kat4ia"), downloaded on first use (app/plant_height_app/engine/weights.py)."""
    if str(APP) not in sys.path: sys.path.insert(0, str(APP))
    from plant_height_app.engine.weights import ensure
    return ensure(key)


def sscnn_weights():
    """Verified local path of the published SS-CNN classifier (app/models/SS_CNN.hdf5), downloaded on first use."""
    import hashlib, urllib.request
    p = APP/"models"/SSCNN["name"]
    if not p.exists():
        print(f"downloading {SSCNN['name']} from {SSCNN['url']}", file=sys.stderr); urllib.request.urlretrieve(SSCNN["url"], p)
    if hashlib.sha256(p.read_bytes()).hexdigest() != SSCNN["sha256"]: raise RuntimeError(f"{p}: checksum does not match")
    return p


def image_2024(name):
    """Path of a 2024 image from its file name (the images may sit in any sub-folder)."""
    p = PHOTOS_2024/name
    if p.exists(): return p
    hit = next(PHOTOS_2024.rglob(name), None)
    if hit is None: raise FileNotFoundError(f"{name} not found under {PHOTOS_2024} (set MAIZE_PHOTOS_2024)")
    return hit


def out(name):
    """Path of a regenerated output in results/ (folder created on first use)."""
    RESULTS.mkdir(exist_ok=True); return RESULTS/name
