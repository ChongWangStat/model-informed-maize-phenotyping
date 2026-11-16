"""Paths for the analyses added in the revision of the article. Nothing here changes the released model."""
import os, sys
from pathlib import Path
PKG = Path(__file__).resolve().parents[1]
REV = PKG/"revision"; OUT = REV/"out"; CACHE = PKG/"work"/"revision_cache"
OUT.mkdir(exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG/"code")); sys.path.insert(0, str(PKG/"app"))
MODELS = PKG/"app"/"models"
POSE = MODELS/"maize_pose_2021_best.pt"
SAM = MODELS/"sam_vit_b_01ec64.pth"; PLANTMOD = MODELS/"PlantMod2.hdf5"     # downloaded on first use of the package (code/paths.weight)
CAMS = ["C-M-0006-L", "C-M-0006-R", "C-M-0013-L", "C-M-0013-R", "C-W-0010-L", "C-W-0015-R"]
SCALE24 = 0.344881
