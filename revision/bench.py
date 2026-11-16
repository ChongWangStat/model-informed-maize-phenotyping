"""Runtime by stage of the released application on this machine (2 cores of an Intel Xeon at 2.10 GHz, 8 GB, no GPU), nothing precomputed:
36 detector passes, plant-pixel mask, segmenter image embedding, and the filter step (registration, prompts, particle update of every tracked
plant). Six consecutive mid-July images of one 2024 camera. Usage: python3 bench.py <threads>"""
import sys, time, os
from common import *
import numpy as np, pandas as pd, torch
nt = int(sys.argv[1]) if len(sys.argv) > 1 else 2; torch.set_num_threads(nt)
from PIL import Image
from paths import PHOTOS_2024
from plant_height_app.engine.proposals import load_detector, tta_proposals
from plant_height_app.engine.plantmask import load_mlp, plant_mask
from plant_height_app.engine.pipeline import date_from_name, _working_frame
from plant_height_app.engine.model import run_series
from plant_height_app.engine.segmenter import Segmenter
cam = "C-M-0013-L"; files = [p for p in sorted(p for p in PHOTOS_2024.rglob("*.JPG") if p.name.startswith(cam+".")) if pd.Timestamp("2024-07-13") <= date_from_name(p.name) <= pd.Timestamp("2024-07-18")]
det = load_detector(POSE); mlp = load_mlp(PLANTMOD); seg = Segmenter(SAM, "cpu")
im0, _ = _working_frame(files[0]); tta_proposals(det, im0, "cpu")     # warm-up, not timed
T = dict(det=[], mask=[], emb=[]); frames = []; EMB = {}
for p in files:
    im, f = _working_frame(p); arr = np.asarray(im)
    t = time.time(); prop = tta_proposals(det, im, "cpu"); T["det"].append(time.time()-t)
    t = time.time(); pm = plant_mask(arr, mlp); T["mask"].append(time.time()-t)
    t = time.time(); seg._key = None; seg.set_image(p.name, arr); T["emb"].append(time.time()-t)
    EMB[p.name] = (seg.pred.features.clone(), seg.pred.original_size, seg.pred.input_size)
    frames.append(dict(name=p.name, image=arr, proposals=prop, plant_mask=pm, resize=f, date=date_from_name(p.name)))
class Cached(Segmenter):
    def __init__(self, base): self.pred = base.pred; self.torch = base.torch; self._key = None; self.n = 0
    def set_image(self, key, im):
        feat, osz, isz = EMB[key]; p = self.pred; p.reset_image(); p.features = feat; p.original_size = osz; p.input_size = isz; p.is_image_set = True; self._key = key
    def predict(self, *a, **k): self.n += 1; return super().predict(*a, **k)
cs = Cached(seg); t = time.time(); rows, tracks = run_series(frames, cs, SCALE24); tf = (time.time()-t)/len(frames)
r = dict(threads=nt, images=len(frames), detector_36_passes=float(np.mean(T["det"])), plant_mask=float(np.mean(T["mask"])), sam_embedding=float(np.mean(T["emb"])), filter_step=tf,
         tracked_plants_per_image=len(rows)/len(frames), prompts_per_image=cs.n/len(frames)); r["total"] = r["detector_36_passes"]+r["plant_mask"]+r["sam_embedding"]+r["filter_step"]
print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()})
import json, resource; r["peak_memory_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6; print("peak memory GB", round(r["peak_memory_gb"], 1)); json.dump(r, open(OUT/f"bench_{nt}threads.json", "w"), indent=1)
