"""Stage 2 of the daily rerun (R1-4, R2-4): the application's model (engine.model.run_series, frozen settings, same seed) over the
daily images of the six 2024 cameras up to the last manual date (28 July; later images are not scored and cannot change earlier
estimates), at four cadences: every image; the manual dates plus every 2nd / every 3rd image; the manual dates only.
Per-row output is saved (out/daily/<cadence>_<camera>.csv). SAM embeddings are cached on disk (shared with rev_filter.py)."""
from common import *
import numpy as np, pandas as pd, torch, time, gc
torch.set_num_threads(int(os.environ.get("REV_THREADS", "1")))
from paths import WORK, PHOTOS_2024
from plant_height_app.engine.pipeline import prepare_frame, date_from_name
from plant_height_app.engine.model import run_series, to_cm
from plant_height_app.engine.segmenter import Segmenter

class DiskSeg(Segmenter):
    def set_image(self, key, im):
        if key == self._key: return
        f = CACHE/"emb"/(str(key)+".pt"); self.pred.reset_image()
        if f.exists():
            feat, osz, isz = torch.load(f); p = self.pred; p.features = feat; p.original_size = osz; p.input_size = isz; p.is_image_set = True
        else:
            with torch.inference_mode(): self.pred.set_image(im)
            torch.save((self.pred.features.clone(), self.pred.original_size, self.pred.input_size), f)
        self._key = key

if __name__ == "__main__":
    R = pd.read_csv(PKG/"data"/"validation_stakes_2024.csv", parse_dates=["date"]); seg = DiskSeg(SAM, "cpu")
    for cam in sorted(R.cam.unique()):
        files = [p for p in sorted(p for p in PHOTOS_2024.rglob("*.JPG") if p.name.startswith(cam+".")) if date_from_name(p.name) <= pd.Timestamp("2024-07-28")]
        man = set(R[R.cam == cam].date); frames = None
        for cad in ("daily", "every2", "every3", "manual"):
            fo = OUT/"daily"/f"{cad}_{cam}.csv"
            if fo.exists(): continue
            if frames is None:
                frames = []
                for p in files: fr = prepare_frame(None, p.name, p, WORK/"app_cache_2024"); fr["date"] = date_from_name(p.name); frames.append(fr)
            k = dict(daily=1, every2=2, every3=3, manual=10**6)[cad]
            sel = [fr for i, fr in enumerate(frames) if (i % k == 0 and k < 10**6) or fr["date"] in man]
            t0 = time.time(); rows, tracks = run_series(sel, seg, SCALE24/frames[0]["resize"])
            F = to_cm(rows, SCALE24/frames[0]["resize"]); F["camera_id"] = cam; F["cadence"] = cad; F.to_csv(fo, index=False)
            print(f"{cam} {cad}: {len(sel)} images, {len(F)} rows, {time.time()-t0:.0f}s", flush=True)
        frames = None; gc.collect()
    print("done")
