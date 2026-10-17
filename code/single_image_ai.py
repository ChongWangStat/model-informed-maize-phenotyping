"""The single-image AI prediction (manuscript, Section 2.6, Validation design): the image AI with nothing else.

The pose detector of Section 2.3 (app/models/maize_pose_2021_best.pt) is run ONCE on each image at its standard inference
settings (input size 640 px, confidence 0.05, IoU 0.5), every detection is kept, and a plant's height is the distance from
the top keypoint to the root keypoint in pixels times the recorded-geometry scale (0.344881 cm/px in 2024, 0.415886 cm/px in
2021). No augmentation, no segmentation, no prior and no other image. The measured plant is identified afterwards, for
scoring only, by the 45-px rule used for every method: the detection whose root lies nearest the record's stem column.

Needs the photographs (see paths.py) and ultralytics 8.4.100 (pip install ultralytics==8.4.100; later releases change the
letterbox resize and move every height by up to 0.07 %).
Writes results/single_image_ai_<year>.csv (plant, date, manual, S_h_cm, S_found, n_det, dx), compared with data/.
Usage: python single_image_ai.py [2024,2021]"""
import sys
import numpy as np, pandas as pd
from PIL import Image
from paths import DATA, PHOTOS_2021, POSE_WEIGHTS as MODEL, SCALE, image_2024, out
MATCH = 45.0
_model = None
def detect(path):
    """one pass of the detector; rows (x_root, y_root, y_top) from the two keypoints (0 = top, 1 = root) and the confidence"""
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(str(MODEL))
    r = _model.predict(source=Image.open(path).convert("RGB"), imgsz=640, conf=0.05, iou=0.5, max_det=200, device="cpu", verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0: return np.zeros((0, 4))
    k = r.keypoints.xy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
    return np.c_[k[:, 1, 0], k[:, 1, 1], k[:, 0, 1], cf]
def score(rec, imgpath, year):
    rows = []; cache = {}
    for r in rec.itertuples():
        f = imgpath(r)
        if f not in cache: cache[f] = detect(f)
        A = cache[f]
        if len(A) == 0:
            rows.append(dict(plant=r.uid, date=r.date, manual=r.manual, S_h_cm=np.nan, S_found=False, n_det=0, dx=np.nan)); continue
        d = np.abs(A[:, 0]-r.x_root); j = int(np.argmin(d)); ok = d[j] <= MATCH
        rows.append(dict(plant=r.uid, date=r.date, manual=r.manual, S_h_cm=SCALE[year]*(A[j, 1]-A[j, 2]) if ok else np.nan,
                         S_found=bool(ok), n_det=len(A), dx=float(d[j])))
    S = pd.DataFrame(rows); S.to_csv(out(f"single_image_ai_{year}.csv"), index=False)
    e = S.S_h_cm-S.manual; k = e.notna()
    ref = pd.read_csv(DATA/f"single_image_ai_{year}.csv")
    print(f"{year}: found {k.sum()} of {len(S)}; bias {e[k].mean():+.1f} RMSE {np.sqrt((e[k]**2).mean()):.1f} MAE {e[k].abs().mean():.1f}; "
          f"max |difference| from data/single_image_ai_{year}.csv {np.nanmax(np.abs(ref.S_h_cm.values-S.S_h_cm.values)):.1e} cm")
    return S
if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2024, 2021]
    for year in years:
        if year == 2024:
            R = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"]).rename(columns={"x_col": "x_root"})
            score(R, lambda r: str(image_2024(r.image)), 2024)
        else:
            R = pd.read_csv(DATA/"records_2021.csv", parse_dates=["date"])
            score(R, lambda r: str(PHOTOS_2021/r.image), 2021)
