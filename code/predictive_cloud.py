"""Pose proposals (Section 2.3, "Pose proposals"): an approximate predictive distribution of the pose detector by
test-time augmentation. The checkpoint has no dropout layers and Ultralytics offers no test-time augmentation for pose,
so every image is passed 36 times: 6 input scales (512-832 px) x 2 horizontal flips x 3 gamma values, at confidence 0.05
and IoU 0.5; every detection of every pass is kept and mapped back to the original image coordinates.
Images: those of the manual-measurement dates (2024: the 34 images of data/validation_stakes_2024.csv; 2021: the 24 of
data/records_2021.csv).   Needs the photographs and ultralytics 8.4.100.
Writes results/predictive_cloud_<year>.csv (every proposal with its box and both keypoints) and
results/proposals_<year>.csv (the replay input: root, box top, confidence), compared with data/proposals_<year>.csv.
Usage: python predictive_cloud.py [2024,2021]"""
import sys, numpy as np, pandas as pd
from PIL import Image
from paths import DATA, PHOTOS_2021, POSE_WEIGHTS, image_2024, out

SCALES = [512, 576, 640, 704, 768, 832]; FLIPS = [False, True]; GAMMAS = [0.8, 1.0, 1.25]


def passes(model, im0):
    """the 36 augmented passes of one image; one row per detection, in original-image pixels"""
    W, H = im0.size; rows = []
    for s in SCALES:
        for f in FLIPS:
            for g in GAMMAS:
                im = im0.transpose(Image.FLIP_LEFT_RIGHT) if f else im0
                if g != 1.0: im = Image.fromarray((255*(np.asarray(im, np.float32)/255)**g).astype(np.uint8))
                res = model.predict(source=im, imgsz=s, conf=0.05, iou=0.50, max_det=200, device="cpu", save=False, verbose=False)[0]
                if res.boxes is None or len(res.boxes) == 0: continue
                xyxy = res.boxes.xyxy.cpu().numpy(); conf = res.boxes.conf.cpu().numpy(); kxy = res.keypoints.xy.cpu().numpy()
                for k in range(len(xyxy)):
                    x1, y1, x2, y2 = xyxy[k]; xt, yt = kxy[k, 0]; xr, yr = kxy[k, 1]
                    if f: x1, x2, xt, xr = W-x2, W-x1, W-xt, W-xr
                    rows.append(dict(scale=s, flip=int(f), gamma=g, det=k, conf=float(conf[k]), x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                                     x_top=float(xt), y_top=float(yt), x_root=float(xr), y_root=float(yr)))
    return rows, W, H


if __name__ == "__main__":
    from ultralytics import YOLO
    model = YOLO(str(POSE_WEIGHTS))
    for year in ([int(y) for y in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2024, 2021]):
        if year == 2024:
            R = pd.read_csv(DATA/"validation_stakes_2024.csv")[["cam", "date", "image"]].drop_duplicates().sort_values(["cam", "date"])
            where = lambda r: image_2024(r.image)
        else:
            R = pd.read_csv(DATA/"records_2021.csv")[["cam", "date", "image"]].drop_duplicates().sort_values(["cam", "date"])
            where = lambda r: PHOTOS_2021/r.image
        rows = []
        for i, r in enumerate(R.itertuples(), 1):
            pr, W, H = passes(model, Image.open(where(r)).convert("RGB"))
            rows += [dict(camera=r.cam, date=r.date, image=r.image, W=W, H=H, **p) for p in pr]
            print(f"[{i}/{len(R)}] {r.cam} {r.date}: {len(pr)} proposals ({len(pr)/36:.1f} per pass)", flush=True)
        C = pd.DataFrame(rows); C.to_csv(out(f"predictive_cloud_{year}.csv"), index=False)
        Q = C[["camera", "date", "image", "x_root", "y_root", "y1", "conf"]].rename(columns={"y1": "y_box_top"})
        Q.to_csv(out(f"proposals_{year}.csv"), index=False)
        ref = pd.read_csv(DATA/f"proposals_{year}.csv")
        cols = ["x_root", "y_root", "y_box_top", "conf"]
        a = ref.sort_values(["image"]+cols)[cols].to_numpy(); b = Q.sort_values(["image"]+cols)[cols].to_numpy()
        if year == 2021: a, b = a.astype(np.float32), b.astype(np.float32)        # the 2021 proposals were recorded in single precision
        same = a.shape == b.shape and bool((a == b).all())
        print(f"{year}: {len(Q)} proposals from {Q.image.nunique()} images; identical to data/proposals_{year}.csv: {same}"
              + ("" if same or a.shape != b.shape else f" (max |difference| {np.abs(a-b).max():.2e} px)"))
