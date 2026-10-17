"""Pose proposals: the released YOLOv8-pose top/root detector run on the whole frame under test-time augmentation
(6 input scales x 2 horizontal flips x 3 gamma values = 36 passes, confidence 0.05, IoU 0.5), every detection of every
pass kept. The spread of the proposals across passes stands in for the detector's predictive distribution.

Returns an array with one row per proposal: [x_root, y_root, y_top_box, conf, x1, y1, x2, y2, x_top_kp, y_top_kp]
in the coordinates of the frame that was passed in."""
from __future__ import annotations
import numpy as np
from PIL import Image

SCALES = (512, 576, 640, 704, 768, 832); FLIPS = (False, True); GAMMAS = (0.8, 1.0, 1.25)
CONF, IOU, MAX_DET = 0.05, 0.50, 200

def load_detector(path):
    from ultralytics import YOLO
    return YOLO(str(path))

def _emit(res, W, flip, rows):
    if res.boxes is None or len(res.boxes) == 0: return
    xyxy = res.boxes.xyxy.cpu().numpy(); conf = res.boxes.conf.cpu().numpy(); kxy = res.keypoints.xy.cpu().numpy()
    for k in range(len(xyxy)):
        x1, y1, x2, y2 = xyxy[k]; xt, yt = kxy[k, 0]; xr, yr = kxy[k, 1]
        if flip: x1, x2 = W-x2, W-x1; xt = W-xt; xr = W-xr
        rows.append([xr, yr, y1, conf[k], x1, y1, x2, y2, xt, yt])

def tta_proposals(model, im: Image.Image, device: str = "cpu") -> np.ndarray:
    im0 = im.convert("RGB"); W, H = im0.size; rows = []
    arr0 = np.asarray(im0, np.float32)/255.0
    for g in GAMMAS:
        img_g = im0 if g == 1.0 else Image.fromarray((255*arr0**g).astype(np.uint8))
        for f in FLIPS:
            img = img_g.transpose(Image.FLIP_LEFT_RIGHT) if f else img_g
            for s in SCALES:
                res = model.predict(source=img, imgsz=s, conf=CONF, iou=IOU, max_det=MAX_DET, device=device, save=False, verbose=False)[0]
                _emit(res, W, f, rows)
    return np.array(rows, float).reshape(-1, 10)
