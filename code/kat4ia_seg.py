"""Port of seg_funcs.R: resize, 3x3 RGB neighbourhood -> 27 features (9 R, 9 G, 9 B), MLP, threshold 0.5."""
import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from PIL import Image
from load_models import kat4ia_model

def features_27(img):                       # img: float32 [H, W, 3] in 0..1
    H, W, _ = img.shape
    pad = np.zeros((H + 2, W + 2, 3), np.float32); pad[1:-1, 1:-1] = img
    feats = []
    for c in range(3):                      # R block, then G, then B  (as.vector is column-major: (i-1..i+1) x (j-1..j+1))
        for dj in (-1, 0, 1):               # column-major: j varies slowest
            for di in (-1, 0, 1):
                feats.append(pad[1 + di:H + 1 + di, 1 + dj:W + 1 + dj, c])
    return np.stack(feats, -1).reshape(-1, 27)

def segment(img_path, model, size_wh=(1000, 750), thres=0.5, batch=200000):
    """size_wh = (width, height) of the working grid; the published pipeline uses (1000, 750) for 2061x1546 photos."""
    im = Image.open(img_path).convert("RGB").resize(size_wh, Image.BILINEAR)
    x = np.asarray(im, np.float32) / 255.0
    F = features_27(x)
    p = np.concatenate([model.predict(F[i:i + batch], verbose=0)[:, 0] for i in range(0, len(F), batch)])
    return (p >= thres).reshape(x.shape[0], x.shape[1]).astype(np.uint8), p.reshape(x.shape[:2])

if __name__ == "__main__":                  # fidelity check against the authors' shipped masks (their repository, paths.KAT4IA_REPO)
    import glob
    from paths import KAT4IA_REPO
    m = kat4ia_model()
    raws = sorted(glob.glob(str(KAT4IA_REPO/"segmentation"/"CAM322"/"*.JPG")))
    for p in [raws[0], raws[40], raws[-1]]:
        mine, _ = segment(p, m)
        theirs = (np.asarray(Image.open(p.replace("/CAM322/", "/CAM322_seg/")).convert("L"), np.float32) / 255 >= 0.5).astype(np.uint8)
        inter = (mine & theirs).sum(); union = (mine | theirs).sum()
        print(os.path.basename(p), f"mine {mine.mean():.3f} theirs {theirs.mean():.3f}  IoU {inter/union:.3f}  pixel agreement {(mine==theirs).mean():.4f}")
