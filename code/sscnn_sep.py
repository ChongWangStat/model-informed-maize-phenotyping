"""Port of plant_separation.R (SS-CNN): SLIC superpixels on the plant-masked photo, 33x33 patches around sampled
plant pixels, published SS_CNN.hdf5 classifier, superpixel-level vote, `cut` rule. Output: foreground-plant mask."""
import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from PIL import Image
from skimage.segmentation import slic
from load_models import sscnn_model

def separate(img_rgb01, seg, model, cut, l=16, thres=0.8, n_seg=2000, compact=0.025, rng=None):
    """img_rgb01: float [H,W,3] 0..1 at the mask's grid; seg: 0/1 [H,W]; cut: 1-based row; returns fg mask (1 = foreground plant)."""
    rng = rng or np.random.default_rng(0)
    H, W = seg.shape
    img1 = img_rgb01 * seg[..., None]
    labels = slic(img1, n_segments=n_seg, compactness=compact, start_label=1, channel_axis=-1)
    rows, cols = np.where(seg[l:H - l, l:W - l] == 1); rows += l; cols += l          # interior plant pixels (R: (l1+1):(r-l1))
    fg = np.zeros((H, W), np.uint8)
    lab_at = labels[rows, cols]
    order = np.argsort(lab_at, kind="stable"); lab_sorted = lab_at[order]
    bounds = np.flatnonzero(np.diff(lab_sorted)) + 1
    groups = np.split(order, bounds)
    patches, meta = [], []
    for g in groups:
        nn = len(g)
        r, c = rows[g], cols[g]
        Z = (r + 1 <= cut).astype(float)                                              # R rows are 1-based
        if nn >= 10:
            idx = rng.choice(nn, int(np.floor(nn ** 0.75)), replace=False); rs, cs, Zs = r[idx], c[idx], Z[idx]
        else:
            rs, cs, Zs = r, c, Z
        for rr, cc in zip(rs, cs): patches.append(img1[rr - l:rr + l + 1, cc - l:cc + l + 1])
        meta.append((g, Zs, len(rs)))
    if not patches: return fg
    y = np.empty(len(patches)); CH = 8192                                              # chunked: keeps memory ~100 MB
    for a in range(0, len(patches), CH):
        P = model.predict(np.stack(patches[a:a + CH]).astype(np.float32), verbose=0, batch_size=4096)
        y[a:a + CH] = (P[:, 1] > P[:, 0]).astype(float)
    del patches
    k = 0
    for g, Zs, n in meta:
        yy = y[k:k + n] * Zs; k += n
        label = 1 if yy.mean() > (1 - thres) else 0                                    # 1 = background plant
        if label == 0: fg[rows[g], cols[g]] = 1
    return fg

if __name__ == "__main__":
    import glob
    from paths import SSCNN_REPO                # fidelity check against the authors' shipped separations (their repository)
    m = sscnn_model()
    raws = sorted(glob.glob(str(SSCNN_REPO/"plant_separation"/"example_plant_photos"/"*.JPG")))
    segs = sorted(glob.glob(str(SSCNN_REPO/"plant_separation"/"seg"/"*.JPG")))
    seps = sorted(glob.glob(str(SSCNN_REPO/"plant_separation"/"sep_late_stage_bw"/"*.JPG")))
    print(len(raws), len(segs), len(seps), "example / seg / sep files")
    sep_names = {os.path.basename(s) for s in seps}
    tested = 0
    for r, s in zip(raws, segs):
        if os.path.basename(s) not in sep_names: continue
        seg = (np.asarray(Image.open(s).convert("L"), np.float32) / 255 >= 0.5).astype(np.uint8)
        img = np.asarray(Image.open(r).convert("RGB").resize((seg.shape[1], seg.shape[0]), Image.NEAREST), np.float32) / 255
        mine = separate(img, seg, m, cut=380)
        theirs = (np.asarray(Image.open(SSCNN_REPO/"plant_separation"/"sep_late_stage_bw"/os.path.basename(s)).convert("L"), np.float32) / 255 >= 0.5).astype(np.uint8)
        inter = (mine & theirs).sum(); union = (mine | theirs).sum()
        print(f"{os.path.basename(s)}  plant px {seg.sum()}  fg mine {mine.sum()} theirs {theirs.sum()}  IoU {inter/union:.3f}  agreement on plant px {(mine[seg==1]==theirs[seg==1]).mean():.3f}")
        tested += 1
        if tested == 4: break
