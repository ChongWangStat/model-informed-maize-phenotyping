"""Frame registration between two images of the same camera from static scene structure: gradient-magnitude
images of the upper half (horizon, pole, distant field), cross-correlated by FFT with the peak restricted to
|dx|,|dy| <= lim. Returns (dy, dx): content in image b is shifted by (dy, dx) relative to a (positive dy = down)."""
import numpy as np
from PIL import Image
from scipy import ndimage
def prep(im, top=0.0, bottom=0.55):
    g = np.asarray(im.convert("L"), np.float32); H = g.shape[0]; g = g[int(H*top):int(H*bottom)]
    g = ndimage.gaussian_filter(g, 1.5); gx = ndimage.sobel(g, 1); gy = ndimage.sobel(g, 0); e = np.hypot(gx, gy)
    e = e-e.mean(); e *= np.hanning(e.shape[0])[:, None]*np.hanning(e.shape[1])[None, :]
    return e
def frame_shift(a, b, lim=90):
    A, B = prep(a), prep(b)
    F = np.fft.fft2(A)*np.conj(np.fft.fft2(B)); F /= (np.abs(F)+1e-6)
    c = np.fft.ifft2(F).real; c = np.fft.fftshift(c); cy, cx = np.array(c.shape)//2
    win = c[cy-lim:cy+lim+1, cx-lim:cx+lim+1]; iy, ix = np.unravel_index(np.argmax(win), win.shape)
    peak = win[iy, ix]; second = np.sort(win.ravel())[-2]
    # a peak at (iy, ix) means b = a shifted by (iy-lim, ix-lim) ... sign: A*conj(B) peaks at shift of B relative to A
    return float(lim-iy), float(lim-ix), float(peak/(win.std()+1e-9))
if __name__ == "__main__":                      # the registration of every measurement-date frame against the camera's first frame
    import pandas as pd
    from paths import DATA, PHOTOS_2021, image_2024
    R21 = pd.read_csv(DATA/"records_2021.csv")
    for cam in sorted(R21.cam.unique()):
        fs = sorted(PHOTOS_2021.glob(f"{cam}_2021-*.JPG")); a = Image.open(fs[0]).convert("RGB")
        for f in fs[1:]:
            b = Image.open(f).convert("RGB"); dy, dx, snr = frame_shift(a, b); print(f"2021 {cam} {fs[0].name[-14:-4]} -> {f.name[-14:-4]}: dy {dy:+6.1f} dx {dx:+6.1f} snr {snr:5.1f}")
    V = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"])
    for cam, g in V.groupby("cam"):
        imgs = g.sort_values("date").image.unique(); a = Image.open(image_2024(imgs[0])).convert("RGB")
        for img in imgs[1:]:
            b = Image.open(image_2024(img)).convert("RGB"); dy, dx, snr = frame_shift(a, b); print(f"2024 {cam[:12]} {imgs[0][-24:-14]} -> {img[-24:-14]}: dy {dy:+6.1f} dx {dx:+6.1f} snr {snr:5.1f}")
