"""Frame registration between two images of the same camera from static scene structure: gradient-magnitude images of the
upper half (horizon, pole, distant field), cross-correlated by FFT with the peak restricted to |dx|,|dy| <= lim.
Returns (dy, dx, snr): content in image b is shifted by (dy, dx) relative to a (positive dy = down)."""
import numpy as np
from scipy import ndimage
def _prep(im, top=0.0, bottom=0.55):
    g = np.asarray(im.convert("L"), np.float32); H = g.shape[0]; g = g[int(H*top):int(H*bottom)]
    g = ndimage.gaussian_filter(g, 1.5); gx = ndimage.sobel(g, 1); gy = ndimage.sobel(g, 0); e = np.hypot(gx, gy)
    e = e-e.mean(); e *= np.hanning(e.shape[0])[:, None]*np.hanning(e.shape[1])[None, :]
    return e
def frame_shift(a, b, lim=90):
    A, B = _prep(a), _prep(b)
    F = np.fft.fft2(A)*np.conj(np.fft.fft2(B)); F /= (np.abs(F)+1e-6)
    c = np.fft.ifft2(F).real; c = np.fft.fftshift(c); cy, cx = np.array(c.shape)//2
    win = c[cy-lim:cy+lim+1, cx-lim:cx+lim+1]; iy, ix = np.unravel_index(np.argmax(win), win.shape)
    peak = win[iy, ix]
    return float(lim-iy), float(lim-ix), float(peak/(win.std()+1e-9))
