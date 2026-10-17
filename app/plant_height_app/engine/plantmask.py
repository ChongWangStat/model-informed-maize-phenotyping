"""Plant-pixel mask: the KAT4IA classifier of Guo et al. (2021) evaluated with its published weights.
Their rule, ported from seg_funcs.R: for every pixel the 3x3 RGB neighbourhood as 27 features (9 R, then 9 G, then 9 B,
column-major), a 27-1024-512-1 multilayer perceptron with ReLU hidden layers and a sigmoid output, threshold 0.5.
The weights are read from the released PlantMod2.hdf5 with h5py and applied in numpy."""
from __future__ import annotations
import numpy as np, h5py

def load_mlp(path):
    with h5py.File(path, "r") as h:
        g = h["model_weights"]; layers = []
        for name in g.attrs["layer_names"]:
            name = name.decode() if isinstance(name, bytes) else name
            wn = list(g[name].attrs.get("weight_names", []))
            if not wn: continue
            arrs = {(w.decode() if isinstance(w, bytes) else w): np.array(g[name][w]) for w in wn}
            kernel = [v for k, v in arrs.items() if v.ndim == 2][0]; bias = [v for k, v in arrs.items() if v.ndim == 1][0]
            layers.append((kernel.astype(np.float32), bias.astype(np.float32)))
    assert [l[0].shape for l in layers] == [(27, 1024), (1024, 512), (512, 1)], [l[0].shape for l in layers]
    return layers

def features_27(img: np.ndarray) -> np.ndarray:
    H, W, _ = img.shape; pad = np.zeros((H+2, W+2, 3), np.float32); pad[1:-1, 1:-1] = img; feats = []
    for c in range(3):
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1): feats.append(pad[1+di:H+1+di, 1+dj:W+1+dj, c])
    return np.stack(feats, -1).reshape(-1, 27)

def plant_mask(img_rgb_uint8: np.ndarray, layers, thres: float = 0.5, batch: int = 65536) -> np.ndarray:
    x = np.asarray(img_rgb_uint8, np.float32)/255.0; F = features_27(x); out = np.empty(len(F), np.float32)
    (W1, b1), (W2, b2), (W3, b3) = layers
    for i in range(0, len(F), batch):
        a = np.maximum(F[i:i+batch] @ W1 + b1, 0); a = np.maximum(a @ W2 + b2, 0); z = a @ W3 + b3
        out[i:i+batch] = np.where(z[:, 0] >= 0, 1.0/(1.0+np.exp(-np.abs(z[:, 0]))), np.exp(-np.abs(z[:, 0]))/(1.0+np.exp(-np.abs(z[:, 0]))))   # overflow-free logistic
    return (out >= thres).reshape(x.shape[:2])
