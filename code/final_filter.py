"""Final model, both years. Prefix-causal particle filter; SAM prompted from the prior inside the loop; two likelihood
channels (pose box tops, one-sided shortfall; instance extent, located) evaluated at h + b, where b is a plant-specific
offset between the tip the image channels see and the tip the hand measures, b ~ N(0, tau^2) a priori and carried
unchanged through the season. b is not identified by images alone, so it widens every posterior interval by tau
without moving the point estimate away from what the channels and the growth prior say.
Adapters: data2024(), data2021(). Picture alone = first-sight step at every record (flat prior, offset integrated)."""
import numpy as np, pandas as pd, time
from PIL import Image
from scipy import ndimage
from likelihoods import loglik_onesided, loglik_located
from paths import DATA, WORK, PHOTOS_2021, image_2024, weight


class _Predictor:
    """Segment Anything ViT-B predictor, loaded on first use (the replay never loads it)."""
    _p = None
    def _get(self):
        if _Predictor._p is None:
            from segment_anything import sam_model_registry, SamPredictor
            _Predictor._p = SamPredictor(sam_model_registry["vit_b"](checkpoint=str(weight("sam"))))
        return _Predictor._p
    def __getattr__(self, k): return getattr(self._get(), k)
    def __setattr__(self, k, v): setattr(self._get(), k, v)
pred = _Predictor()
_EMB = {}
def set_image_cached(key, im):
    if key in _EMB:
        f, osz, isz = _EMB[key]; pred.features = f; pred.original_size = osz; pred.input_size = isz; pred.is_image_set = True
    else:
        pred.set_image(im); _EMB[key] = (pred.features, pred.original_size, pred.input_size)

def pan(prev_x, cx, bw=12.0, lim=220):
    if len(prev_x) == 0 or len(cx) == 0: return 0.0
    d = np.subtract.outer(cx, prev_x).ravel(); g = np.arange(-lim, lim+1.0)
    return float(g[np.exp(-0.5*((g[:, None]-d[None, :])/bw)**2).sum(1).argmax()])

def sam_extent(plant_mask, px, yg, Hexp, neg_xy, W, H):
    pos = np.array([[px, yg-8], [px, yg-0.3*Hexp], [px, yg-0.6*Hexp]])
    neg = [[px, 40]] + list(neg_xy) + [[max(0, px-110), yg-0.3*Hexp], [min(W-1, px+110), yg-0.3*Hexp]]
    pts = np.vstack([pos, np.array(neg)]); lab = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    masks, scores, _ = pred.predict(point_coords=pts, point_labels=lab, multimask_output=True)
    cands = []
    for mk in masks:
        mk2 = mk & plant_mask; labs, nl = ndimage.label(mk2)
        hit = [labs[int(min(H-1, max(0, py))), int(min(W-1, max(0, qx)))] for qx, py in pos]; hit = [l for l in hit if l > 0]
        if not hit:
            ys, xs = np.where(labs > 0)
            if len(ys) == 0: continue
            d = np.hypot(ys-(yg-8), xs-px); j = np.argmin(d)
            if d[j] > 25: continue
            hit = [labs[ys[j], xs[j]]]
        comp = np.isin(labs, hit); ys = np.where(comp.any(1))[0]
        cands.append((comp.sum(), yg-ys.min(), comp))
    if not cands: return np.nan, None, pts, lab
    cands.sort(key=lambda c: c[0]); area, ext, comp = cands[-1]
    return float(ext), comp, pts, lab

# ---------------------------------------------------------------- data adapters
class Data2024:
    """records: uid, cam, date, x_root, manual, image (the 232 stake-based records, data/validation_stakes_2024.csv);
    proposals per (cam, date): x_root, y_root, box top, confidence of every detection of the 36 passes (data/proposals_2024.csv)."""
    scale = 0.344881; year = 2024
    def __init__(self):
        R = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"])
        self.rec = pd.DataFrame(dict(uid=R.uid, cam=R.cam, date=R.date, x_root=R.x_col, manual=R.manual, image=R.image))
        self.T = pd.read_csv(DATA/"proposals_2024.csv", parse_dates=["date"]).rename(columns={"y_box_top": "y1"})
        self.MASK = WORK/"kat4ia_masks_2024"
    def proposals(self, cam, t):
        P = self.T[(self.T.camera == cam) & (self.T.date == t)]
        return np.c_[P.x_root.values, P.y_root.values, P.y1.values, P.conf.values]
    def image(self, cam, t, here):
        img = here.image.iloc[0]; im = np.asarray(Image.open(image_2024(img)).convert("RGB"))
        mask = np.asarray(Image.open(self.MASK/f"{img[:-4]}.png").convert("L")) > 127
        return img, im, mask

class Data2021:
    """records: the 61 manual heights of 2021 (data/records_2021.csv); proposals per image as recorded (single precision,
    data/proposals_2021.csv)."""
    scale = 0.415886; year = 2021
    def __init__(self):
        self.rec = pd.read_csv(DATA/"records_2021.csv", parse_dates=["date"])
        Q = pd.read_csv(DATA/"proposals_2021.csv")
        self.tta = {img: g[["x_root", "y_root", "y_box_top", "conf"]].to_numpy(np.float32) for img, g in Q.groupby("image", sort=False)}
        self.IMG = PHOTOS_2021; self.MASK = WORK/"kat4ia_masks_2021"
    def proposals(self, cam, t):
        return self.tta[f"{cam}_{pd.Timestamp(t):%Y-%m-%d}.JPG"]        # x_root, y_root, box top, conf
    def image(self, cam, t, here):
        img = here.image.iloc[0]; im = np.asarray(Image.open(self.IMG/img).convert("RGB"))
        mask = np.asarray(Image.open(self.MASK/f"{img[:-4]}.png").convert("L")) > 127
        return img, im, mask

# ---------------------------------------------------------------- the filter
def run(D, tau=25.0, sig_e=25.0, sig_short=25.0, s_noise=6.0, eps=0.10, s_out=15.0, qh=4.0, qg=1.0, g0=(6.0, 3.0), gate=40.0, N=5000,
        k_ground=5, gated=True, seed=20260916, use_sam=True, verbose=True, maskdir=None):
    rng = np.random.default_rng(seed); out = {}; t0 = time.time()
    for cam, cd in D.rec.groupby("cam"):
        st = {}
        for t in sorted(cd.date.unique()):
            P = D.proposals(cam, t); here = cd[cd.date == t]
            if len(P) == 0: continue
            img, im, plant_mask = D.image(cam, t, here); H, W = im.shape[:2]; set_image_cached(img, im)
            dx = pan(np.array([v["x"] for v in st.values()]), P[:, 0]) if st else 0.0
            pos_today = {u: st[u]["x"]+dx for u in st}
            for _, r in here.iterrows():
                if r.uid not in pos_today: pos_today[r.uid] = float(r.x_root)
            for _, r in here.iterrows():
                u = r.uid; first = u not in st; px = float(r.x_root) if first else st[u]["x"]+dx
                pr = P[np.abs(P[:, 0]-px) <= gate]
                if len(pr) < 3: pr = P[[int(np.argmin(np.abs(P[:, 0]-px)))]]
                w = pr[:, 3]/pr[:, 3].sum()
                if first:
                    yg = float((w*pr[:, 1]).sum()); n_g = 1; hj = yg-pr[:, 2]
                    h = rng.uniform(hj.min()-20, hj.max()+60, N); g = rng.normal(g0[0], g0[1], N); b = rng.normal(0, tau, N); Hexp = float(np.max(hj))
                else:
                    Sx = st[u]; dt = max(1, (pd.Timestamp(t)-Sx["t"]).days); yg, n_g = Sx["yg"], Sx["n_g"]
                    if n_g < k_ground: yg = (yg*n_g+float((w*pr[:, 1]).sum()))/(n_g+1); n_g += 1
                    g = Sx["g"]+rng.normal(0, qg*np.sqrt(dt), N); h = Sx["h"]+g*dt+rng.normal(0, qh*np.sqrt(dt), N); b = Sx["b"]; hj = yg-pr[:, 2]
                    Hexp = float(h.mean())
                prior_mean, prior_sd = float(h.mean()), float(h.std())
                neg_xy = [[ox, yg-0.3*Hexp] for ou, ox in pos_today.items() if ou != u]
                ext, comp, pts, lab = sam_extent(plant_mask, px, yg, Hexp, neg_xy, W, H) if use_sam else (np.nan, None, np.zeros((0, 2)), np.zeros(0))
                if maskdir is not None and comp is not None:
                    Path(maskdir).mkdir(exist_ok=True); Image.fromarray((comp*255).astype(np.uint8)).save(Path(maskdir)/f"{u}__{pd.Timestamp(t).date()}.png")
                hb = h + b                                              # what the image channels see
                ll = loglik_onesided(hb, hj, w, sig_short, s_noise, eps, s_out)
                used = bool(np.isfinite(ext) and ((not gated) or ext >= np.max(hj)))
                if used: ll = ll+loglik_located(hb, float(ext), sig_e, eps, s_out)
                wts = np.exp(ll-ll.max()); wts /= wts.sum(); idx = rng.choice(N, N, p=wts); h, g, b = h[idx], g[idx], b[idx]
                st[u] = dict(x=float((w*pr[:, 0]).sum()), yg=yg, n_g=n_g, h=h, g=g, b=b, t=pd.Timestamp(t))
                out[(u, pd.Timestamp(t))] = dict(h=float(h.mean()), q05=float(np.quantile(h, .05)), q95=float(np.quantile(h, .95)), q10=float(np.quantile(h, .10)), q90=float(np.quantile(h, .90)),
                    sd=float(h.std()), first=first, prior_mean=prior_mean, prior_sd=prior_sd, ext_used=used, ext_px=float(ext) if np.isfinite(ext) else np.nan,
                    pose_top=float(np.max(hj)), yg=yg, px=px, g=float(g.mean()), b=float(b.mean()), Hexp=Hexp, dx=dx, prompts=pts.tolist(), labels=lab.tolist(), manual=float(r.manual), cam=cam)
            if verbose: print(f"{D.year} {cam[:12]} {pd.Timestamp(t).date()} {time.time()-t0:6.0f}s", flush=True)
    return out

def run_flat(D, tau=25.0, sig_e=25.0, sig_short=25.0, s_noise=6.0, eps=0.10, s_out=15.0, gate=40.0, gated=True, use_sam=True):
    """Picture alone: flat prior over h, channels evaluated at h+b with b ~ N(0,tau^2) integrated out (Gaussian convolution)."""
    grid = np.linspace(0, 900, 1801); step = grid[1]-grid[0]; out = {}
    kern = np.exp(-0.5*(np.arange(-4*tau, 4*tau+step, step)/tau)**2); kern /= kern.sum()
    for cam, cd in D.rec.groupby("cam"):
        for t in sorted(cd.date.unique()):
            P = D.proposals(cam, t); here = cd[cd.date == t]
            if len(P) == 0: continue
            img, im, plant_mask = D.image(cam, t, here); H, W = im.shape[:2]; set_image_cached(img, im)
            for _, r in here.iterrows():
                u = r.uid; px = float(r.x_root); pr = P[np.abs(P[:, 0]-px) <= gate]
                if len(pr) < 3: pr = P[[int(np.argmin(np.abs(P[:, 0]-px)))]]
                w = pr[:, 3]/pr[:, 3].sum(); yg = float((w*pr[:, 1]).sum()); hj = yg-pr[:, 2]; Hexp = float(np.max(hj))
                neg_xy = [[float(ox), yg-0.3*Hexp] for ou, ox in zip(here.uid, here.x_root) if ou != u]
                ext, comp, pts, lab = sam_extent(plant_mask, px, yg, Hexp, neg_xy, W, H) if use_sam else (np.nan, None, None, None)
                ll = loglik_onesided(grid, hj, w, sig_short, s_noise, eps, s_out)
                used = bool(np.isfinite(ext) and ((not gated) or ext >= np.max(hj)))
                if used: ll = ll+loglik_located(grid, float(ext), sig_e, eps, s_out)
                L = np.exp(ll-ll.max()); pp = np.convolve(L, kern, mode="same") if tau > 0 else L; pp /= pp.sum()
                mu = float((grid*pp).sum()); cdf = np.cumsum(pp); q = lambda a: float(grid[min(len(grid)-1, np.searchsorted(cdf, a))])
                out[(u, pd.Timestamp(t))] = dict(h=mu, q05=q(.05), q95=q(.95), q10=q(.10), q90=q(.90), sd=float(np.sqrt((pp*(grid-mu)**2).sum())), first=True,
                    ext_used=used, ext_px=float(ext) if np.isfinite(ext) else np.nan, pose_top=float(np.max(hj)), yg=yg, px=px, manual=float(r.manual), cam=cam)
    return out

def to_frame(o, D, prefix=""):
    rows = []
    for (u, t), a in o.items():
        rows.append(dict(plant=u, date=t, cam=a["cam"], manual=a["manual"], **{prefix+k: v for k, v in a.items() if k not in ("prompts", "labels", "manual", "cam")}))
    F = pd.DataFrame(rows).sort_values(["plant", "date"]).reset_index(drop=True)
    for c in ["h", "q05", "q95", "q10", "q90", "sd", "prior_mean", "prior_sd", "ext_px", "pose_top"]:
        if prefix+c in F: F[prefix+c+"_cm"] = D.scale*F[prefix+c]
    return F

def summarize(F, col, by):
    rows = []
    for k, g in F.groupby(by, sort=False):
        e = (g[col]-g.manual).dropna()
        rows.append(dict(**{by: k}, n=len(e), bias=e.mean(), RMSE=np.sqrt((e**2).mean()), MAE=e.abs().mean()))
    return pd.DataFrame(rows)
