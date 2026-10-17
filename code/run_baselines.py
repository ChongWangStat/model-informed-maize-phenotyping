"""KAT4IA (2021) and SS-CNN (2023), the published pipelines for this camera system, run AS PUBLISHED with their published
weights and parameter values on every 2024 daily image of the six cameras (one pass over the finished season):
Stage A  KAT4IA: pixel MLP -> binary mask -> front-row band -> change point (rows become inseparable) ->
         column cuts fixed from early images -> per-plant vertical extent, early images only.
Stage B  SS-CNN: after the change point, SLIC + patch CNN separates foreground from background plants ->
         per-plant vertical extent of the foreground mask, late images.
Curve    their growth-curve step (smoothing spline df 4.5 -> IQR outlier removal -> monotone correction), fitted to every
         image of a band; used by aspub_records.py (as published) and causal_baselines.py (images up to each date).
Needs every 2024 daily image (MAIZE_PHOTOS_2024), their plant-pixel masks (python plant_masks.py 2024 all) and the SS-CNN weights.
Writes the per-image heights of every band to work/baselines_2024/<camera>.csv (+ .json), scored by aspub_records.py.
Usage: python run_baselines.py"""
import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, re, datetime as dt, json
from PIL import Image
from scipy.interpolate import make_smoothing_spline
from kat4ia_height import early_sequence, late_sequence
from paths import DATA, WORK, PHOTOS_2024
def date_of(p): return dt.datetime.strptime(re.search(r"(\d{4}-\d{2}-\d{2})-\d{2}-\d{2}", p.name).group(1), "%Y-%m-%d")

def smooth_spline_df(x, y, df):
    """R smooth.spline(x, y, df): natural cubic smoothing spline with lambda chosen so trace(S) = df."""
    x = np.asarray(x, float); y = np.asarray(y, float); n = len(x)
    xs = (x - x.min()) / (x.max() - x.min() + 1e-12); o = np.argsort(xs); xs, ys = xs[o], y[o]
    xs = xs + np.arange(n) * 1e-9                                    # strictly increasing
    def trace(lam):
        return sum(make_smoothing_spline(xs, np.eye(n)[i], lam=lam)(xs)[i] for i in range(n))
    lo, hi = 1e-8, 1e2
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        if trace(mid) > df: lo = mid
        else: hi = mid
    lam = np.sqrt(lo * hi); f = make_smoothing_spline(xs, ys, lam=lam)
    return lambda xq: f(np.clip((np.asarray(xq, float) - x.min()) / (x.max() - x.min() + 1e-12), 0, 1))

def monreg0(x, y, df=4.5):
    """Their monotone correction: if the spline is non-monotone, replace by the quantile map of its density."""
    x = np.asarray(x, float); N = len(x); xs = (x - x.min()) / (x.max() - x.min() + 1e-12)
    f = smooth_spline_df(x, y, df); pts = np.arange(1, N + 1) / N
    mu0 = f(x.min() + pts * (x.max() - x.min()))
    if np.any(np.diff(mu0) < 0):
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(mu0); t = np.linspace(mu0.min() - 3 * mu0.std(), mu0.max() + 3 * mu0.std(), 10000)
        cdf = np.cumsum(kde(t)) * (t[1] - t[0])
        return np.array([t[np.argmin(np.abs(cdf - xi))] for xi in xs])
    return f(x)

def their_curve(t_days, h):
    """growth_curve_est.R: spline df 4.5 -> IQR(2.5) outlier removal -> monreg0 on the survivors; returns (x_kept, curve_kept)."""
    t_days = np.asarray(t_days, float); h = np.asarray(h, float); k = ~np.isnan(h); x, y = t_days[k], h[k]
    if len(x) < 5: return x, y
    f = smooth_spline_df(x, y, 4.5); resid = y - f(x)
    q1, q3 = np.quantile(resid, [0.25, 0.75]); iqr = q3 - q1
    keep = (resid >= q1 - 2.5 * iqr) & (resid <= q3 + 2.5 * iqr)
    return x[keep], monreg0(x[keep], y[keep], 4.5)

def camera_files_2024(cam):
    """every daily image of one 2024 camera, by date"""
    return sorted([p for p in PHOTOS_2024.rglob("*.JPG") if p.name.startswith(cam+".")], key=date_of)

def run_camera(cam, sscnn, verbose=True):
    from sscnn_sep import separate
    files = camera_files_2024(cam)
    dates = [date_of(p) for p in files]
    masks = [(np.asarray(Image.open(WORK/"kat4ia_masks_2024"/f"{p.stem}.png").convert("L")) > 127).astype(np.float32) for p in files]
    # ---- Stage A: KAT4IA with the authors' parameter values ----
    e = early_sequence(masks, cr10=0.1, cr11=0.025, cr12=0.075, sep1=10, p=2, cr20=0.2, sep2=50, cr31=0.1, cr32=0.1, cr3=0.025)
    K, use, ci = e["plant_num"], e["use"], e["change_ind"]
    rows = []
    for r, i in enumerate(use):
        for j in range(K):
            rows.append(dict(camera=cam, date=dates[i], stage="early", plant_ltr=j + 1, h_px=e["heights"][j, r],
                             col=e["col_pos"][j, r], method="KAT4IA"))
    # analogue of their hand-set `cut`: top of the front-row band over the usable early images
    cut = int(np.median(e["row_cut"][use, 0])) if len(use) else int(0.5 * masks[0].shape[0])
    # ---- Stage B: SS-CNN on the late images ----
    late_n = []
    for i in range(ci, len(files)):
        img = np.asarray(Image.open(files[i]).convert("RGB"), np.float32) / 255
        fg = separate(img, masks[i].astype(np.uint8), sscnn, cut=cut)
        L = late_sequence([fg.astype(np.float32)], K, cr11=0.075, cr12=0.025, p=2, cr20=0.4, sep=30, cr31=0.15, cr32=0.15, cr33=0.025, cr34=0.01)[0]
        late_n.append(L["n_plant"])
        if L["n_plant"] == K:
            for j in range(K):
                rows.append(dict(camera=cam, date=dates[i], stage="late", plant_ltr=j + 1, h_px=L["heights"][j], col=L["col_pos"][j], method="SS-CNN"))
    if verbose:
        print(f"{cam}: {len(files)} images, KAT4IA change point at image {ci} ({dates[min(ci, len(dates)-1)].date()}), "
              f"K={K} plants, usable early {len(use)}, cut row {cut}; SS-CNN late images {len(files)-ci}, "
              f"with K plants found {sum(n == K for n in late_n)}", flush=True)
    return pd.DataFrame(rows), dict(cam=cam, K=K, change_ind=ci, change_date=str(dates[min(ci, len(dates)-1)].date()),
                                    n_use_early=len(use), cut=cut, late_total=len(files) - ci, late_K=int(sum(n == K for n in late_n)))

if __name__ == "__main__":
    from load_models import sscnn_model
    sscnn = sscnn_model(); C = WORK/"baselines_2024"; C.mkdir(parents=True, exist_ok=True)
    for cam in sorted(pd.read_csv(DATA/"validation_stakes_2024.csv").cam.unique()):
        cf, jf = C/f"{cam}.csv", C/f"{cam}.json"
        if cf.exists() and jf.exists(): print("cached", cam, flush=True); continue
        d, meta = run_camera(cam, sscnn); d.to_csv(cf, index=False); json.dump(meta, open(jf, "w"))
