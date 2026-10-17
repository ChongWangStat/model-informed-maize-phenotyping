"""Picture alone, strictly: every plant in an image is found, located and measured from THAT image and the image
analysis alone (pose detector -> plant columns; SAM prompted at those columns; KAT4IA plant-pixel mask), with no record
position, no other date and no other image. The manual record enters only afterwards, to score: each manually measured
plant is matched to the nearest detected plant within 45 px of its recorded stem column, the same rule used for the
bands of the published methods.
The flat-prior ablation of Section 2.2 ("How the model was developed"); columns P_* of data/ours_final_<year>.csv.
Needs the photographs, the plant-pixel masks (plant_masks.py) and the segmenter weights.
Usage: python picture_alone.py [2024,2021]   -> results/picture_alone_<year>.csv, results/detections_<year>.csv
"""
import numpy as np, pandas as pd, time
from final_filter_v5 import Data2024, Data2021, set_image_cached, sam_tops, loglik_lower, loglik_located_mix, to_frame, report
MATCH = 45.0

def detect_plants(P, W, bw=6.0, minn=3, merge=15.0, gate=40.0):
    """plants of one image from the pose detector's root proposals alone: modes of the confidence-weighted kernel
    density of the proposal root columns (bandwidth bw px); modes closer than `merge` px are one plant; a mode is a
    plant if at least `minn` proposals lie within `gate` px of it. Returns per plant the proposals assigned to it."""
    x, w = P[:, 0], P[:, 3]; g = np.arange(0.0, W); dens = (w[None, :]*np.exp(-0.5*((g[:, None]-x[None, :])/bw)**2)).sum(1)
    m = np.where((dens[1:-1] > dens[:-2]) & (dens[1:-1] >= dens[2:]))[0]+1
    kept = []
    for v in sorted(g[m], key=lambda v: -dens[int(v)]):
        if all(abs(v-k) > merge for k in kept): kept.append(v)
    kept = np.array(sorted(kept)); lab = np.argmin(np.abs(x[:, None]-kept[None, :]), 1)
    plants = []
    for j, v in enumerate(kept):
        q = P[(lab == j) & (np.abs(x-v) <= gate)]
        if len(q) >= minn: plants.append(q)
    return plants

def measure(pr, plant_mask, neg_xy, W, H, grid, sg, ws, sig_e=25.0, s_noise=6.0, eps=0.10, s_out=15.0, gated=True, use_sam=True):
    """one plant from its proposals: ground = weighted root row; flat prior on h; box-top channel with the shortfall
    scale integrated over its prior; located channel = mixture over the prompted instance mask's candidates."""
    w = pr[:, 3]/pr[:, 3].sum(); px = float((w*pr[:, 0]).sum()); yg = float((w*pr[:, 1]).sum()); y1 = pr[:, 2]; hj = yg-y1; Hexp = float(np.max(hj))
    tops, comps, pts, lab = sam_tops(plant_mask, px, yg, Hexp, neg_xy, W, H) if use_sam else ([], [], None, None)
    keep = [k for k, tp in enumerate(tops) if (not gated) or tp <= np.min(y1)]
    L = np.zeros_like(grid)
    for sv, wv in zip(sg, ws):
        L += wv*np.exp(loglik_lower(grid, np.full_like(grid, yg), y1, w, np.full_like(grid, sv), s_noise, eps, s_out))
    ll = np.log(L+1e-300); used = len(keep) > 0
    if used: ll = ll+loglik_located_mix(grid, [yg-tops[k] for k in keep], sig_e, eps, s_out)
    top = min(tops[k] for k in keep) if used else np.nan
    pp = np.exp(ll-ll.max()); pp /= pp.sum(); mu = float((grid*pp).sum()); cdf = np.cumsum(pp); q = lambda a: float(grid[min(len(grid)-1, np.searchsorted(cdf, a))])
    return dict(h=mu, q05=q(.05), q95=q(.95), q10=q(.10), q90=q(.90), sd=float(np.sqrt((pp*(grid-mu)**2).sum())), first=True, ext_used=used,
                ext_px=(yg-top) if np.isfinite(top) else np.nan, pose_top=float(np.max(hj)), yg=yg, px=px, n_prop=len(pr), cand_ext=[float(yg-tp) for tp in tops])

def run_image_only(D, s0=25.0, s_logsd=0.4, verbose=True, **kw):
    grid = np.linspace(0, 900, 1801)
    sg = np.exp(np.linspace(np.log(s0)-2.5*s_logsd, np.log(s0)+2.5*s_logsd, 11)); ws = np.exp(-0.5*((np.log(sg)-np.log(s0))/s_logsd)**2); ws /= ws.sum()
    dets, out = [], {}; t0 = time.time()
    for (cam, t), here in D.rec.groupby(["cam", "date"]):
        P = D.proposals(cam, t)
        if len(P) == 0: continue
        img, im, plant_mask = D.image(cam, t, here); H, W = im.shape[:2]; set_image_cached(img, im)
        plants = detect_plants(P, W); cols = [float((q[:, 3]/q[:, 3].sum()*q[:, 0]).sum()) for q in plants]
        res = []
        for j, pr in enumerate(plants):                                   # every detected plant is measured
            yg0 = float((pr[:, 3]/pr[:, 3].sum()*pr[:, 1]).sum()); Hexp0 = float(np.max(yg0-pr[:, 2]))
            neg_xy = [[c, yg0-0.3*Hexp0] for k, c in enumerate(cols) if k != j]
            r_ = measure(pr, plant_mask, neg_xy, W, H, grid, sg, ws, **kw); res.append(r_)
            dets.append(dict(cam=cam, date=pd.Timestamp(t), det=j, x=r_["px"], n_prop=r_["n_prop"], h_px=r_["h"], h_cm=D.scale*r_["h"], ext_used=r_["ext_used"]))
        for _, r in here.iterrows():                                      # scoring only: nearest detected plant within MATCH px of the recorded column
            d = np.abs(np.array(cols)-float(r.x_root)) if cols else np.array([np.inf]); j = int(np.argmin(d))
            if d[j] <= MATCH:
                out[(r.uid, pd.Timestamp(t))] = dict(res[j], match_dx=float(cols[j]-r.x_root), n_det=len(plants), manual=float(r.manual), cam=cam)
            else:
                out[(r.uid, pd.Timestamp(t))] = dict(h=np.nan, q05=np.nan, q95=np.nan, q10=np.nan, q90=np.nan, sd=np.nan, first=True, ext_used=False, ext_px=np.nan, pose_top=np.nan,
                                                     yg=np.nan, px=np.nan, n_prop=0, cand_ext=[], match_dx=np.nan, n_det=len(plants), manual=float(r.manual), cam=cam)
        if verbose: print(f"{D.year} {cam[:12]} {pd.Timestamp(t).date()} plants {len(plants):2d} {time.time()-t0:5.0f}s", flush=True)
    return out, pd.DataFrame(dets)

if __name__ == "__main__":
    import sys
    from paths import DATA, out
    years = [int(y) for y in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2024, 2021]
    for D in [Data2024(), Data2021()]:
        if D.year not in years: continue
        Pd, dets = run_image_only(D); FP = to_frame(Pd, D, "P_"); dets.to_csv(out(f"detections_{D.year}.csv"), index=False)
        FP.to_csv(out(f"picture_alone_{D.year}.csv"), index=False)
        ref = pd.read_csv(DATA/f"ours_final_{D.year}.csv", parse_dates=["date"]).merge(FP[["plant", "date", "P_h_cm"]], on=["plant", "date"], suffixes=("", "_new"))
        print(f"\n===== {D.year} picture alone, strictly image-only: records {len(FP)}, found {int(FP.P_h.notna().sum())}, detected plants per image {dets.groupby(['cam','date']).size().mean():.1f}; "
              f"max |difference| from data/ours_final_{D.year}.csv (P_h_cm): {np.nanmax(np.abs(ref.P_h_cm-ref.P_h_cm_new)):.2e} cm")
        report(FP.copy(), D.year)
