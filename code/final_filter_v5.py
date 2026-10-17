"""Final model v5, both years. As v4, plus: (i) the instance segmenter's three candidate masks enter the located
channel as a mixture, so the prior and the box tops decide which candidate is the plant instead of an area rule;
(ii) a fourth positive prompt at 85% of the expected height, so the candidates more often cover the whole plant.
v4 text: As v3, plus the camera frame as a state: a vertical offset c_t of the current frame
relative to the camera's first frame, with a prior from registering the static upper scene (horizon, pole) against
the first frame and a likelihood from every tracked plant's root observation (a root can appear above its ground
when leaves hide the base, never below it), so that a re-aimed or drifting camera moves every ground at once while
a hidden base moves none.
v3 text: Every quantity the image analysis relies on is a state with a prior and a posterior:
  h   height (px), g growth (px/day)                  growth model
  yg  ground row (px) -- random walk with a jump component (camera drift / re-aiming), updated by each image's
      root observation through a ONE-SIDED likelihood: leaves hide the base, so the observed root row lies at or
      above the true ground (never below it)
  s   scale of the pose detector's shortfall (px) -- per plant, learned from the two channels of each image:
      the box tops stop below the tip by HN(s); the extent locates the tip; their gap teaches s, so a detector
      trained on young plants is allowed a larger shortfall on a tall plant without any manual height
Two likelihood channels as before (box tops one-sided with scale s; SAM extent located, sigma_e), SAM prompted
from the prior inside the loop. No offset term. Picture alone = flat prior over h, ground from the image,
s integrated over its prior, on the single image."""
import numpy as np, pandas as pd, time, pickle
from pathlib import Path
from PIL import Image
from scipy import ndimage
from likelihoods import loglik_located
from final_filter import Data2024, Data2021, set_image_cached, pan, pred
from frame_shift import frame_shift
SQ2PI = np.sqrt(2*np.pi)
CGRID = np.arange(-120.0, 120.5, 1.0)

def camera_offset(ref_im, im, resid, s_root=20.0, s_noise=6.0, eps=0.10, s_out=15.0, snr_ok=12.0, sd_ok=8.0, sd_bad=40.0):
    """posterior mean and sd of the frame's vertical offset c (px, positive = content moved down) given the
    registration against the reference frame and the residuals r_i = y_obs_i - yg_prior_i of tracked plants
    (r_i = c - delta_i + noise, delta_i >= 0 hidden base)."""
    if ref_im is None: return 0.0, 0.0, np.nan, np.nan
    dy, dx, snr = frame_shift(ref_im, im); sd = sd_ok if snr >= snr_ok else sd_bad
    lp = -0.5*((CGRID-dy)/sd)**2
    for r in resid:
        lp = lp+loglik_ground(CGRID, r, s_root, s_noise, eps, s_out)      # d = c - r >= 0
    p = np.exp(lp-lp.max()); p /= p.sum(); m = float((CGRID*p).sum())
    return m, float(np.sqrt((p*(CGRID-m)**2).sum())), dy, snr

def loglik_lower(h, yg, y1, w, s, s_noise, eps, s_out):
    """box tops y1_j (rows) lie at or below the tip row yg-h: shortfall d_ij = h_i - (yg_i - y1_j) >= 0 ~ HN(s_i)."""
    d = (h-yg)[:, None] + y1[None, :]; sig = np.sqrt(s**2+s_noise**2)[:, None]
    k = np.where(d >= 0, np.exp(-0.5*(d/sig)**2)*2/(sig*SQ2PI), np.exp(-0.5*(d/s_noise)**2)*2/(sig*SQ2PI))
    ko = np.exp(-0.5*(d/s_out)**2)/(s_out*SQ2PI)
    return np.log((w[None, :]*((1-eps)*k+eps*ko)).sum(1)+1e-12)

def loglik_ground(yg, y_obs, s_root, s_noise, eps, s_out):
    """observed root row y_obs lies at or above the ground: d = yg - y_obs >= 0 ~ HN(s_root)."""
    d = yg-y_obs; sig = np.sqrt(s_root**2+s_noise**2)
    k = np.where(d >= 0, np.exp(-0.5*(d/sig)**2)*2/(sig*SQ2PI), np.exp(-0.5*(d/s_noise)**2)*2/(sig*SQ2PI))
    return np.log((1-eps)*k+eps*np.exp(-0.5*(d/s_out)**2)/(s_out*SQ2PI)+1e-12)

def sam_tops(plant_mask, px, yg, Hexp, neg_xy, W, H, fracs=(0.3, 0.6, 0.85)):
    """instance masks prompted from the state; returns the topmost row of every candidate's stem component (list),
    the candidates' components, and the prompts."""
    pos = np.array([[px, yg-8]] + [[px, yg-f*Hexp] for f in fracs])
    neg = [[px, 40]] + list(neg_xy) + [[max(0, px-110), yg-0.3*Hexp], [min(W-1, px+110), yg-0.3*Hexp]]
    pts = np.vstack([pos, np.array(neg)]); lab = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    masks, scores, _ = pred.predict(point_coords=pts, point_labels=lab, multimask_output=True)
    tops, comps = [], []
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
        tops.append(float(ys.min())); comps.append(comp)
    return tops, comps, pts, lab

def loglik_located_mix(h, exts, sig_e, eps, s_out):
    """located channel over candidate extents (mixture, equal weights)."""
    L = np.zeros_like(h)
    for e in exts:
        d = e-h
        L += (1-eps)*np.exp(-0.5*(d/sig_e)**2)/(sig_e*SQ2PI)+eps*np.exp(-0.5*(d/s_out)**2)/(s_out*SQ2PI)
    return np.log(L/len(exts)+1e-12)

def run(D, sig_e=25.0, s0=25.0, s_logsd=0.4, s_walk=0.05, s_noise=6.0, eps=0.10, s_out=15.0, qh=4.0, qg=1.0, g0=(6.0, 3.0), gate=40.0, N=5000,
        yg_sd0=8.0, yg_walk=2.0, yg_jump=(0.10, 40.0), s_root=20.0, gated=True, seed=20260916, use_sam=True, verbose=True, maskdir=None,
        g_tau=None, h_lin=False, nu=None, snap=False, hazard=None, gstop_cm=(0.5, 0.5), p_stop0=0.05):
    """g_tau: mean-reversion time constant (days) of the growth rate toward zero (None = random walk, as before);
    h_lin: height noise sd grows linearly with the gap (qh*dt) instead of qh*sqrt(dt).
    nu: if set, the growth-model increments are Student-t with nu degrees of freedom (heavy tails: a prior that is far off loses its pull).
    snap: at a plant's first sight, the recorded stem column only selects WHICH of the plants found in the image (modes of the pose
    proposals, as in picture_alone.detect_plants) is the measured one (nearest within 45 px); the algorithm's own detection gives its position.
    hazard: if set, a stage-aware growth model: elongation ends at an unknown day with hazard `hazard` per day; a particle whose
    elongation has ended grows at gstop_cm[0] +- gstop_cm[1] cm/day (converted by the camera scale) instead of carrying its learned rate.
    Whether a plant has stopped is a state, resampled with the others, so the images decide plant by plant when the rate should drop."""
    def noise(sd, size):
        return rng.standard_t(nu, size)*sd if nu else rng.normal(0, sd, size)
    rng = np.random.default_rng(seed); out = {}; t0 = time.time()
    for cam, cd in D.rec.groupby("cam"):
        st = {}; ref_im = None
        for t in sorted(cd.date.unique()):
            P = D.proposals(cam, t); here = cd[cd.date == t]
            if len(P) == 0: continue
            img, im, plant_mask = D.image(cam, t, here); H, W = im.shape[:2]; set_image_cached(img, im)
            pil = Image.fromarray(im)
            dx = pan(np.array([v["x"] for v in st.values()]), P[:, 0]) if st else 0.0
            # camera vertical offset of this frame relative to the reference frame
            resid = []
            for u, Sx in st.items():
                q = P[np.abs(P[:, 0]-(Sx["x"]+dx)) <= gate]
                if len(q) >= 3: resid.append(float((q[:, 3]/q[:, 3].sum()*q[:, 1]).sum())-float(Sx["yg"].mean()))
            c, c_sd, dy_reg, snr = camera_offset(ref_im, pil, resid, s_root, s_noise, eps, s_out)
            if ref_im is None: ref_im = pil
            pos_today = {u: st[u]["x"]+dx for u in st}
            if snap:
                from picture_alone import detect_plants
                cols = np.array([float((q[:, 3]/q[:, 3].sum()*q[:, 0]).sum()) for q in detect_plants(P, W)])
            def first_col(x0):
                if not snap or len(cols) == 0: return float(x0)
                j = int(np.argmin(np.abs(cols-x0))); return float(cols[j]) if abs(cols[j]-x0) <= 45 else float(x0)
            for _, r in here.iterrows():
                if r.uid not in pos_today: pos_today[r.uid] = first_col(r.x_root)
            for _, r in here.iterrows():
                u = r.uid; first = u not in st; px = first_col(r.x_root) if first else st[u]["x"]+dx
                pr = P[np.abs(P[:, 0]-px) <= gate]
                if len(pr) < 3: pr = P[[int(np.argmin(np.abs(P[:, 0]-px)))]]
                w = pr[:, 3]/pr[:, 3].sum(); y_obs = float((w*pr[:, 1]).sum())-c; y1 = pr[:, 2]-c      # observations in the reference frame
                gstop = (gstop_cm[0]/D.scale, gstop_cm[1]/D.scale)
                if first:
                    yg = rng.normal(y_obs, yg_sd0, N); hj0 = y_obs-y1
                    h = rng.uniform(hj0.min()-20, hj0.max()+60, N); g = rng.normal(g0[0], g0[1], N)
                    stop = (rng.random(N) < p_stop0) if hazard else np.zeros(N, bool); g[stop] = rng.normal(gstop[0], gstop[1], int(stop.sum()))
                    s = np.exp(rng.normal(np.log(s0), s_logsd, N)); Hexp = float(np.max(hj0))
                else:
                    Sx = st[u]; dt = max(1, (pd.Timestamp(t)-Sx["t"]).days)
                    gprev = Sx["g"]*np.exp(-dt/g_tau) if g_tau else Sx["g"]
                    g = gprev+noise(qg*np.sqrt(dt), N)
                    stop = (Sx["stop"] | (rng.random(N) < 1-np.exp(-hazard*dt))) if hazard else Sx["stop"]
                    if hazard: g[stop] = rng.normal(gstop[0], gstop[1], int(stop.sum()))
                    h = Sx["h"]+0.5*(Sx["g"]+g)*dt+noise(qh*(dt if h_lin else np.sqrt(dt)), N)
                    yg = Sx["yg"]+rng.normal(0, yg_walk*np.sqrt(dt), N)
                    s = np.exp(np.log(Sx["s"])+rng.normal(0, s_walk*np.sqrt(dt), N)); Hexp = float(h.mean())
                prior_mean, prior_sd, yg_prior = float(h.mean()), float(h.std()), float(yg.mean())
                # ground update from this image's root observation (one-sided: leaves hide the base)
                llg = loglik_ground(yg, y_obs, s_root, s_noise, eps, s_out)
                # segmentation prompted from the state
                neg_xy = [[ox, yg_prior+c-0.3*Hexp] for ou, ox in pos_today.items() if ou != u]
                tops, comps, pts, lab = sam_tops(plant_mask, px, yg_prior+c, Hexp, neg_xy, W, H) if use_sam else ([], [], np.zeros((0, 2)), np.zeros(0))
                tops = [tp-c for tp in tops]                                                  # reference frame
                keep = [k for k, tp in enumerate(tops) if (not gated) or tp <= np.min(y1)]    # candidates whose top is at or above the tallest box top
                if maskdir is not None and comps:
                    Path(maskdir).mkdir(exist_ok=True); kk = keep[int(np.argmin([tops[k] for k in keep]))] if keep else 0
                    Image.fromarray((comps[kk]*255).astype(np.uint8)).save(Path(maskdir)/f"{u}__{pd.Timestamp(t).date()}.png")
                ll = llg+loglik_lower(h, yg, y1, w, s, s_noise, eps, s_out)
                used = len(keep) > 0
                if used: ll = ll+loglik_located_mix(h, [yg-tops[k] for k in keep], sig_e, eps, s_out)
                top = min(tops[k] for k in keep) if used else (min(tops) if tops else np.nan)
                wts = np.exp(ll-ll.max()); wts /= wts.sum(); idx = rng.choice(N, N, p=wts); h, g, yg, s, stop = h[idx], g[idx], yg[idx], s[idx], stop[idx]
                st[u] = dict(x=float((w*pr[:, 0]).sum()), h=h, g=g, yg=yg, s=s, stop=stop, t=pd.Timestamp(t))
                ygm = float(yg.mean())
                out[(u, pd.Timestamp(t))] = dict(h=float(h.mean()), q05=float(np.quantile(h, .05)), q95=float(np.quantile(h, .95)), q10=float(np.quantile(h, .10)), q90=float(np.quantile(h, .90)),
                    sd=float(h.std()), first=first, prior_mean=prior_mean, prior_sd=prior_sd, ext_used=used, ext_px=(ygm-top) if np.isfinite(top) else np.nan, n_cand=len(tops), n_keep=len(keep), cand_ext=[float(ygm-tp) for tp in tops],
                    pose_top=float(ygm-np.min(y1)), yg=ygm, yg_sd=float(yg.std()), yg_prior=yg_prior, y_obs=y_obs, s=float(s.mean()), px=px, g=float(g.mean()), Hexp=Hexp, dx=dx,
                    cam_c=c, cam_c_sd=c_sd, reg_dy=dy_reg, reg_snr=snr, top_row=(top+c) if np.isfinite(top) else np.nan, p_stop=float(stop.mean()),
                    prompts=pts.tolist(), labels=lab.tolist(), manual=float(r.manual), cam=cam)
            if verbose: print(f"{D.year} {cam[:12]} {pd.Timestamp(t).date()} {time.time()-t0:6.0f}s", flush=True)
    return out

def run_flat(D, sig_e=25.0, s0=25.0, s_logsd=0.4, s_noise=6.0, eps=0.10, s_out=15.0, gate=40.0, gated=True, use_sam=True):
    """Picture alone: flat prior over h, ground = the image's observed root row, shortfall scale integrated over its prior,
    neighbours for the negative prompts found from this image's own proposals. The only outside information is the plant's position."""
    grid = np.linspace(0, 900, 1801); out = {}
    sg = np.exp(np.linspace(np.log(s0)-2.5*s_logsd, np.log(s0)+2.5*s_logsd, 11)); ws = np.exp(-0.5*((np.log(sg)-np.log(s0))/s_logsd)**2); ws /= ws.sum()
    for cam, cd in D.rec.groupby("cam"):
        for t in sorted(cd.date.unique()):
            P = D.proposals(cam, t); here = cd[cd.date == t]
            if len(P) == 0: continue
            img, im, plant_mask = D.image(cam, t, here); H, W = im.shape[:2]; set_image_cached(img, im)
            for _, r in here.iterrows():
                u = r.uid; px = float(r.x_root); pr = P[np.abs(P[:, 0]-px) <= gate]
                if len(pr) < 3: pr = P[[int(np.argmin(np.abs(P[:, 0]-px)))]]
                w = pr[:, 3]/pr[:, 3].sum(); yg = float((w*pr[:, 1]).sum()); y1 = pr[:, 2]; hj = yg-y1; Hexp = float(np.max(hj))
                # neighbours from THIS image only: clusters of the detector's other root proposals (no record positions, no other dates)
                far = P[np.abs(P[:, 0]-px) > gate]
                neg_xy = []
                if len(far):
                    order = np.argsort(far[:, 0]); xs_ = far[order, 0]; brk = np.where(np.diff(xs_) > 30)[0]+1
                    for grp in np.split(np.arange(len(xs_)), brk):
                        if len(grp) >= 3: neg_xy.append([float(xs_[grp].mean()), yg-0.3*Hexp])
                tops, comps, pts, lab = sam_tops(plant_mask, px, yg, Hexp, neg_xy, W, H) if use_sam else ([], [], None, None)
                keep = [k for k, tp in enumerate(tops) if (not gated) or tp <= np.min(y1)]
                # likelihood on the h grid, s integrated over its prior
                L = np.zeros_like(grid)
                for sv, wv in zip(sg, ws):
                    L += wv*np.exp(loglik_lower(grid, np.full_like(grid, yg), y1, w, np.full_like(grid, sv), s_noise, eps, s_out))
                ll = np.log(L+1e-300)
                used = len(keep) > 0
                if used: ll = ll+loglik_located_mix(grid, [yg-tops[k] for k in keep], sig_e, eps, s_out)
                top = min(tops[k] for k in keep) if used else np.nan
                pp = np.exp(ll-ll.max()); pp /= pp.sum(); mu = float((grid*pp).sum()); cdf = np.cumsum(pp); q = lambda a: float(grid[min(len(grid)-1, np.searchsorted(cdf, a))])
                out[(u, pd.Timestamp(t))] = dict(h=mu, q05=q(.05), q95=q(.95), q10=q(.10), q90=q(.90), sd=float(np.sqrt((pp*(grid-mu)**2).sum())), first=True,
                    ext_used=used, ext_px=(yg-top) if np.isfinite(top) else np.nan, pose_top=float(np.max(hj)), yg=yg, px=px, manual=float(r.manual), cam=cam)
    return out

def to_frame(o, D, prefix=""):
    rows = []
    for (u, t), a in o.items():
        rows.append(dict(plant=u, date=t, cam=a["cam"], manual=a["manual"], **{prefix+k: v for k, v in a.items() if k not in ("prompts", "labels", "manual", "cam", "cand_ext")}))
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

def report(F, year):
    def cov(pre):
        lo, hi = F[pre+"q05_cm"], F[pre+"q95_cm"]; return 100*np.mean((lo <= F.manual) & (F.manual <= hi)), float((hi-lo).mean())
    if year == 2024:
        F["period"] = pd.cut(F.date, [pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-12"), pd.Timestamp("2024-07-20"), pd.Timestamp("2024-08-01")], labels=["early", "mid", "late"]).astype(str)
    else:
        F["period"] = F.date.dt.strftime("%d %b")
    for pre in ["L_", "P_"]:
        if pre+"h_cm" not in F: continue
        s = summarize(F, pre+"h_cm", "period"); s2 = summarize(F.assign(period="all"), pre+"h_cm", "period"); last = F.sort_values("date").groupby("plant").tail(1).assign(period="final")
        s3 = summarize(last, pre+"h_cm", "period"); print(pre, "\n", pd.concat([s, s2, s3]).round(1).to_string(index=False)); print("  cov90 %.1f width %.1f" % cov(pre), flush=True)

if __name__ == "__main__":                      # one configuration from the photographs: python final_filter_v5.py '<json options>' <tag> [2024,2021]
    import sys, json
    from paths import out
    cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}; tag = sys.argv[2] if len(sys.argv) > 2 else "v5"
    years = [int(y) for y in sys.argv[3].split(",")] if len(sys.argv) > 3 else [2024, 2021]
    for D in [Data2024(), Data2021()]:
        if D.year not in years: continue
        L = run(D, g0=(4.0/D.scale, 2.0/D.scale), maskdir=None, **cfg)
        F = to_frame({k: {kk: vv for kk, vv in v.items() if kk != "track"} for k, v in L.items()}, D, "L_")
        F.to_csv(out(f"ours_{tag}_{D.year}.csv"), index=False)
        print(f"\n===== {D.year} {tag} {cfg}  records {len(F)} found {int(F.L_h.notna().sum())}")
        try: report(F.copy(), D.year)
        except KeyError: pass
