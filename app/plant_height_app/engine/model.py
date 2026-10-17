"""The Bayesian longitudinal height model of the manuscript, frozen.

States per plant: height h and growth rate g (px, px/day), ground row y_g in the coordinates of the camera's first frame,
shortfall scale s of the pose boxes; per frame: vertical offset c_t (registration prior x root observations) and pan.
Every plant the pose detector finds is tracked. Per image and tracked plant:
  prior      = posterior of the previous image pushed forward by the growth model (rate innovation sd proportional to the gap)
  identity   = detection within `gate` px of the predicted root column after the pan (established tracks first, one-to-one)
  likelihood = ground channel (visible root is the ground with prob. 0.7, hidden base HN(20 px) with prob. 0.3)
             x lower channel (box tops at or below the tip, half-normal shortfall with the plant's own scale s)
             x located channel (SAM candidate extents, equal-weight mixture, prompted at the observed stem from the
               prediction AND from the tallest box when they differ by more than 15 px; candidates pooled)
  posterior  = reweighted, resampled particles; mean, 5-95 % interval; the prior for the next image.
Reported beside the posterior of the tip is the reference interval of the manuscript (its Equation for the measurement
layer): the particle cloud convolved with N(0, tau_view^2 + tau_image^2), where tau_view is the persistent difference
between the tip a camera sees and the height a crew records for that plant, and tau_image the part that changes from
image to image. Both were identified from the plants that two cameras of the study saw at once, with no manual height
involved (REFERENCE below); the point estimate is untouched. The constants below are those of the released model
(FINAL) and are not meant to be changed by the application."""
from __future__ import annotations
import gc
import numpy as np, pandas as pd
from scipy import ndimage
from PIL import Image
from .registration import frame_shift

from scipy.stats import norm as NORM
SQ2PI = np.sqrt(2*np.pi); CGRID = np.arange(-120.0, 120.5, 1.0)
REFERENCE = dict(tau_view_cm=9.689593637904782, tau_image_cm=4.001841837858921, nodes=41,
                 source="the 7 plants seen by both cameras of their row in the study's 2024 season, 42 plant-dates; no manual height used")
FINAL = dict(sig_e=25.0, s0=25.0, s_logsd=0.4, s_walk=0.05, s_noise=6.0, eps=0.10, s_out=15.0, qh=4.0, qg=1.0, gate=40.0, N=20000,
             yg_sd0=8.0, yg_walk=2.0, s_root=20.0, gated=True, seed=20260916, p_hid=0.3, prompt="both", g_lin=True, g0_cm=(4.0, 2.0))

# ----------------------------------------------------------------------------------------------------- likelihood channels
def loglik_ground(yg, y_obs, s_root, s_noise, eps, s_out, p_hid):
    d = yg-y_obs; sig = np.sqrt(s_root**2+s_noise**2)
    hn = np.where(d >= 0, np.exp(-0.5*(d/sig)**2)*2/(sig*SQ2PI), np.exp(-0.5*(d/s_noise)**2)*2/(sig*SQ2PI))
    k = hn if p_hid is None else (1-p_hid)*np.exp(-0.5*(d/s_noise)**2)/(s_noise*SQ2PI)+p_hid*hn
    return np.log((1-eps)*k+eps*np.exp(-0.5*(d/s_out)**2)/(s_out*SQ2PI)+1e-12)

def loglik_lower(h, yg, y1, w, s, s_noise, eps, s_out):
    d = (h-yg)[:, None]+y1[None, :]; sig = np.sqrt(s**2+s_noise**2)[:, None]
    k = np.where(d >= 0, np.exp(-0.5*(d/sig)**2)*2/(sig*SQ2PI), np.exp(-0.5*(d/s_noise)**2)*2/(sig*SQ2PI))
    ko = np.exp(-0.5*(d/s_out)**2)/(s_out*SQ2PI)
    return np.log((w[None, :]*((1-eps)*k+eps*ko)).sum(1)+1e-12)

def loglik_located_mix(h, exts, sig_e, eps, s_out):
    L = np.zeros_like(h)
    for e in exts:
        d = e-h; L += (1-eps)*np.exp(-0.5*(d/sig_e)**2)/(sig_e*SQ2PI)+eps*np.exp(-0.5*(d/s_out)**2)/(s_out*SQ2PI)
    return np.log(L/len(exts)+1e-12)

def camera_offset(ref_im, im, resid, s_root, s_noise, eps, s_out, p_hid, snr_ok=12.0, sd_ok=8.0, sd_bad=40.0):
    if ref_im is None: return 0.0, 0.0, np.nan, np.nan
    dy, dx, snr = frame_shift(ref_im, im); sd = sd_ok if snr >= snr_ok else sd_bad
    lp = -0.5*((CGRID-dy)/sd)**2
    for r in resid: lp = lp+loglik_ground(CGRID, r, s_root, s_noise, eps, s_out, p_hid)
    p = np.exp(lp-lp.max()); p /= p.sum(); m = float((CGRID*p).sum())
    return m, float(np.sqrt((p*(CGRID-m)**2).sum())), dy, snr

def pan_post(prev_x, cx, dx_reg, snr, bw=12.0, lim=220, snr_ok=12.0, sd_ok=15.0, sd_bad=40.0):
    if len(prev_x) == 0 or len(cx) == 0: return 0.0
    d = np.subtract.outer(cx, prev_x).ravel(); g = np.arange(-lim, lim+1.0)
    k = np.exp(-0.5*((g[:, None]-d[None, :])/bw)**2).sum(1)
    mu, sd = (dx_reg, sd_ok) if (np.isfinite(snr) and snr >= snr_ok) else (0.0, sd_bad)
    return float(g[(np.log(k+1e-3)-0.5*((g-mu)/sd)**2).argmax()])

def detect_plants(P, W, bw=6.0, minn=3, merge=15.0, gate=40.0):
    """plants of one image from the root proposals alone: modes of the confidence-weighted kernel density of the root
    columns; modes closer than `merge` px are one plant; a mode is a plant if >= `minn` proposals lie within `gate` px."""
    x, w = P[:, 0], P[:, 3]; g = np.arange(0.0, W); dens = (w[None, :]*np.exp(-0.5*((g[:, None]-x[None, :])/bw)**2)).sum(1)
    m = np.where((dens[1:-1] > dens[:-2]) & (dens[1:-1] >= dens[2:]))[0]+1
    kept = []
    for v in sorted(g[m], key=lambda v: -dens[int(v)]):
        if all(abs(v-k) > merge for k in kept): kept.append(v)
    if not kept: return []
    kept = np.array(sorted(kept)); lab = np.argmin(np.abs(x[:, None]-kept[None, :]), 1)
    plants = []
    for j, v in enumerate(kept):
        q = P[(lab == j) & (np.abs(x-v) <= gate)]
        if len(q) >= minn: plants.append(q)
    return plants

def sam_tops(seg, plant_mask, px, yg, Hexp, neg_xy, W, H, fracs=(0.3, 0.6, 0.85)):
    pos = np.array([[px, yg-8]]+[[px, yg-f*Hexp] for f in fracs])
    neg = [[px, 40]]+list(neg_xy)+[[max(0, px-110), yg-0.3*Hexp], [min(W-1, px+110), yg-0.3*Hexp]]
    pts = np.vstack([pos, np.array(neg)]); lab = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    masks, scores, _ = seg.predict(point_coords=pts, point_labels=lab, multimask_output=True)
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

# ----------------------------------------------------------------------------------------------------- the filter
def _conv(h, tau, qs, nodes=41):
    """quantiles and sd of the particle cloud h convolved with N(0, tau^2), as in the manuscript"""
    if tau <= 0: return [float(np.quantile(h, q)) for q in qs]+[float(h.std())]
    e = tau*NORM.ppf((np.arange(nodes)+0.5)/nodes)
    x = (h[:, None]+e[None, :]).ravel()
    return [float(np.quantile(x, q)) for q in qs]+[float(np.sqrt(h.var()+tau**2))]

def run_series(frames, seg, scale_cm_per_px, rng=None, progress=None, keep_masks=False, release=False, tau_view_cm=None, tau_image_cm=None, **override):
    """frames: list of dicts with keys date (Timestamp), name, image (uint8 HxWx3), proposals (n x >=4: x_root, y_root,
    y_top_box, conf), plant_mask (bool HxW), sorted by date. seg: Segmenter. Returns (rows, tracks): rows is a list of dicts,
    one per tracked plant per image in which it was seen; tracks maps track id -> dict(x_first, first_date, n)."""
    C = dict(FINAL); C.update(override)
    tv = REFERENCE["tau_view_cm"] if tau_view_cm is None else float(tau_view_cm); ti = REFERENCE["tau_image_cm"] if tau_image_cm is None else float(tau_image_cm)
    ref_px = float(np.hypot(tv, ti))/scale_cm_per_px
    sig_e, s0, s_logsd, s_walk, s_noise, eps, s_out = C["sig_e"], C["s0"], C["s_logsd"], C["s_walk"], C["s_noise"], C["eps"], C["s_out"]
    qh, qg, gate, N, yg_sd0, yg_walk, s_root, gated = C["qh"], C["qg"], C["gate"], C["N"], C["yg_sd0"], C["yg_walk"], C["s_root"], C["gated"]
    p_hid, prompt, g_lin = C["p_hid"], C["prompt"], C["g_lin"]; g0 = (C["g0_cm"][0]/scale_cm_per_px, C["g0_cm"][1]/scale_cm_per_px)
    rng = np.random.default_rng(C["seed"]) if rng is None else rng
    st = {}; ref_im = None; next_id = 0; rows = []; tracks = {}
    for fi, fr in enumerate(frames):
        t = pd.Timestamp(fr["date"]); P = np.asarray(fr["proposals"], float); im = fr["image"]; plant_mask = fr["plant_mask"]; H, W = im.shape[:2]
        if len(P) == 0:
            if progress: progress(fi+1, len(frames), f"{fr['name']}: no proposals")
            continue
        pil = Image.fromarray(im); seg.set_image(fr["name"], im)
        plants = detect_plants(P, W)
        cols = np.array([float((q[:, 3]/q[:, 3].sum()*q[:, 0]).sum()) for q in plants]); rws = np.array([float((q[:, 3]/q[:, 3].sum()*q[:, 1]).sum()) for q in plants])
        dy_r, dx_r, snr_r = frame_shift(ref_im, pil) if ref_im is not None else (np.nan, 0.0, np.nan)
        dx = pan_post(np.array([v["x"] for v in st.values()]), P[:, 0], dx_r, snr_r) if st else 0.0
        match, used_t, used_d = {}, set(), set()
        for tier in (lambda u: st[u].get("n", 1) >= 2, lambda u: st[u].get("n", 1) < 2):
            pairs = sorted([(abs(st[u]["x"]+dx-cols[j]), u, j) for u in st if tier(u) for j in range(len(cols)) if abs(st[u]["x"]+dx-cols[j]) <= gate])
            for d_, u, j in pairs:
                if u in used_t or j in used_d: continue
                match[u] = j; used_t.add(u); used_d.add(j)
        resid = [rws[match[u]]-float(st[u]["yg"].mean()) for u in match]
        c, c_sd, dy_reg, snr = camera_offset(ref_im, pil, resid, s_root, s_noise, eps, s_out, p_hid)
        if ref_im is None: ref_im = pil
        taken = [cols[j] for j in used_d]
        for j in range(len(cols)):
            if j not in used_d and all(abs(cols[j]-x_) > 30 for x_ in taken):
                u = f"T{next_id}"; next_id += 1; st[u] = dict(x=cols[j], new=True, n=0); match[u] = j; tracks[u] = dict(x_first=float(cols[j]), first_date=t, n=0)
        for u, j in match.items():
            pr = plants[j]; w = pr[:, 3]/pr[:, 3].sum(); xo = float((w*pr[:, 0]).sum()); y_obs = float((w*pr[:, 1]).sum())-c; y1 = pr[:, 2]-c; hj0 = y_obs-y1
            first = st[u].get("new", False)
            if first:
                yg = rng.normal(y_obs, yg_sd0, N); h = rng.uniform(hj0.min()-20, hj0.max()+60, N); g = rng.normal(g0[0], g0[1], N)
                s = np.exp(rng.normal(np.log(s0), s_logsd, N))
            else:
                Sx = st[u]; dt = max(1, (t-Sx["t"]).days)
                g = Sx["g"]+rng.normal(0, qg*(dt if g_lin else np.sqrt(dt)), N)
                h = Sx["h"]+0.5*(Sx["g"]+g)*dt+rng.normal(0, qh*np.sqrt(dt), N)
                yg = Sx["yg"]+rng.normal(0, yg_walk*np.sqrt(dt), N)
                s = np.exp(np.log(Sx["s"])+rng.normal(0, s_walk*np.sqrt(dt), N))
            prior_mean, prior_sd, yg_prior = float(h.mean()), float(h.std()), float(yg.mean())
            Hbox = float(np.max(hj0)); Hexp = Hbox if (first or prompt == "box") else (min(prior_mean, Hbox) if prompt == "min" else prior_mean)
            llg = loglik_ground(yg, y_obs, s_root, s_noise, eps, s_out, p_hid)
            neg_xy = [[cols[k], rws[k]-0.3*Hexp] for k in range(len(cols)) if k != j]
            if prompt == "both" and not first and abs(prior_mean-Hbox) > 15:
                t1, c1, pts, lab = sam_tops(seg, plant_mask, xo, yg_prior+c, prior_mean, neg_xy, W, H); t2, c2, _, _ = sam_tops(seg, plant_mask, xo, yg_prior+c, Hbox, neg_xy, W, H)
                tops, comps = t1+t2, c1+c2
            else:
                tops, comps, pts, lab = sam_tops(seg, plant_mask, xo, yg_prior+c, Hexp, neg_xy, W, H)
            tops = [tp-c for tp in tops]
            keep = [k for k, tp in enumerate(tops) if (not gated) or tp <= np.min(y1)]
            ll = llg+loglik_lower(h, yg, y1, w, s, s_noise, eps, s_out)
            used = len(keep) > 0
            if used: ll = ll+loglik_located_mix(h, [yg-tops[k] for k in keep], sig_e, eps, s_out)
            top = min(tops[k] for k in keep) if used else (min(tops) if tops else np.nan)
            wts = np.exp(ll-ll.max()); wts /= wts.sum(); idx = rng.choice(N, N, p=wts); h, g, yg, s = h[idx], g[idx], yg[idx], s[idx]
            st[u] = dict(x=xo, h=h, g=g, yg=yg, s=s, t=t, n=st[u].get("n", 0)+1); tracks[u]["n"] = st[u]["n"]
            ygm = float(yg.mean()); r05, r95, r10, r90, r_sd = _conv(h, ref_px, (.05, .95, .10, .90), REFERENCE["nodes"])
            row = dict(track=u, date=t, name=fr["name"], first=first, x_px=xo, ground_row_px=ygm+c, ground_sd_px=float(yg.std()),
                       h_px=float(h.mean()), q05_px=float(np.quantile(h, .05)), q95_px=float(np.quantile(h, .95)), q10_px=float(np.quantile(h, .10)), q90_px=float(np.quantile(h, .90)),
                       sd_px=float(h.std()), r05_px=r05, r95_px=r95, r10_px=r10, r90_px=r90, r_sd_px=r_sd, g_px_day=float(g.mean()), g_sd_px_day=float(g.std()), prior_mean_px=prior_mean, prior_sd_px=prior_sd,
                       box_top_px=float(ygm-np.min(y1)), n_proposals=len(pr), n_candidates=len(tops), n_kept=len(keep), extent_px=(ygm-top) if np.isfinite(top) else np.nan,
                       cam_offset_px=c, pan_px=dx, reg_snr=snr, top_row_px=(top+c) if np.isfinite(top) else np.nan, both_prompts=bool(prompt == "both" and not first and abs(prior_mean-Hbox) > 15))
            if keep_masks and comps:
                row["mask"] = comps[keep[int(np.argmin([tops[k] for k in keep]))]] if keep else comps[0]
            rows.append(row)
        if release: fr["image"] = None; fr["plant_mask"] = None; fr["proposals"] = None
        del pil; gc.collect()
        if progress: progress(fi+1, len(frames), f"{fr['name']}: {len(st)} tracked plants")
    return rows, tracks

def to_cm(rows, scale):
    F = pd.DataFrame(rows)
    for c in ["h", "q05", "q95", "q10", "q90", "sd", "r05", "r95", "r10", "r90", "r_sd", "prior_mean", "prior_sd", "box_top", "extent"]: F[c+"_cm"] = F[c+"_px"]*scale
    F["g_cm_day"] = F.g_px_day*scale; F["g_sd_cm_day"] = F.g_sd_px_day*scale
    return F
