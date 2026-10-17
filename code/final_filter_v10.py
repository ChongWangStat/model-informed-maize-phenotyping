"""v10: the frozen model of the article with an explicit measurement layer between the plant and one camera's view
(tau_b, tau_u, kap_b, kap_u; all zero reproduces v9 exactly).
v9: the v7 model with identity done properly.
  * Every plant the pose detector finds in a camera's image (mode of the proposals' root columns, picture_alone.detect_plants) is
    tracked, not only the plants with manual records: tracks are born from unmatched detections and updated whenever a detection
    lies within `gate` px of the track's predicted column (one-to-one, nearest first). Unmatched tracks keep their state.
  * Camera pan: posterior mode of a prior from the registration of the static upper scene (N(dx_reg, 15^2) if the peak is clear,
    N(0, 40^2) otherwise) times the kernel likelihood of all proposals against all predicted roots. The kernel alone aliases by
    one plant spacing on a regular row (that is what happened on C-W-0010-L 2024 and on most 2021 re-aimed frames).
  * Scoring, one rule for every method in the paper: a record's estimate is the tracked plant whose observed stem column in that
    image is nearest the recorded column, within 45 px. So longitudinal, picture alone, KAT4IA and SS-CNN are scored on the same
    physical plant at every date and the difference between our two estimates is the prior alone.
  * SAM prompted at the plant's observed stem column in this image (the prior chooses the plant, the image says where its stem is).
Options (all default off = v7 behaviour otherwise): p_hid (spike-and-slab hidden base), prompt ("prior"|"min"|"box"|"both"|"post"), reset, g_lin, N.
Usage: python3 final_filter_v9.py '<json options>' <tag> [2021,2024]
"""
import numpy as np
import numpy as np, pandas as pd, time
from scipy.stats import norm as NORM
from pathlib import Path
from PIL import Image
from final_filter_v5 import (loglik_lower, loglik_located_mix, sam_tops, CGRID, SQ2PI, set_image_cached, Data2024, Data2021, to_frame, report)
from final_filter_v8 import loglik_ground, camera_offset
from final_filter_v5 import CGRID as _CG

def camera_offset_from(dy, snr, resid, s_root, s_noise, eps, s_out, p_hid, snr_ok=12.0, sd_ok=8.0, sd_bad=40.0):
    """the frame's vertical offset from a RECORDED registration (dy, snr) instead of from the two images"""
    import numpy as _np
    sd = sd_ok if snr >= snr_ok else sd_bad
    lp = -0.5*((_CG-dy)/sd)**2
    for r in resid: lp = lp+loglik_ground(_CG, r, s_root, s_noise, eps, s_out, p_hid)
    p = _np.exp(lp-lp.max()); p /= p.sum(); m = float((_CG*p).sum())
    return m, float(_np.sqrt((p*(_CG-m)**2).sum())), dy, snr
from frame_shift import frame_shift
from picture_alone import detect_plants
MATCH = 45.0

def pan_post(prev_x, cx, dx_reg, snr, bw=12.0, lim=220, snr_ok=12.0, sd_ok=15.0, sd_bad=40.0):
    if len(prev_x) == 0 or len(cx) == 0: return 0.0
    d = np.subtract.outer(cx, prev_x).ravel(); g = np.arange(-lim, lim+1.0)
    k = np.exp(-0.5*((g[:, None]-d[None, :])/bw)**2).sum(1)
    mu, sd = (dx_reg, sd_ok) if (np.isfinite(snr) and snr >= snr_ok) else (0.0, sd_bad)
    return float(g[(np.log(k+1e-3)-0.5*((g-mu)/sd)**2).argmax()])

def _conv(h, tau, qs, nodes=41):
    """quantiles and sd of the particle cloud h convolved with N(0, tau^2)"""
    if tau <= 0: return [float(np.quantile(h, q)) for q in qs]+[float(h.std())]
    e = tau*NORM.ppf((np.arange(nodes)+0.5)/nodes)
    x = (h[:, None]+e[None, :]).ravel()
    return [float(np.quantile(x, q)) for q in qs]+[float(np.sqrt(h.var()+tau**2))]

def run(D, sig_e=25.0, s0=25.0, s_logsd=0.4, s_walk=0.05, s_noise=6.0, eps=0.10, s_out=15.0, qh=4.0, qg=1.0, g0=(6.0, 3.0), gate=40.0, N=5000,
        yg_sd0=8.0, yg_walk=2.0, s_root=20.0, gated=True, seed=20260916, use_sam=True, verbose=True, maskdir=None,
        p_hid=None, prompt="prior", reset=0.0, g_lin=False, bind="first", record=None, replay=None,
        tau_b=0.0, tau_u=0.0, kap_b=0.0, kap_u=0.0, ref_b=0.0, ref_u=0.0, ref_nodes=41):
    """The measurement layer between the plant and what one camera's channels can see (all four default to zero,
    which is exactly the model of the article):
        z_t = h_t (1 + beta) + b + u_t,   beta ~ N(0, kap_b^2) and b ~ N(0, tau_b^2) drawn once per plant-view,
                                          u_t ~ N(0, tau_u^2 + (kap_u h_t)^2) drawn at every image.
    The channels are evaluated at z; the height reported is h, so its posterior carries the two components. beta and b
    are persistent, so they do not average away as images accumulate, which is what the sequential update otherwise
    assumes. tau_b, tau_u are in pixels; kap_b, kap_u are fractions of the height.

    ref_b, ref_u (pixels) place the same two components the other way round, between the tip this view shows and the
    plant height a field crew would record:  height = tip - b - u_t,  b ~ N(0, ref_b^2) once per plant-view,
    u_t ~ N(0, ref_u^2) per image. They are independent of everything the photographs carry, so the particle weights,
    and therefore every estimate, are untouched; the posterior of the height is the particle cloud of the tip
    convolved with N(0, ref_b^2+ref_u^2), reported as r05, r95, r10, r90, r_sd. The persistent part cancels in a
    difference between two days, so the posterior of the growth between images (dh, dh_sd, dh05, dh95) carries only
    the per-image part, and stays sharp however uncertain the absolute height is.

    bind: "first" -- a recorded plant is bound, at its first record, to the tracked plant nearest its recorded column (within 45 px)
    and keeps that identity for the season (the record says once which plant to follow; the model carries the identity);
    "each" -- at every date the record is scored with the tracked plant nearest the recorded column of that date."""
    rng = np.random.default_rng(seed); out = {}; t0 = time.time()
    for cam, cd in D.rec.groupby("cam"):
        st = {}; ref_im = None; next_id = 0; bound = {}
        for t in sorted(cd.date.unique()):
            P = D.proposals(cam, t); here = cd[cd.date == t]
            if len(P) == 0: continue
            if replay is not None:
                H, W = replay["size"]; img, im, plant_mask, pil = None, None, None, None
            else:
                img, im, plant_mask = D.image(cam, t, here); H, W = im.shape[:2]; set_image_cached(img, im)
                pil = Image.fromarray(im)
            plants = detect_plants(P, W)
            cols = np.array([float((q[:, 3]/q[:, 3].sum()*q[:, 0]).sum()) for q in plants]); rows = np.array([float((q[:, 3]/q[:, 3].sum()*q[:, 1]).sum()) for q in plants])
            # camera pan and vertical offset
            if replay is not None:
                dy_r, dx_r, snr_r = replay["reg"].get(str(pd.Timestamp(t).date())+"|"+cam, (np.nan, 0.0, np.nan))
            else:
                dy_r, dx_r, snr_r = frame_shift(ref_im, pil) if ref_im is not None else (np.nan, 0.0, np.nan)
            if record is not None: record["reg"][str(pd.Timestamp(t).date())+"|"+cam] = (dy_r, dx_r, snr_r)
            dx = pan_post(np.array([v["x"] for v in st.values()]), P[:, 0], dx_r, snr_r) if st else 0.0
            # association: tracks <-> detections, nearest first, one-to-one, within gate
            # established tracks (seen twice or more) choose first, then young ones; nearest first, one-to-one, within gate
            match, used_t, used_d = {}, set(), set()
            for tier in (lambda u: st[u].get("n", 1) >= 2, lambda u: st[u].get("n", 1) < 2):
                pairs = sorted([(abs(st[u]["x"]+dx-cols[j]), u, j) for u in st if tier(u) for j in range(len(cols)) if abs(st[u]["x"]+dx-cols[j]) <= gate])
                for d_, u, j in pairs:
                    if u in used_t or j in used_d: continue
                    match[u] = j; used_t.add(u); used_d.add(j)
            resid = [rows[match[u]]-float(st[u]["yg"].mean()) for u in match]
            if replay is not None:
                c, c_sd, dy_reg, snr = camera_offset_from(dy_r, snr_r, resid, s_root, s_noise, eps, s_out, p_hid) if np.isfinite(dy_r) else (0.0, 0.0, np.nan, np.nan)
            else:
                c, c_sd, dy_reg, snr = camera_offset(ref_im, pil, resid, s_root, s_noise, eps, s_out, p_hid)
            if ref_im is None: ref_im = pil if replay is None else "replay"
            taken = [cols[j] for j in used_d]
            for j in range(len(cols)):                                   # births: a detection no track claimed and not a split of a claimed one
                if j not in used_d and all(abs(cols[j]-x_) > 30 for x_ in taken): u = f"T{next_id}"; next_id += 1; st[u] = dict(x=cols[j], new=True, n=0); match[u] = j
            updated = {}
            for u, j in match.items():
                pr = plants[j]; w = pr[:, 3]/pr[:, 3].sum(); xo = float((w*pr[:, 0]).sum()); y_obs = float((w*pr[:, 1]).sum())-c; y1 = pr[:, 2]-c; hj0 = y_obs-y1
                first = st[u].get("new", False)
                if first:
                    yg = rng.normal(y_obs, yg_sd0, N); h = rng.uniform(hj0.min()-20, hj0.max()+60, N); g = rng.normal(g0[0], g0[1], N)
                    s = np.exp(rng.normal(np.log(s0), s_logsd, N)); h_prev = None; dt = 0
                    bb = rng.normal(0.0, tau_b, N) if tau_b > 0 else np.zeros(N)
                    beta = rng.normal(0.0, kap_b, N) if kap_b > 0 else np.zeros(N)
                else:
                    Sx = st[u]; dt = max(1, (pd.Timestamp(t)-Sx["t"]).days)
                    g = Sx["g"]+rng.normal(0, qg*(dt if g_lin else np.sqrt(dt)), N)
                    h_prev = Sx["h"]; h = Sx["h"]+0.5*(Sx["g"]+g)*dt+rng.normal(0, qh*np.sqrt(dt), N)
                    yg = Sx["yg"]+rng.normal(0, yg_walk*np.sqrt(dt), N)
                    s = np.exp(np.log(Sx["s"])+rng.normal(0, s_walk*np.sqrt(dt), N))
                    bb, beta = Sx["bb"], Sx["beta"]                     # persistent: the same value for this plant-view throughout
                    if reset > 0:
                        rs = rng.random(N) < reset; nr = int(rs.sum())
                        h[rs] = rng.uniform(hj0.min()-20, hj0.max()+60, nr); g[rs] = rng.normal(g0[0], g0[1], nr); s[rs] = np.exp(rng.normal(np.log(s0), s_logsd, nr))
                su = np.sqrt(tau_u**2+(kap_u*np.maximum(h, 0.0))**2)
                z = h*(1.0+beta)+bb+(rng.normal(0.0, 1.0, N)*su if np.any(su > 0) else 0.0)   # what this view's channels see
                prior_mean, prior_sd, yg_prior = float(h.mean()), float(h.std()), float(yg.mean())
                Hbox = float(np.max(hj0)); Hexp = Hbox if (first or prompt == "box") else (min(prior_mean, Hbox) if prompt == "min" else prior_mean)   # "both": prior_mean here, box added below
                llg = loglik_ground(yg, y_obs, s_root, s_noise, eps, s_out, p_hid)
                if prompt == "post" and not first:                      # prompt at the expected height AFTER the box-top channel (the picture's own
                    ll0 = llg+loglik_lower(z, yg, y1, w, s, s_noise, eps, s_out)   # evidence) has updated the prediction; a wide prediction defers to the boxes
                    w0 = np.exp(ll0-ll0.max()); w0 /= w0.sum(); Hexp = float((w0*h).sum())
                neg_xy =[[cols[k], rows[k]-0.3*Hexp] for k in range(len(cols)) if k != j]
                if use_sam and prompt == "both" and not first and abs(prior_mean-Hbox) > 15:      # candidates prompted from the prior AND from the box tops
                    if replay is not None: tops, comps, pts, lab = list(replay["sam"][f"{cam}|{pd.Timestamp(t).date()}|{u}"]), [], np.zeros((0, 2)), np.zeros(0)
                    else:
                        t1, c1, pts, lab = sam_tops(plant_mask, xo, yg_prior+c, prior_mean, neg_xy, W, H); t2, c2, _, _ = sam_tops(plant_mask, xo, yg_prior+c, Hbox, neg_xy, W, H)
                        tops, comps = t1+t2, c1+c2
                else:
                    if replay is not None: tops, comps, pts, lab = list(replay["sam"][f"{cam}|{pd.Timestamp(t).date()}|{u}"]), [], np.zeros((0, 2)), np.zeros(0)
                    else: tops, comps, pts, lab = sam_tops(plant_mask, xo, yg_prior+c, Hexp, neg_xy, W, H) if use_sam else ([], [], np.zeros((0, 2)), np.zeros(0))
                if record is not None: record["sam"][f"{cam}|{pd.Timestamp(t).date()}|{u}"] = [float(x) for x in tops]
                tops = [tp-c for tp in tops]
                keep = [k for k, tp in enumerate(tops) if (not gated) or tp <= np.min(y1)]
                ll = llg+loglik_lower(z, yg, y1, w, s, s_noise, eps, s_out)
                used = len(keep) > 0
                if used: ll = ll+loglik_located_mix(z, [yg-tops[k] for k in keep], sig_e, eps, s_out)
                top = min(tops[k] for k in keep) if used else (min(tops) if tops else np.nan)
                wts = np.exp(ll-ll.max()); wts /= wts.sum(); idx = rng.choice(N, N, p=wts); h, g, yg, s = h[idx], g[idx], yg[idx], s[idx]
                bb, beta = bb[idx], beta[idx]
                inc = (h-h_prev)[idx] if h_prev is not None else None
                st[u] = dict(x=xo, h=h, g=g, yg=yg, s=s, bb=bb, beta=beta, t=pd.Timestamp(t), n=st[u].get("n", 0)+1)
                ygm = float(yg.mean())
                r05, r95, r10, r90, r_sd = (_conv(h, np.hypot(ref_b, ref_u), (.05, .95, .10, .90), ref_nodes)
                                            if (ref_b > 0 or ref_u > 0) else (float(np.quantile(h, .05)), float(np.quantile(h, .95)), float(np.quantile(h, .10)), float(np.quantile(h, .90)), float(h.std())))
                if inc is None: dh = dh_sd = dh05 = dh95 = np.nan
                else:
                    q = _conv(inc, ref_u*np.sqrt(2.0), (.05, .95), ref_nodes)   # the persistent part cancels in a difference
                    dh, dh_sd, dh05, dh95 = float(inc.mean()), q[2], q[0], q[1]
                updated[u] = dict(h=float(h.mean()), q05=float(np.quantile(h, .05)), q95=float(np.quantile(h, .95)), q10=float(np.quantile(h, .10)), q90=float(np.quantile(h, .90)),
                    sd=float(h.std()), first=first, prior_mean=prior_mean, prior_sd=prior_sd, ext_used=used, ext_px=(ygm-top) if np.isfinite(top) else np.nan, n_cand=len(tops), n_keep=len(keep),
                    cand_ext=[float(ygm-tp) for tp in tops], pose_top=float(ygm-np.min(y1)), yg=ygm, yg_sd=float(yg.std()), yg_prior=yg_prior, y_obs=y_obs, s=float(s.mean()), px=xo, g=float(g.mean()),
                    g_sd=float(g.std()), b_sd=float(bb.std()), beta_sd=float(beta.std()),
                    r05=r05, r95=r95, r10=r10, r90=r90, r_sd=r_sd, dh=dh, dh_sd=dh_sd, dh05=dh05, dh95=dh95, dt=dt,
                    Hexp=Hexp, dx=dx, cam_c=c, cam_c_sd=c_sd, reg_dy=dy_reg, reg_dx=dx_r, reg_snr=snr, top_row=(top+c) if np.isfinite(top) else np.nan, n_prop=len(pr), track=u,
                    prompts=pts.tolist(), labels=lab.tolist(), comp=(comps[keep[int(np.argmin([tops[k] for k in keep]))]] if (keep and comps) else (comps[0] if comps else None)))
            # scoring: the tracked plant nearest the recorded column in this image
            for _, r in here.iterrows():
                if bind == "first" and r.uid in bound:
                    u = bound[r.uid]
                    if u not in updated:                                             # its track was not seen in this image
                        out[(r.uid, pd.Timestamp(t))] = dict(h=np.nan, q05=np.nan, q95=np.nan, q10=np.nan, q90=np.nan, sd=np.nan, r05=np.nan, r95=np.nan, r10=np.nan, r90=np.nan, r_sd=np.nan, dh=np.nan, dh_sd=np.nan, dh05=np.nan, dh95=np.nan, first=False, ext_used=False, ext_px=np.nan, pose_top=np.nan, yg=np.nan, px=np.nan,
                                                             match_dx=np.nan, n_tracks=len(updated), manual=float(r.manual), cam=cam); continue
                    d_ = 0.0
                else:
                    cand = [(abs(updated[u]["px"]-float(r.x_root)), u) for u in updated]
                    if not cand: continue
                    d_, u = min(cand)
                    if d_ <= MATCH and bind == "first": bound[r.uid] = u
                if d_ > MATCH:
                    out[(r.uid, pd.Timestamp(t))] = dict(h=np.nan, q05=np.nan, q95=np.nan, q10=np.nan, q90=np.nan, sd=np.nan, r05=np.nan, r95=np.nan, r10=np.nan, r90=np.nan, r_sd=np.nan, dh=np.nan, dh_sd=np.nan, dh05=np.nan, dh95=np.nan, first=False, ext_used=False, ext_px=np.nan, pose_top=np.nan, yg=np.nan, px=np.nan,
                                                         match_dx=np.nan, n_tracks=len(updated), manual=float(r.manual), cam=cam); continue
                a = dict(updated[u]); comp = a.pop("comp")
                if maskdir is not None and comp is not None:
                    Path(maskdir).mkdir(exist_ok=True); Image.fromarray((comp*255).astype(np.uint8)).save(Path(maskdir)/f"{r.uid}__{pd.Timestamp(t).date()}.png")
                out[(r.uid, pd.Timestamp(t))] = dict(a, match_dx=float(a["px"]-r.x_root), n_tracks=len(updated), manual=float(r.manual), cam=cam)
            if verbose: print(f"{D.year} {cam[:12]} {pd.Timestamp(t).date()} tracks {len(st):2d} {time.time()-t0:6.0f}s", flush=True)
    return out

if __name__ == "__main__":                      # one configuration from the photographs: python final_filter_v10.py '<json options>' <tag> [2024,2021]
    import sys, json
    from paths import out
    cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}; tag = sys.argv[2] if len(sys.argv) > 2 else "v10"
    years = [int(y) for y in sys.argv[3].split(",")] if len(sys.argv) > 3 else [2024, 2021]
    for D in [Data2024(), Data2021()]:
        if D.year not in years: continue
        L = run(D, g0=(4.0/D.scale, 2.0/D.scale), maskdir=None, **cfg)
        F = to_frame({k: {kk: vv for kk, vv in v.items() if kk != "track"} for k, v in L.items()}, D, "L_")
        F.to_csv(out(f"ours_{tag}_{D.year}.csv"), index=False)
        print(f"\n===== {D.year} {tag} {cfg}  records {len(F)} found {int(F.L_h.notna().sum())}")
        try: report(F.copy(), D.year)
        except KeyError: pass
