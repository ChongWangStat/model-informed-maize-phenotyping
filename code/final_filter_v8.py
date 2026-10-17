"""v8 candidates: the v7 model (final_filter_v5.run with snap=True) plus options that let the image speak where the prior is
far off, motivated by the 2021 diagnosis (L worse than picture-alone on 18/30 Jul):
  p_hid   spike-and-slab hidden-base model for the root observation: with prob 1-p_hid the observed root row IS the ground
          (noise 6 px), with prob p_hid the base is hidden and the root appears above the ground by HN(s_root). Replaces the
          pure half-normal, which put the ground ~16 px below every visible root when the camera offset was uncertain.
  assoc   "gate": this plant's proposals = all proposals within `gate` px of the predicted column (v7);
          "mode": = the proposals of the image's detected plant (mode of root columns) nearest the predicted column within
          `gate` px, falling back to the gate -- so L and P read the same proposals and identity cannot slip to a fragment.
  prompt  "prior": SAM prompt heights at 30/60/85 % of the prior mean height (v7);
          "box": of the tallest box top's height (a lower bound on the tip, so the points always lie on the plant);
          "min": of the smaller of the two.
  reset   fraction of particles redrawn each step from the first-sight (flat) prior: h ~ U over this image's box-top range,
          g ~ g0, s ~ prior (a contamination component: the growth model may not describe this plant over this gap).
  g_lin   growth-rate innovation sd = qg*dt instead of qg*sqrt(dt) (rate uncertainty grows with the gap).
"""
import numpy as np, pandas as pd, time
from pathlib import Path
from PIL import Image
from final_filter_v5 import (loglik_lower, loglik_located_mix, sam_tops, CGRID, SQ2PI, set_image_cached, pan, Data2024, Data2021, to_frame, report)
from frame_shift import frame_shift
from picture_alone import detect_plants

def loglik_ground(yg, y_obs, s_root, s_noise, eps, s_out, p_hid=None):
    d = yg-y_obs; sig = np.sqrt(s_root**2+s_noise**2)
    hn = np.where(d >= 0, np.exp(-0.5*(d/sig)**2)*2/(sig*SQ2PI), np.exp(-0.5*(d/s_noise)**2)*2/(sig*SQ2PI))
    if p_hid is None: k = hn
    else: k = (1-p_hid)*np.exp(-0.5*(d/s_noise)**2)/(s_noise*SQ2PI)+p_hid*hn
    return np.log((1-eps)*k+eps*np.exp(-0.5*(d/s_out)**2)/(s_out*SQ2PI)+1e-12)

def camera_offset(ref_im, im, resid, s_root, s_noise, eps, s_out, p_hid, snr_ok=12.0, sd_ok=8.0, sd_bad=40.0):
    if ref_im is None: return 0.0, 0.0, np.nan, np.nan
    dy, dx, snr = frame_shift(ref_im, im); sd = sd_ok if snr >= snr_ok else sd_bad
    lp = -0.5*((CGRID-dy)/sd)**2
    for r in resid: lp = lp+loglik_ground(CGRID, r, s_root, s_noise, eps, s_out, p_hid)
    p = np.exp(lp-lp.max()); p /= p.sum(); m = float((CGRID*p).sum())
    return m, float(np.sqrt((p*(CGRID-m)**2).sum())), dy, snr

def pan_post(prev_x, cx, dx_reg, snr, bw=12.0, lim=220, snr_ok=12.0, sd_ok=8.0, sd_bad=40.0):
    """horizontal pan of this frame: posterior mode of a prior from the registration of the static scene (N(dx_reg, 8) when the
    registration peak is clear, N(0, 40) when it is not: an un-aimed camera is assumed still) times the kernel likelihood of all
    proposals against all predicted roots. The kernel mode alone aliases by one plant spacing when the row is regular."""
    if len(prev_x) == 0 or len(cx) == 0: return 0.0
    d = np.subtract.outer(cx, prev_x).ravel(); g = np.arange(-lim, lim+1.0)
    k = np.exp(-0.5*((g[:, None]-d[None, :])/bw)**2).sum(1)
    mu, sd = (dx_reg, sd_ok) if (np.isfinite(snr) and snr >= snr_ok) else (0.0, sd_bad)
    lp = np.log(k+1e-3)-0.5*((g-mu)/sd)**2
    return float(g[lp.argmax()])

def run(D, sig_e=25.0, s0=25.0, s_logsd=0.4, s_walk=0.05, s_noise=6.0, eps=0.10, s_out=15.0, qh=4.0, qg=1.0, g0=(6.0, 3.0), gate=40.0, N=5000,
        yg_sd0=8.0, yg_walk=2.0, s_root=20.0, gated=True, seed=20260916, use_sam=True, verbose=True, maskdir=None,
        p_hid=None, assoc="gate", prompt="prior", reset=0.0, g_lin=False, pan_prior=False):
    rng = np.random.default_rng(seed); out = {}; t0 = time.time()
    for cam, cd in D.rec.groupby("cam"):
        st = {}; ref_im = None
        for t in sorted(cd.date.unique()):
            P = D.proposals(cam, t); here = cd[cd.date == t]
            if len(P) == 0: continue
            img, im, plant_mask = D.image(cam, t, here); H, W = im.shape[:2]; set_image_cached(img, im)
            pil = Image.fromarray(im)
            plants = detect_plants(P, W); cols = np.array([float((q[:, 3]/q[:, 3].sum()*q[:, 0]).sum()) for q in plants])
            def props(x_pred, lim):
                """this plant's proposals given its predicted column"""
                if assoc == "mode" and len(cols):
                    j = int(np.argmin(np.abs(cols-x_pred)))
                    if abs(cols[j]-x_pred) <= lim: return plants[j]
                pr = P[np.abs(P[:, 0]-x_pred) <= gate]
                return pr if len(pr) >= 3 else P[[int(np.argmin(np.abs(P[:, 0]-x_pred)))]]
            dy_r, dx_r, snr_r = frame_shift(ref_im, pil) if (ref_im is not None and pan_prior) else (np.nan, 0.0, np.nan)
            dx = (pan_post(np.array([v["x"] for v in st.values()]), P[:, 0], dx_r, snr_r) if pan_prior else pan(np.array([v["x"] for v in st.values()]), P[:, 0])) if st else 0.0
            resid = []
            for u, Sx in st.items():
                q = props(Sx["x"]+dx, gate)
                if len(q) >= 3: resid.append(float((q[:, 3]/q[:, 3].sum()*q[:, 1]).sum())-float(Sx["yg"].mean()))
            c, c_sd, dy_reg, snr = camera_offset(ref_im, pil, resid, s_root, s_noise, eps, s_out, p_hid)
            if ref_im is None: ref_im = pil
            def first_col(x0):
                if len(cols) == 0: return float(x0)
                j = int(np.argmin(np.abs(cols-x0))); return float(cols[j]) if abs(cols[j]-x0) <= 45 else float(x0)
            pos_today = {u: st[u]["x"]+dx for u in st}
            for _, r in here.iterrows():
                if r.uid not in pos_today: pos_today[r.uid] = first_col(r.x_root)
            for _, r in here.iterrows():
                u = r.uid; first = u not in st; px = first_col(r.x_root) if first else st[u]["x"]+dx
                pr = props(px, 45 if first else gate)
                w = pr[:, 3]/pr[:, 3].sum(); y_obs = float((w*pr[:, 1]).sum())-c; y1 = pr[:, 2]-c; hj0 = y_obs-y1
                if first:
                    yg = rng.normal(y_obs, yg_sd0, N); h = rng.uniform(hj0.min()-20, hj0.max()+60, N); g = rng.normal(g0[0], g0[1], N)
                    s = np.exp(rng.normal(np.log(s0), s_logsd, N))
                else:
                    Sx = st[u]; dt = max(1, (pd.Timestamp(t)-Sx["t"]).days)
                    g = Sx["g"]+rng.normal(0, qg*(dt if g_lin else np.sqrt(dt)), N)
                    h = Sx["h"]+0.5*(Sx["g"]+g)*dt+rng.normal(0, qh*np.sqrt(dt), N)
                    yg = Sx["yg"]+rng.normal(0, yg_walk*np.sqrt(dt), N)
                    s = np.exp(np.log(Sx["s"])+rng.normal(0, s_walk*np.sqrt(dt), N))
                    if reset > 0:
                        rs = rng.random(N) < reset; nr = int(rs.sum())
                        h[rs] = rng.uniform(hj0.min()-20, hj0.max()+60, nr); g[rs] = rng.normal(g0[0], g0[1], nr); s[rs] = np.exp(rng.normal(np.log(s0), s_logsd, nr))
                prior_mean, prior_sd, yg_prior = float(h.mean()), float(h.std()), float(yg.mean())
                Hbox = float(np.max(hj0)); Hexp = Hbox if (first or prompt == "box") else (min(prior_mean, Hbox) if prompt == "min" else prior_mean)
                llg = loglik_ground(yg, y_obs, s_root, s_noise, eps, s_out, p_hid)
                neg_xy = [[ox, yg_prior+c-0.3*Hexp] for ou, ox in pos_today.items() if ou != u]
                tops, comps, pts, lab = sam_tops(plant_mask, px, yg_prior+c, Hexp, neg_xy, W, H) if use_sam else ([], [], np.zeros((0, 2)), np.zeros(0))
                tops = [tp-c for tp in tops]
                keep = [k for k, tp in enumerate(tops) if (not gated) or tp <= np.min(y1)]
                if maskdir is not None and comps:
                    Path(maskdir).mkdir(exist_ok=True); kk = keep[int(np.argmin([tops[k] for k in keep]))] if keep else 0
                    Image.fromarray((comps[kk]*255).astype(np.uint8)).save(Path(maskdir)/f"{u}__{pd.Timestamp(t).date()}.png")
                ll = llg+loglik_lower(h, yg, y1, w, s, s_noise, eps, s_out)
                used = len(keep) > 0
                if used: ll = ll+loglik_located_mix(h, [yg-tops[k] for k in keep], sig_e, eps, s_out)
                top = min(tops[k] for k in keep) if used else (min(tops) if tops else np.nan)
                wts = np.exp(ll-ll.max()); wts /= wts.sum(); idx = rng.choice(N, N, p=wts); h, g, yg, s = h[idx], g[idx], yg[idx], s[idx]
                st[u] = dict(x=float((w*pr[:, 0]).sum()), h=h, g=g, yg=yg, s=s, t=pd.Timestamp(t))
                ygm = float(yg.mean())
                out[(u, pd.Timestamp(t))] = dict(h=float(h.mean()), q05=float(np.quantile(h, .05)), q95=float(np.quantile(h, .95)), q10=float(np.quantile(h, .10)), q90=float(np.quantile(h, .90)),
                    sd=float(h.std()), first=first, prior_mean=prior_mean, prior_sd=prior_sd, ext_used=used, ext_px=(ygm-top) if np.isfinite(top) else np.nan, n_cand=len(tops), n_keep=len(keep), cand_ext=[float(ygm-tp) for tp in tops],
                    pose_top=float(ygm-np.min(y1)), yg=ygm, yg_sd=float(yg.std()), yg_prior=yg_prior, y_obs=y_obs, s=float(s.mean()), px=px, g=float(g.mean()), Hexp=Hexp, dx=dx,
                    cam_c=c, cam_c_sd=c_sd, reg_dy=dy_reg, reg_snr=snr, top_row=(top+c) if np.isfinite(top) else np.nan, n_prop=len(pr),
                    prompts=pts.tolist(), labels=lab.tolist(), manual=float(r.manual), cam=cam)
            if verbose: print(f"{D.year} {cam[:12]} {pd.Timestamp(t).date()} {time.time()-t0:6.0f}s", flush=True)
    return out

if __name__ == "__main__":                      # one configuration from the photographs: python final_filter_v8.py '<json options>' <tag> [2024,2021]
    import sys, json
    from paths import out
    cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}; tag = sys.argv[2] if len(sys.argv) > 2 else "v8"
    years = [int(y) for y in sys.argv[3].split(",")] if len(sys.argv) > 3 else [2024, 2021]
    for D in [Data2024(), Data2021()]:
        if D.year not in years: continue
        L = run(D, g0=(4.0/D.scale, 2.0/D.scale), maskdir=None, **cfg)
        F = to_frame({k: {kk: vv for kk, vv in v.items() if kk != "track"} for k, v in L.items()}, D, "L_")
        F.to_csv(out(f"ours_{tag}_{D.year}.csv"), index=False)
        print(f"\n===== {D.year} {tag} {cfg}  records {len(F)} found {int(F.L_h.notna().sum())}")
        try: report(F.copy(), D.year)
        except KeyError: pass
