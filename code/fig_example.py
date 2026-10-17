"""Figure 1 (example_image.pdf): one plant in one late-July 2024 image under the proposed model. A: the prediction carried
from earlier images and the pose detector's box tops; B: the segmentation masks from the two prompts and their candidate
extents; C: the two likelihood channels, the prediction and the posterior, in cm, with the single-image AI prediction.
Needs the photograph and the outputs of predictive_cloud.py (results/predictive_cloud_2024.csv) and run_final.py
(results/final_final_2024.pkl, work/sam_masks_final_2024/). Writes results/figures/example_image.pdf.   Usage: python fig_example.py [plant] [date]"""
import numpy as np, pandas as pd, pickle, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from PIL import Image
from paths import DATA, RESULTS, WORK, FIGURES_OUT, image_2024
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9})
GEO = 0.344881; SQ2PI = np.sqrt(2*np.pi)
OUT = [pe.withStroke(linewidth=2.2, foreground="black", alpha=0.75)]        # labels drawn on the photograph
R = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"])
S = pd.read_csv(DATA/"single_image_ai_2024.csv", parse_dates=["date"])
P = pd.read_csv(RESULTS/"predictive_cloud_2024.csv", parse_dates=["date"])
o = pickle.load(open(RESULTS/"final_final_2024.pkl", "rb"))
uid = sys.argv[1] if len(sys.argv) > 1 else "C-M-0006-R_p06"; date = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2024-07-28")
r = R[(R.uid == uid) & (R.date == date)].iloc[0]; s = o[(uid, date)]; s_img = float(S[(S.plant == uid) & (S.date == date)].S_h_cm.iloc[0])
im = np.asarray(Image.open(image_2024(r.image)).convert("RGB")); H, W = im.shape[:2]
mask = np.asarray(Image.open(WORK/"sam_masks_final_2024"/f"{uid}__{date.date()}.png").convert("L")) > 127
pr = P[(P.camera == r.cam) & (P.date == date)]; pr = pr[np.abs(pr.x_root-s["px"]) <= 40]
c = s["cam_c"]; yg = s["yg"]+c; px = s["px"]; man_px = r.manual/GEO                 # image coordinates: reference row + this frame's offset
w = pr.conf.values/pr.conf.sum(); y_obs = float((w*pr.y_root.values).sum()); Hbox = float(y_obs-pr.y1.min())
x0, x1 = int(max(0, px-150)), int(min(W, px+150)); y0 = int(max(0, yg-max(man_px, s["ext_px"], s["prior_mean"]+1.7*s["prior_sd"])-60)); y1 = int(min(H, yg+40))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 4.9), gridspec_kw=dict(width_ratios=[1, 1, 1.0]))
UPS = 2                                                   # the photograph is embedded at 2x its stored resolution (>= 300 dpi in print)
crop = np.asarray(Image.fromarray(im[y0:y1, x0:x1]).resize(((x1-x0)*UPS, (y1-y0)*UPS), Image.BICUBIC))
for a in ax[:2]:
    a.imshow(crop, extent=(x0, x1, y1, y0), interpolation="none"); a.set_xticks([]); a.set_yticks([])
# A: prediction and box tops
a = ax[0]
for _, q in pr.iterrows(): a.plot([q.x1, q.x2], [q.y1, q.y1], color="#f2c14e", lw=0.8, alpha=0.7)
a.axhline(yg, color="white", ls="--", lw=1.2); a.text(x0+4, yg-6, "ground (posterior)", color="white", fontsize=7.5, path_effects=OUT)
pm, ps = yg-s["prior_mean"], s["prior_sd"]
a.fill_between([x0, x1], pm-1.64*ps, pm+1.64*ps, color="#3273c4", alpha=0.28, lw=0); a.axhline(pm, color="#3273c4", lw=1.2)
a.text(x0+4, pm-1.64*ps-5, "prediction for the tip (90%)", color="#9ec5ff", fontsize=7.5, path_effects=OUT)
a.axhline(yg-Hbox, color="#f2c14e", lw=1.2, ls="-"); a.text(x1-4, yg-Hbox+14, "tallest box top", color="#f2c14e", fontsize=7.5, ha="right", path_effects=OUT)
a.axvline(px, color="#9ec5ff", ls=":", lw=1); a.text(px+5, yg-30, "stem", color="#9ec5ff", fontsize=7.5, va="bottom", path_effects=OUT)
a.set_title("A  prediction and pose box tops", fontsize=8.5, loc="left")
# B: masks, prompts, candidates
a = ax[1]
ov = np.zeros((*mask.shape, 4)); ov[mask] = (1.0, 0.2, 0.8, 0.45); ovc = np.kron(ov[y0:y1, x0:x1], np.ones((UPS, UPS, 1))); a.imshow(ovc, extent=(x0, x1, y1, y0), interpolation="none")
pts = np.array(s["prompts"]); lab = np.array(s["labels"])
a.plot(pts[lab == 1, 0], pts[lab == 1, 1], "o", color="#2ecc71", ms=5, mec="black", mew=0.6, label="prompt from the prediction")
box_pts = np.array([[px, yg-8]]+[[px, yg-f*Hbox] for f in (0.3, 0.6, 0.85)])
a.plot(box_pts[:, 0], box_pts[:, 1], "s", color="white", ms=4.5, mec="black", mew=0.6, label="prompt from the box")
neg = pts[lab == 0]; keep = (neg[:, 0] >= x0) & (neg[:, 0] <= x1) & (neg[:, 1] >= y0) & (neg[:, 1] <= y1)
a.plot(neg[keep, 0], neg[keep, 1], "x", color="#e74c3c", ms=6, mew=1.5)
for e in s["cand_ext"]: a.axhline(yg-e, color="#ff66cc", lw=1.0, ls="-" if e >= s["pose_top"] else ":")
a.text(x0+4, yg-max(s["cand_ext"])-5, f"{len(s['cand_ext'])} candidate extents", color="#ff66cc", fontsize=7.5, ha="left", path_effects=OUT)
a.axhline(yg-man_px, color="black", lw=1.4); a.text(x0+4, yg-man_px+14, "manual height", color="white", fontsize=7.5, ha="left", path_effects=OUT)
a.axhline(yg-s["h"], color="white", ls=":", lw=1.6); a.text(x1-4, yg-s["h"]-5, "posterior mean", color="white", fontsize=7.5, ha="right", path_effects=OUT)
a.legend(fontsize=7, loc="lower left", frameon=True, framealpha=0.8)
a.set_title("B  masks from both prompts", fontsize=8.5, loc="left")
# C: densities in cm
a = ax[2]; grid = np.linspace(max(0, (s["prior_mean"]-6*s["prior_sd"])*GEO), (s["prior_mean"]+6*s["prior_sd"])*GEO+30, 800)
hj = y_obs-pr.y1.values; s_px = s["s"]
def hn_mix(hgrid, props, w, sig, s_noise=6.0, eps=0.10, s_out=15.0):
    d = hgrid[:, None]-props[None, :]; sg = np.sqrt(sig**2+s_noise**2)
    k = np.where(d >= 0, np.exp(-0.5*(d/sg)**2)*2/(sg*SQ2PI), np.exp(-0.5*(d/s_noise)**2)*2/(sg*SQ2PI))
    return (w[None, :]*((1-eps)*k+eps*np.exp(-0.5*(d/s_out)**2)/(s_out*SQ2PI))).sum(1)
l1 = hn_mix(grid/GEO, hj, w, s_px); l1 /= np.trapezoid(l1, grid)
prior = np.exp(-0.5*((grid/GEO-s["prior_mean"])/s["prior_sd"])**2); prior /= np.trapezoid(prior, grid)
post = prior*l1
cands = [e for e in s["cand_ext"] if e >= s["pose_top"]]
if cands:
    l2 = np.zeros_like(grid)
    for e in cands: l2 += 0.9*np.exp(-0.5*((e-grid/GEO)/25.0)**2)/(25.0*SQ2PI)+0.1*np.exp(-0.5*((e-grid/GEO)/15.0)**2)/(15.0*SQ2PI)
    l2 /= np.trapezoid(l2, grid); post = post*l2; a.plot(grid, l2, color="#ff66cc", lw=1.2, label="located channel (pooled candidates)")
post /= np.trapezoid(post, grid)
a.plot(grid, prior, color="#3273c4", lw=1.2, label="prediction (from earlier images)")
a.plot(grid, l1, color="#e0a800", lw=1.2, label="lower channel (box tops, learned shortfall)")
a.plot(grid, post, color="black", lw=1.6, label="posterior")
a.axvline(r.manual, color="black", ls="--", lw=0.9); a.set_ylim(0, a.get_ylim()[1]*1.6); a.text(r.manual-2, a.get_ylim()[1]*0.60, "manual", fontsize=7.5, va="top", ha="right")
a.axvline(s_img, color="#cc8400", ls=":", lw=1.1); a.text(s_img+2, a.get_ylim()[1]*0.74, "single-image\nAI prediction", fontsize=7.5, color="#cc8400", va="top", ha="left")
a.set_xlabel("height, cm"); a.set_yticks([]); a.set_xlim(max(0, r.manual-90), r.manual+70); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False); a.spines["left"].set_visible(False)
a.legend(fontsize=7, frameon=False, loc="upper left"); a.set_title("C  channels and posterior, cm", fontsize=8.5, loc="left")
fig.tight_layout(); FIGURES_OUT.mkdir(parents=True, exist_ok=True); fig.savefig(FIGURES_OUT/"example_image.pdf")
print(uid, date.date(), "manual", r.manual, "prior", round(GEO*s["prior_mean"], 1), "+-", round(GEO*s["prior_sd"], 1), "box", round(GEO*Hbox, 1),
      "posterior", round(GEO*s["h"], 1), "single-image", round(s_img, 1), "candidates", np.round(GEO*np.array(s["cand_ext"]), 1).tolist())
