"""Row 2 of the ablation without any model: 36 augmented passes, the plant's tallest box top above its observed root row, one image.
Also where the effective sample size collapsed."""
from common import *
import numpy as np, pandas as pd, json, types
from final_filter_v5 import Data2024, Data2021
from picture_alone import detect_plants
from run_replay import load
DATA = PKG/"data"
def st(e): e = np.asarray(e, float); e = e[np.isfinite(e)]; return dict(n=len(e), bias=round(float(e.mean()), 1), rmse=round(float(np.sqrt((e**2).mean())), 1), mae=round(float(np.abs(e).mean()), 1))
def per24(d): d = pd.to_datetime(d); return np.where(d <= pd.Timestamp("2024-07-12"), "early", np.where(d <= pd.Timestamp("2024-07-20"), "mid", "late"))
out = {}
for D in (Data2024(), Data2021()):
    H, W = load(D.year)["size"]; rows = []
    for (cam, t), here in D.rec.groupby(["cam", "date"]):
        P = D.proposals(cam, t)
        if len(P) == 0: continue
        plants = detect_plants(np.asarray(P, float), W)
        cols = np.array([float((q[:, 3]/q[:, 3].sum()*q[:, 0]).sum()) for q in plants]); rws = np.array([float((q[:, 3]/q[:, 3].sum()*q[:, 1]).sum()) for q in plants])
        for _, r in here.iterrows():
            j = int(np.argmin(np.abs(cols-r.x_root)))
            if abs(cols[j]-r.x_root) > 45: rows.append(dict(uid=r.uid, date=t, manual=r.manual, tall=np.nan, med=np.nan)); continue
            q = plants[j]; hj = rws[j]-q[:, 2]; o = np.argsort(hj); cw = np.cumsum(q[o, 3])/q[:, 3].sum()
            rows.append(dict(uid=r.uid, date=t, manual=r.manual, tall=float(hj.max())*D.scale, med=float(hj[o][np.searchsorted(cw, 0.5)])*D.scale, n=len(q)))
    F = pd.DataFrame(rows); F.to_csv(OUT/f"boxes_only_{D.year}.csv", index=False)
    out[D.year] = dict(tallest=st(F.tall-F.manual), weighted_median=st(F.med-F.manual), proposals_per_plant=float(F.n.median()))
    if D.year == 2024:
        for p in ("early", "mid", "late"): out[D.year][p] = st((F.tall-F.manual)[per24(F.date) == p])
    print(D.year, out[D.year])
json.dump({str(k): v for k, v in out.items()}, open(OUT/"rev_numbers3.json", "w"), indent=1)

# where the effective sample size collapsed (replay)
src = (PKG/"code"/"final_filter_v9.py").read_text().split('if __name__ == "__main__":')[0]
a = "wts = np.exp(ll-ll.max()); wts /= wts.sum(); idx = rng.choice(N, N, p=wts)"
src = src.replace(a, "wts = np.exp(ll-ll.max()); wts /= wts.sum(); ESS.append((cam, str(pd.Timestamp(t).date()), u, 1.0/float((wts**2).sum()), bool(first), bool(used), prior_mean, float(h.std()), Hbox, [float(yg.mean()-tops[k]) for k in keep])); idx = rng.choice(N, N, p=wts)")
M = types.ModuleType("ess_v9"); M.__dict__["ESS"] = []; exec(compile(src, "ess_v9", "exec"), M.__dict__)
from run_final import FINAL
for D in (Data2024(), Data2021()):
    M.ESS.clear(); L = M.run(D, g0=(4.0/D.scale, 2.0/D.scale), maskdir=None, replay=load(D.year), verbose=False, **FINAL)
    E = pd.DataFrame(M.ESS, columns=["cam", "date", "track", "ess", "first", "used", "prior_mean", "prior_sd", "Hbox", "ext"])
    rec = {(v["cam"], str(k[1].date()), v.get("track")): (k[0], v["h"]*D.scale, v["manual"]) for k, v in L.items() if "track" in v}
    low = E[E.ess < 1000].sort_values("ess")
    print(D.year, "updates with ESS < 1000:", len(low), "; of recorded plants:", sum((r.cam, r.date, r.track) in rec for r in low.itertuples()))
    for r in low.head(12).itertuples():
        k = rec.get((r.cam, r.date, r.track))
        print(f"   {r.cam[:10]} {r.date} {r.track:4s} ESS {r.ess:6.0f} first {r.first} prior {r.prior_mean*D.scale:5.0f}+-{r.prior_sd*D.scale:4.1f} cm box {r.Hbox*D.scale:5.0f} ext {[round(x*D.scale) for x in r.ext]}  record: {('%s est %.0f manual %.0f' % k) if k else '-'}")
