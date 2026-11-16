"""Scores the daily cadence runs on the 232 records (nearest tracked plant within 45 px of the recorded column, as in make_paper.py)."""
from common import *
import numpy as np, pandas as pd, json
from scipy import stats
R = pd.read_csv(PKG/"data"/"validation_stakes_2024.csv", parse_dates=["date"]); TAU_DAILY = 6.7
def per(d): return np.where(d <= pd.Timestamp("2024-07-12"), "early", np.where(d <= pd.Timestamp("2024-07-20"), "mid", "late"))
out = {}
for cad in ("manual", "every3", "every2", "daily"):
    fs = sorted((OUT/"daily").glob(f"{cad}_*.csv"))
    if len(fs) < R.cam.nunique(): print(cad, "incomplete:", len(fs), "cameras"); continue
    H = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in fs]); rows = []
    for _, r in R.iterrows():
        h = H[(H.camera_id == r.cam) & (H.date == r.date)]
        if len(h) == 0: continue
        dd = (h.x_px-r.x_col).abs(); j = dd.idxmin()
        if dd[j] > 45: continue
        a = h.loc[j]; rows.append(dict(uid=r.uid, cam=r.cam, date=r.date, manual=r.manual, h=a.h_cm, sd=a.sd_cm, q05=a.q05_cm, q95=a.q95_cm, r05=a.r05_cm, r95=a.r95_cm, r10=a.r10_cm, r90=a.r90_cm, first=a["first"]))
    E = pd.DataFrame(rows); E["e"] = E.h-E.manual; E["period"] = per(E.date); E.to_csv(OUT/"daily"/f"scored_{cad}.csv", index=False)
    b = E.e.mean(); z = stats.norm.ppf(0.95)*np.sqrt(E.sd**2+TAU_DAILY**2)
    o = dict(images=int(H.name.nunique()), n=len(E), bias=b, rmse=float(np.sqrt((E.e**2).mean())), err_sd=float(E.e.std()), tip_sd=float(E.sd.mean()),
             cov90_tip=float(((E.q05 <= E.manual) & (E.manual <= E.q95)).mean()*100), cov90=float(((E.r05 <= E.manual) & (E.manual <= E.r95)).mean()*100), cov80=float(((E.r10 <= E.manual) & (E.manual <= E.r90)).mean()*100),
             width90=float((E.r95-E.r05).mean()), cov90_debiased=float(((E.r05-b <= E.manual) & (E.manual <= E.r95-b)).mean()*100),
             cov90_tau67=float(((E.h-z <= E.manual) & (E.manual <= E.h+z)).mean()*100), bias_by_period={p: float(g.e.mean()) for p, g in E.groupby("period")},
             rmse_by_period={p: float(np.sqrt((g.e**2).mean())) for p, g in E.groupby("period")})
    out[cad] = o
    print(f"{cad:7s} images {o['images']:3d} n {o['n']} bias {o['bias']:+.1f} RMSE {o['rmse']:.1f} error sd {o['err_sd']:.1f} tip sd {o['tip_sd']:.1f} | 90% interval: cover {o['cov90']:.0f}% width {o['width90']:.1f} cm, cover after removing the bias {o['cov90_debiased']:.0f}% | tip interval alone {o['cov90_tip']:.0f}% | with 6.7 cm layer {o['cov90_tau67']:.0f}% | bias by period "+" ".join(f"{p} {v:+.1f}" for p, v in o['bias_by_period'].items()))
json.dump(out, open(OUT/"daily_cadence.json", "w"), indent=1)
