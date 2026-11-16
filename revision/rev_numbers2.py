"""More photograph-free numbers for the response: K = 0 frequency, first sightings, posterior growth rate by period, effective sample
size before resampling (replay), bootstrap by camera."""
from common import *
import numpy as np, pandas as pd, json, types
DATA = PKG/"data"
def st(e):
    e = np.asarray(e, float); e = e[np.isfinite(e)]; return dict(n=len(e), bias=round(float(e.mean()), 2), rmse=round(float(np.sqrt((e**2).mean())), 2))
def per24(d): d = pd.to_datetime(d); return np.where(d <= pd.Timestamp("2024-07-12"), "early", np.where(d <= pd.Timestamp("2024-07-20"), "mid", "late"))
res = {}
for y in (2024, 2021):
    O = pd.read_csv(DATA/f"ours_final_{y}.csv", parse_dates=["date"]); e = O.L_h_cm-O.manual
    print(y, "columns:", [c for c in O.columns if c.startswith("L_")][:40])
    r = dict(records=len(O), no_candidate=int((~O.L_ext_used.astype(bool)).sum()), first=int(O.L_first.astype(bool).sum()),
             first_err=st(e[O.L_first.astype(bool)]), later_err=st(e[~O.L_first.astype(bool)]), nocand_err=st(e[~O.L_ext_used.astype(bool)]) if (~O.L_ext_used.astype(bool)).any() else None)
    sc = 0.344881 if y == 2024 else 0.415886
    if y == 2024: r["rate_cm_day_by_period"] = {p: round(float((O.L_g*sc)[per24(O.date) == p].mean()), 2) for p in ("early", "mid", "late")}
    else: r["rate_cm_day_by_date"] = {str(d.date()): round(float((g.L_g*sc).mean()), 2) for d, g in O.groupby("date")}
    res[y] = r; print(y, r)

# effective sample size before resampling, by replay of the released model
src = (PKG/"code"/"final_filter_v9.py").read_text().split('if __name__ == "__main__":')[0]
a = "wts = np.exp(ll-ll.max()); wts /= wts.sum(); idx = rng.choice(N, N, p=wts)"; assert src.count(a) == 1
src = src.replace(a, "wts = np.exp(ll-ll.max()); wts /= wts.sum(); ESS.append((1.0/float((wts**2).sum()), bool(first), bool(used), float(h.std()))); idx = rng.choice(N, N, p=wts)")
M = types.ModuleType("ess_v9"); M.__dict__["ESS"] = []; exec(compile(src, "ess_v9", "exec"), M.__dict__)
from final_filter_v5 import Data2024, Data2021, to_frame
from run_final import FINAL
from run_replay import load
for y in (2024, 2021):
    D = Data2024() if y == 2024 else Data2021(); M.ESS.clear()
    L = M.run(D, g0=(4.0/D.scale, 2.0/D.scale), maskdir=None, replay=load(y), verbose=False, **FINAL)
    F = to_frame({k: {kk: vv for kk, vv in v.items() if kk != "track"} for k, v in L.items()}, D, "L_"); ref = pd.read_csv(DATA/f"ours_final_{y}.csv")
    E = pd.DataFrame(M.ESS, columns=["ess", "first", "used", "prior_sd"])
    q = E.ess.quantile([0, .05, .25, .5, .75]).round(0).tolist()
    res[y]["ess"] = dict(updates=len(E), min=q[0], q05=q[1], q25=q[2], median=q[3], q75=q[4], below_100=int((E.ess < 100).sum()), below_1000=int((E.ess < 1000).sum()),
                         median_first=float(E.ess[E["first"]].median()), median_later=float(E.ess[~E["first"]].median()), same_as_released=bool(np.allclose(F.L_h_cm, ref.L_h_cm, equal_nan=True)))
    print(y, "ESS of 20000:", res[y]["ess"])

# bootstrap of the RMSE difference resampling cameras
def boot_cam(F, n=4000, seed=20260930):
    F = F[F.S.notna()]
    def dif(V): return np.sqrt(((V.L-V.manual)**2).mean())-np.sqrt(((V.S-V.manual)**2).mean())
    rng = np.random.default_rng(seed); cs = sorted(F.camu.unique()); G = {c: F[F.camu == c] for c in cs}
    bs = [dif(pd.concat([G[q] for q in rng.choice(cs, len(cs))])) for _ in range(n)]
    return dict(units=len(cs), d=round(float(dif(F)), 1), lo=round(float(np.percentile(bs, 5)), 1), hi=round(float(np.percentile(bs, 95)), 1))
for y in (2024, 2021):
    E = pd.read_csv(DATA/f"paper_records_{y}.csv"); E["camu"] = E.cam.str.split(".").str[0] if y == 2024 else E.cam
    res[y]["boot_by_camera"] = boot_cam(E); print(y, "bootstrap over cameras:", res[y]["boot_by_camera"])
    res[y]["by_camera"] = {c: dict(L=st(g.L-g.manual), S=st(g.S-g.manual)) for c, g in E.groupby("camu")}
    for c, v in res[y]["by_camera"].items(): print("   ", c, "longitudinal", v["L"], "single", v["S"])
json.dump({str(k): v for k, v in res.items()}, open(OUT/"rev_numbers2.json", "w"), indent=1, default=float)
