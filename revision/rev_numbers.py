"""Revision analyses that need no photographs (PlantPhenomics-D-26-00614):
 A. paired bootstrap of the RMSE difference, resampling physical plants (34 in 2024) instead of plant-views (41)   [R1 minor 5]
 B. configuration chosen on one season and tested on the other                                               [R1-3]
 C. staged ablation from the released per-record files                                                       [R1-2, R2-3]
 D. the prior with the detector only (no segmentation): the filter replayed with no segmentation candidates      [R1-2, R2-3]"""
from common import *
import numpy as np, pandas as pd, json
DATA = PKG/"data"
def st(e):
    e = np.asarray(e, float); e = e[np.isfinite(e)]
    return dict(n=len(e), bias=float(e.mean()), rmse=float(np.sqrt((e**2).mean())), mae=float(np.abs(e).mean())) if len(e) else dict(n=0, bias=np.nan, rmse=np.nan, mae=np.nan)
def per24(d):
    d = pd.to_datetime(d); return np.where(d <= pd.Timestamp("2024-07-12"), "early", np.where(d <= pd.Timestamp("2024-07-20"), "mid", "late"))
res = {}
R24 = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"]); phys = dict(zip(R24.uid, R24.plant))
E = {y: pd.read_csv(DATA/f"paper_records_{y}.csv", parse_dates=["date"]) for y in (2024, 2021)}

# ---------------------------------------------------------------- A. bootstrap by physical plant
def boot(F, unit, n=4000, seed=20260930):
    F = F[F.S.notna()].copy(); F["unit"] = F.plant.map(unit) if unit else F.plant
    def dif(V):
        eL, eS = V.L-V.manual, V.S-V.manual; return np.sqrt((eL**2).mean())-np.sqrt((eS**2).mean())
    rng = np.random.default_rng(seed); ps = sorted(F.unit.unique()); G = {p: F[F.unit == p] for p in ps}
    bs = [dif(pd.concat([G[q] for q in rng.choice(ps, len(ps))])) for _ in range(n)]
    lo, hi = np.percentile(bs, [5, 95]); return dict(units=len(ps), d=float(dif(F)), lo=float(lo), hi=float(hi))
last = lambda F: F.sort_values("date").groupby("plant").tail(1)
res["boot"] = {"2024 all, plant-views (as submitted)": boot(E[2024], None), "2024 all, physical plants": boot(E[2024], phys),
               "2024 final, plant-views (as submitted)": boot(last(E[2024]), None), "2024 final, physical plants": boot(last(E[2024]), phys),
               "2021 all (plants = views)": boot(E[2021], None)}
print("A. bootstrap of RMSE(L) - RMSE(S), 90% interval"); [print(f"   {k}: {v['d']:+.1f} ({v['lo']:+.1f} to {v['hi']:+.1f}), {v['units']} units") for k, v in res["boot"].items()]

# ---------------------------------------------------------------- B. cross-season selection
tags = ["v6", "v6_regpan", "v9", "v9_glin", "v9_glin_both", "v9_glin_min", "v9_hid", "v9_hid_glin", "v9_hid_glin_min", "v9_hid_glin_both", "v9_glin_box", "v9_hid_glin_box", "v9_glin_post", "v9_hid_glin_post"]
V = {}
for t in tags:
    for y in (2024, 2021):
        F = pd.read_csv(DATA/"variants"/f"{t}_{y}.csv"); V[(t, y)] = st(F.L_h_cm-F.manual)
flat = {y: st(pd.read_csv(DATA/f"ours_final_{y}.csv").P_h_cm-pd.read_csv(DATA/f"ours_final_{y}.csv").manual) for y in (2024, 2021)}
sel = {}
for ysel, ytest in ((2021, 2024), (2024, 2021)):
    ok = [t for t in tags if V[(t, ysel)]["rmse"] <= flat[ysel]["rmse"]]   # the RMSE screen of Section 2.2, on one season only
    best_rule = min(ok, key=lambda t: V[(t, ysel)]["rmse"]) if ok else None
    best_rmse = min(tags, key=lambda t: V[(t, ysel)]["rmse"])
    by_bias = min(ok, key=lambda t: abs(V[(t, ysel)]["bias"])) if ok else None   # the whole rule of Section 2.2 on one season: screen, then lowest |bias|
    sel[f"chosen on {ysel}, tested on {ytest}"] = dict(meet_rule=ok, best_by_rule=best_rule, best_by_rmse=best_rmse,
        test_rule=V[(best_rule, ytest)] if best_rule else None, test_rmse=V[(best_rmse, ytest)], select_rule=V[(best_rule, ysel)] if best_rule else None, select_rmse=V[(best_rmse, ysel)],
        chosen_by_stated_rule=by_bias, test_stated_rule=V[(by_bias, ytest)] if by_bias else None, select_stated_rule=V[(by_bias, ysel)] if by_bias else None,
        flat_test=flat[ytest])
# the selection of Section 2.2: RMSE no worse than the flat-prior reference in both seasons, then the lowest absolute bias averaged over the two seasons
screen = [t for t in tags if all(V[(t, y)]["rmse"] <= flat[y]["rmse"] for y in (2024, 2021))]
mab = {t: (abs(V[(t, 2024)]["bias"])+abs(V[(t, 2021)]["bias"]))/2 for t in screen}
res["selection"] = dict(pass_rmse_screen=screen, mean_abs_bias=mab, chosen=min(mab, key=mab.get))
print("\nB0. two-season RMSE screen:", screen); print("    mean absolute bias:", {t: round(v, 2) for t, v in mab.items()}, "-> chosen:", res["selection"]["chosen"])
res["cross_season"] = sel; res["variants"] = {f"{t}|{y}": v for (t, y), v in V.items()}; res["flat"] = flat
print("\nB. configuration chosen on one season, tested on the other")
for k, v in sel.items():
    print(f"   {k}: pass the RMSE screen on the selection season: {v['meet_rule']}")
    if v["best_by_rule"]: print(f"      lowest RMSE among them: {v['best_by_rule']}  -> test bias {v['test_rule']['bias']:+.1f} RMSE {v['test_rule']['rmse']:.1f}")
    print(f"      best by RMSE alone: {v['best_by_rmse']} -> test bias {v['test_rmse']['bias']:+.1f} RMSE {v['test_rmse']['rmse']:.1f}")
    if v["chosen_by_stated_rule"]: print(f"      by the rule of Section 2.2 (screen, then lowest absolute bias): {v['chosen_by_stated_rule']} -> test bias {v['test_stated_rule']['bias']:+.1f} RMSE {v['test_stated_rule']['rmse']:.1f} (flat-prior reference {v['flat_test']['bias']:+.1f} / {v['flat_test']['rmse']:.1f})")
print("   released model: 2024", V[("v9_hid_glin_both", 2024)], " 2021", V[("v9_hid_glin_both", 2021)])

# ---------------------------------------------------------------- C. staged ablation from released files
abl = {}
for y in (2024, 2021):
    O = pd.read_csv(DATA/f"ours_final_{y}.csv", parse_dates=["date"]); S_ = pd.read_csv(DATA/f"single_image_ai_{y}.csv", parse_dates=["date"])
    scol = [c for c in S_.columns if c.startswith("S_h")][0]
    rows = {"1 single pass of the detector": S_[scol]-S_.manual,
            "2 + 36 augmented passes (tallest box top)": (O.P_pose_top_cm if "P_pose_top_cm" in O else O.L_pose_top_cm)-O.manual,
            "4 + segmentation, flat prior (one image)": O.P_h_cm-O.manual}
    for lab, t in (("5 + prior, image-only prompt", "v9_hid_glin_box"), ("5b + prior, prediction-only prompt", "v9_hid_glin"), ("6 + prior, pooled prompts (proposed)", "v9_hid_glin_both")):
        F = pd.read_csv(DATA/"variants"/f"{t}_{y}.csv"); rows[lab] = F.L_h_cm-F.manual
    abl[y] = {k: st(v) for k, v in rows.items()}
    if y == 2024:
        for lab, (src, col) in {"late: flat prior": ("O", "P_h_cm"), "late: proposed": ("O", "L_h_cm")}.items():
            m = per24(O.date) == "late"; abl[y][lab] = st((O[col]-O.manual)[m])
        Bx = pd.read_csv(DATA/"variants"/"v9_hid_glin_box_2024.csv", parse_dates=["date"]); abl[y]["late: image-only prompt"] = st((Bx.L_h_cm-Bx.manual)[per24(Bx.date) == "late"])
        abl[y]["late: tallest box top"] = st(((O.P_pose_top_cm if "P_pose_top_cm" in O else O.L_pose_top_cm)-O.manual)[per24(O.date) == "late"])
res["ablation"] = {str(y): v for y, v in abl.items()}
print("\nC. staged ablation (found, bias, RMSE, MAE)")
for y in (2024, 2021):
    for k, v in abl[y].items(): print(f"   {y} {k:45s} n {v['n']:3d}  {v['bias']:+6.1f} {v['rmse']:5.1f} {v['mae']:5.1f}")

# ---------------------------------------------------------------- D. prior + detector, no segmentation (replay with no candidates)
from final_filter_v5 import Data2024, Data2021, to_frame
from final_filter_v9 import run
from run_final import FINAL
from run_replay import load
class NoSam(dict):
    def __getitem__(self, k): return []
for y in (2024, 2021):
    D = Data2024() if y == 2024 else Data2021(); rp = load(y); rp["sam"] = NoSam()
    L = run(D, g0=(4.0/D.scale, 2.0/D.scale), maskdir=None, replay=rp, verbose=False, **FINAL)
    F = to_frame({k: {kk: vv for kk, vv in v.items() if kk != "track"} for k, v in L.items()}, D, "L_"); F.to_csv(OUT/f"nosam_prior_{y}.csv", index=False)
    a = st(F.L_h_cm-F.manual); res["ablation"][str(y)]["3 + prior, detector only (no segmentation)"] = a
    print(f"D. {y} prior + detector only (no segmentation): n {a['n']} {a['bias']:+.1f} {a['rmse']:.1f} {a['mae']:.1f}")
    if y == 2024: b = st((F.L_h_cm-F.manual)[per24(F.date) == "late"]); res["ablation"]["2024"]["late: prior + detector only"] = b; print("   late:", b)
json.dump(res, open(OUT/"rev_numbers.json", "w"), indent=1, default=float)
