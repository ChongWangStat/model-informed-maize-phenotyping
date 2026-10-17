"""KAT4IA and SS-CNN run AS PUBLISHED but PREFIX-CAUSALLY: at each validation date t the pipeline sees only the camera's
images up to and including t. Their change point, plant count, usable early images, column cuts, the SS-CNN `cut` row,
the count-consistency rule and the growth-curve step (spline df 4.5 -> IQR outlier removal -> monotone correction) are all
recomputed on that prefix, and the curve is read at t. No later image is used. The per-image steps (KAT4IA mask, SS-CNN
separation for a given cut row, late band measurement) are deterministic per image and cached by (image, cut).
Scored with the article's protocol: the band whose column lies within 45 px of the plant's recorded column.
2024: the 232 stake-based records; 2021: the 61 records. Needs the images and plant-pixel masks (plant_masks.py; every daily
image for 2024) and the SS-CNN weights.
Usage: python causal_baselines.py prep [2024|2021]     # SS-CNN separation of the late images (cached in work/)
       python causal_baselines.py run  [2024|2021]     # -> results/causal_stakes_2024.csv or results/causal_baselines_2021.csv
"""
import os, sys, json, re, datetime as dt
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
from kat4ia_height import early_sequence, late_sequence
from run_baselines import their_curve as _their_curve, smooth_spline_df
def their_curve(td, h):
    """their curve step; with fewer than five survivors after their outlier removal the spline cannot be fitted and the survivors are used as they are."""
    try: return _their_curve(td, h)
    except ValueError:
        td = np.asarray(td, float); h = np.asarray(h, float); k = ~np.isnan(h); x, y = td[k], h[k]
        if len(x) < 5: return x, y
        f = smooth_spline_df(x, y, 4.5); resid = y-f(x); q1, q3 = np.quantile(resid, [0.25, 0.75]); iqr = q3-q1
        keep = (resid >= q1-2.5*iqr) & (resid <= q3+2.5*iqr); return x[keep], y[keep]
from paths import DATA, WORK, PHOTOS_2021, out
YEAR = int(sys.argv[2]) if len(sys.argv) > 2 else 2024
MATCH = 45.0
if YEAR == 2024:
    from run_baselines import camera_files_2024, date_of as _date_of
    GEO = 0.344881; MASKDIR = WORK/"kat4ia_masks_2024"
    R = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"])
    REC = pd.DataFrame(dict(plant=R.uid, cam=R.cam, date=R.date, manual=R.manual))
    POS = R.groupby(["cam", "uid"]).x_col.median()                                      # plant identity by column (scoring only)
    def camera_files(cam):
        files = camera_files_2024(cam); return files, [pd.Timestamp(_date_of(p)) for p in files]
    T0 = pd.Timestamp("2024-06-01")
else:
    GEO = 0.415886; IMG = PHOTOS_2021; MASKDIR = WORK/"kat4ia_masks_2021"
    R = pd.read_csv(DATA/"records_2021.csv", parse_dates=["date"])
    REC = pd.DataFrame(dict(plant=R.uid, cam=R.cam, date=R.date, manual=R.manual, x=R.x_root))
    POS = REC.groupby(["cam", "plant"]).x.median()
    def camera_files(cam):
        files = sorted(IMG.glob(f"{cam}_2021-*.JPG")); return files, [pd.Timestamp(p.stem.split("_")[1]) for p in files]
    T0 = pd.Timestamp("2021-06-01")
FG = WORK/f"fg_causal_{YEAR}"; FG.mkdir(parents=True, exist_ok=True); LATE = WORK/f"late_causal_{YEAR}"; LATE.mkdir(parents=True, exist_ok=True)
EARLY = dict(cr10=0.1, cr11=0.025, cr12=0.075, sep1=10, p=2, cr20=0.2, sep2=50, cr31=0.1, cr32=0.1, cr3=0.025)          # the authors' values
LATEKW = dict(cr11=0.075, cr12=0.025, p=2, cr20=0.4, sep=30, cr31=0.15, cr32=0.15, cr33=0.025, cr34=0.01)

def load_masks(files): return [(np.asarray(Image.open(MASKDIR/f"{p.stem}.png").convert("L")) > 127).astype(np.float32) for p in files]

def prefix_stage(masks, dates, t):
    """their early stage on the images up to t: (indices of the prefix, early result, cut row) or None if it cannot run."""
    idx = [i for i, d in enumerate(dates) if d <= t]
    if len(idx) < 2: return idx, None, None
    try: e = early_sequence([masks[i] for i in idx], **EARLY)
    except Exception: return idx, None, None
    use = e["use"]; cut = int(np.median(e["row_cut"][use, 0])) if len(use) else int(0.5*masks[0].shape[0])
    return idx, e, cut

def late_key(p, cut): return f"{p.stem}__cut{cut}"

def prep(cam, sscnn):
    from sscnn_sep import separate
    files, dates = camera_files(cam); masks = load_masks(files)
    for t in sorted(REC[REC.cam == cam].date.unique()):
        idx, e, cut = prefix_stage(masks, dates, pd.Timestamp(t))
        if e is None: continue
        for i in range(e["change_ind"], len(idx)):
            key = late_key(files[i], cut); lf = LATE/f"{key}.json"; fgf = FG/f"{key}.png"
            if lf.exists(): continue
            if fgf.exists(): fg = (np.asarray(Image.open(fgf).convert("L")) > 127).astype(np.uint8)
            else:
                img = np.asarray(Image.open(files[i]).convert("RGB"), np.float32)/255
                fg = separate(img, masks[i].astype(np.uint8), sscnn, cut=cut); Image.fromarray((fg*255).astype(np.uint8)).save(fgf)
            L = late_sequence([fg.astype(np.float32)], 0, **LATEKW)[0]
            json.dump(dict(n_plant=int(L["n_plant"]), heights=[float(x) for x in L["heights"]], col_pos=[float(x) if np.isfinite(x) else None for x in L["col_pos"]]), open(lf, "w"))
            print(cam[:12], pd.Timestamp(t).date(), "image", dates[i].date(), "cut", cut, "n_plant", L["n_plant"], flush=True)

def run_camera_causal(cam):
    files, dates = camera_files(cam); masks = load_masks(files)
    plants = POS.loc[cam]; v = REC[REC.cam == cam]; out = []; info = []
    for t in sorted(v.date.unique()):
        t = pd.Timestamp(t); idx, e, cut = prefix_stage(masks, dates, t)
        if e is None: info.append(dict(cam=cam, date=t, n_images=len(idx), K=None)); continue
        K, use, ci = e["plant_num"], e["use"], e["change_ind"]; series = {}
        for r, i in enumerate(use):
            for j in range(K): series.setdefault(("KAT4IA", j), []).append(((dates[i]-T0).days, e["heights"][j, r], e["col_pos"][j, r]))
        n_late_ok = 0
        for i in range(ci, len(idx)):
            lf = LATE/f"{late_key(files[i], cut)}.json"
            if not lf.exists(): continue
            L = json.load(open(lf))
            if L["n_plant"] == K:
                n_late_ok += 1
                for j in range(K): series.setdefault(("SS-CNN", j), []).append(((dates[i]-T0).days, L["heights"][j], L["col_pos"][j] if L["col_pos"][j] is not None else np.nan))
        info.append(dict(cam=cam, date=t, n_images=len(idx), K=K, change_ind=ci, n_use_early=len(use), cut=cut, n_late_K=n_late_ok))
        tq = (t-T0).days
        for meth, bands in [("KAT4IA", {j: series.get(("KAT4IA", j), []) for j in range(K)}),
                            ("SS-CNN", {j: series.get(("KAT4IA", j), [])+series.get(("SS-CNN", j), []) for j in range(K)})]:
            for j, ser in bands.items():
                if not ser: continue
                ser = sorted(ser); td = np.array([s[0] for s in ser], float); h = np.array([s[1] for s in ser], float)
                colj = np.nanmedian([s[2] for s in ser])
                if np.isnan(colj): continue
                xk, ck = their_curve(td, h)
                if len(xk) == 0 or not (np.nanmin(xk) <= tq <= np.nanmax(xk)): continue           # their curve gives no value at t without an image at or after t
                hval = float(np.interp(tq, xk, ck)) if len(xk) > 1 else float(ck[0])
                if not np.isfinite(hval): continue
                for u, xu in plants.items():
                    if abs(xu-colj) <= MATCH and ((v.plant == u) & (v.date == t)).any():
                        out.append(dict(plant=u, date=t, method=meth, h_px=hval, dx=colj-xu))
    return pd.DataFrame(out), pd.DataFrame(info)

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    cams = sorted(REC.cam.unique())
    if mode == "prep":
        from load_models import sscnn_model
        m = sscnn_model()
        for cam in cams: prep(cam, m)
    else:
        res = [run_camera_causal(cam) for cam in cams]; D = pd.concat([r[0] for r in res], ignore_index=True); I = pd.concat([r[1] for r in res], ignore_index=True)
        I.to_csv(out(f"causal_stage_info_{YEAR}.csv"), index=False); print(I.to_string())
        if len(D):
            D = D.sort_values("dx", key=np.abs).groupby(["plant", "date", "method"], as_index=False).first()           # nearest band to the plant
            W = D.pivot_table(index=["plant", "date"], columns="method", values="h_px").reset_index()
        else: W = pd.DataFrame(columns=["plant", "date"])
        W = REC[["plant", "date", "manual"]].merge(W, on=["plant", "date"], how="left")
        for c in ["KAT4IA", "SS-CNN"]:
            if c not in W: W[c] = np.nan
            W[c+"_cm"] = GEO*W[c].astype(float)
        name = "causal_stakes_2024.csv" if YEAR == 2024 else "causal_baselines_2021.csv"
        W.to_csv(out(name), index=False)
        for f in (name, f"causal_stage_info_{YEAR}.csv"):
            a = pd.read_csv(DATA/f); b = pd.read_csv(out(f)); print(f"results/{f} identical to data/{f}:", a.equals(b))
        def st(v, m):
            e = (v-m).dropna(); return f"found {len(e):3d}: bias {e.mean():+5.1f} RMSE {np.sqrt((e**2).mean()):5.1f} MAE {e.abs().mean():5.1f}" if len(e) else "found   0"
        if YEAR == 2024:
            per = pd.cut(W.date, [pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-12"), pd.Timestamp("2024-07-20"), pd.Timestamp("2024-08-01")], labels=["early", "mid", "late"]).astype(str)
            groups = [(p, W if p == "all" else W[per == p]) for p in ["early", "mid", "late", "all"]]
        else: groups = [(str(d.date()), W[W.date == d]) for d in sorted(W.date.unique())]+[("all", W)]
        for p, s in groups: print(f"{p:10s} n={len(s):3d} | KAT4IA causal {st(s['KAT4IA_cm'], s.manual)} | SS-CNN causal {st(s['SS-CNN_cm'], s.manual)}")
        last = W.sort_values("date").groupby("plant").tail(1); print(f"final      n={len(last):3d} | KAT4IA causal {st(last['KAT4IA_cm'], last.manual)} | SS-CNN causal {st(last['SS-CNN_cm'], last.manual)}")
