"""Summaries of the live record-date experiments (out/live/<tag>_<year>.csv)."""
from common import *
import numpy as np, pandas as pd, json
DATA = PKG/"data"; LIVE = OUT/"live"
def st(e):
    e = np.asarray(e, float); e = e[np.isfinite(e)]
    return dict(n=int(len(e)), bias=float(e.mean()), rmse=float(np.sqrt((e**2).mean()))) if len(e) else dict(n=0, bias=np.nan, rmse=np.nan)
def per24(d): d = pd.to_datetime(d); return np.where(d <= pd.Timestamp("2024-07-12"), "early", np.where(d <= pd.Timestamp("2024-07-20"), "mid", "late"))
def load(tag, y):
    f = LIVE/f"{tag}_{y}.csv"
    return pd.read_csv(f, parse_dates=["date"]) if f.exists() else None
res = {}; B = {y: load("base", y) for y in (2024, 2021)}
for y in (2024, 2021):
    if B[y] is None: continue
    ref = pd.read_csv(DATA/f"ours_final_{y}.csv", parse_dates=["date"]).sort_values(["plant", "date"]).reset_index(drop=True)
    d = np.abs(B[y].sort_values(["plant", "date"]).reset_index(drop=True).L_h_cm-ref.L_h_cm)
    print(f"base {y}: max |difference| from the released estimates {d.max():.2e} cm"); res[f"base_check_{y}"] = float(d.max())
print("\none-at-a-time (bias / RMSE, cm; change of RMSE from the released model)")
LAB = dict(base="released model", nomask="no plant-pixel classifier", eq3_single="Eq. 3: single normal (eps = 0)", eq3_wide="Eq. 3: outlier sd 75 px", conf10="detector confidence >= 0.10", conf25="detector confidence >= 0.25",
           sige12="sigma_e 12.5 px", sige50="sigma_e 50 px", qh2="sigma_h 2", qh8="sigma_h 8", qg05="sigma_g 0.5", qg2="sigma_g 2", g0_2="initial rate 2 cm/day", g0_6="initial rate 6 cm/day", init_wide="initial height range doubled")
for tag, lab in LAB.items():
    row = {}
    for y in (2024, 2021):
        F = load(tag, y)
        if F is None: continue
        a = st(F.L_h_cm-F.manual); row[y] = a
        if y == 2024: row["late"] = st((F.L_h_cm-F.manual)[per24(F.date) == "late"])
    if not row: continue
    res[tag] = {str(k): v for k, v in row.items()}
    s = "  ".join(f"{y} n {row[y]['n']} {row[y]['bias']:+.1f} / {row[y]['rmse']:.1f} ({row[y]['rmse']-st(B[y].L_h_cm-B[y].manual)['rmse']:+.1f})" for y in (2024, 2021) if y in row)
    print(f"   {lab:32s} {s}" + (f"  late-2024 {row['late']['bias']:+.1f} / {row['late']['rmse']:.1f}" if "late" in row else ""))

def idx(F):  # 1-based index of the record's date among its camera's record dates
    D = {c: {d: i+1 for i, d in enumerate(sorted(g.date.unique()))} for c, g in F.groupby("cam")}
    return np.array([D[c][d] for c, d in zip(F.cam, F.date)])
print("\nrecovery from a wrong segmentation (+30 cm candidate replaces all candidates at the j-th image-date of every camera): estimate minus the released estimate, same records")
rec = {}
for y in (2024, 2021):
    if B[y] is None: continue
    b = B[y].set_index(["plant", "date"]); b["k"] = idx(B[y].set_index(["plant", "date"]).reset_index()); lagrows = []
    for j in (1, 2, 3):
        F = load(f"inject{j}", y)
        if F is None: continue
        f = F.set_index(["plant", "date"]).reindex(b.index); lag = b.k-j
        for L in (0, 1, 2, 3):
            m = (lag == L) & f.L_h_cm.notna() & b.L_h_cm.notna()
            if m.sum(): lagrows.append(dict(j=j, lag=L, n=int(m.sum()), shift=float((f.L_h_cm-b.L_h_cm)[m].mean()), bias_inj=float((f.L_h_cm-f.manual)[m].mean()), rmse_inj=float(np.sqrt(((f.L_h_cm-f.manual)[m]**2).mean())),
                                                bias_base=float((b.L_h_cm-b.manual)[m].mean()), rmse_base=float(np.sqrt(((b.L_h_cm-b.manual)[m]**2).mean()))))
    T = pd.DataFrame(lagrows)
    if len(T):
        print(f"  {y}"); print(T.round(1).to_string(index=False)); rec[f"inject_{y}"] = T.to_dict("records")
        for L, g in T.groupby("lag"): print(f"     lag {L}: n {g.n.sum()}, mean shift {np.average(g['shift'], weights=g.n):+.1f} cm")
print("\nrecovery from a missed image (the j-th image-date of every camera dropped): the following dates, same records")
for y in (2024, 2021):
    if B[y] is None: continue
    b = B[y].set_index(["plant", "date"]); b["k"] = idx(B[y]); lagrows = []
    for j in (2, 3, 4):
        F = load(f"drop{j}", y)
        if F is None: continue
        f = F.set_index(["plant", "date"]).reindex(b.index); lag = b.k-j
        for L in (1, 2):
            m = (lag == L) & b.L_h_cm.notna()
            if m.sum(): lagrows.append(dict(j=j, lag=L, n=int(m.sum()), found=int(f.L_h_cm[m].notna().sum()), bias_drop=float((f.L_h_cm-f.manual)[m].mean()), rmse_drop=float(np.sqrt(((f.L_h_cm-f.manual)[m]**2).mean())),
                                                bias_base=float((b.L_h_cm-b.manual)[m].mean()), rmse_base=float(np.sqrt(((b.L_h_cm-b.manual)[m]**2).mean())), mean_abs_change=float((f.L_h_cm-b.L_h_cm)[m].abs().mean())))
    T = pd.DataFrame(lagrows)
    if len(T):
        print(f"  {y}"); print(T.round(1).to_string(index=False)); rec[f"drop_{y}"] = T.to_dict("records")
        for L, g in T.groupby("lag"):
            w = g.n; print(f"     lag {L}: n {w.sum()} found {g.found.sum()}; with the image dropped {np.average(g.bias_drop, weights=w):+.1f} / {np.sqrt(np.average(g.rmse_drop**2, weights=w)):.1f}; released {np.average(g.bias_base, weights=w):+.1f} / {np.sqrt(np.average(g.rmse_base**2, weights=w)):.1f}")
res["recovery"] = rec
json.dump(res, open(OUT/"live_summary.json", "w"), indent=1, default=float)
