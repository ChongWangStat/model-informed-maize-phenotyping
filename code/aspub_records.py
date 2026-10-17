"""KAT4IA / SS-CNN run AS PUBLISHED (one pass over the finished season; their curve fitted to every image of the band and read
at the validation dates), scored with the paper's protocol on the same records as everything else:
  2024: the 232 stake-based records; 2021: the 61 records.  Band = their left-to-right band whose column in that image lies
  within 45 px of the plant's column; 'found' = the pipeline produced a per-image height for that band on that date
  (KAT4IA: early-stage image kept by its count-consistency rule; SS-CNN: late-stage image with their plant count).
Per-image outputs are those of run_baselines.py (work/baselines_2024/) and run_baselines_2021.py
(work/baseline_2021_per_image.csv); nothing is re-run.
Writes results/aspub_<year>.csv (compared with data/) and prints found counts and errors by period / date."""
import sys, json, numpy as np, pandas as pd
from run_baselines import their_curve
from paths import DATA, WORK, out
MATCH = 45.0
def score(B, REC, POS, GEO, t0):
    """B: per-image rows (cam, date, band, h_px, col, method). REC: records (plant, cam, date, manual). POS: (cam, plant) -> column."""
    out = []
    for cam, v in REC.groupby("cam"):
        b = B[B.cam == cam].copy()
        if len(b) == 0: out.append(v.assign(KAT4IA=np.nan, **{"SS-CNN": np.nan})); continue
        b["td"] = (b.date-t0).dt.days.astype(float)
        curves = {}
        for band, g in b.groupby("band"):
            g = g.sort_values("date")
            try: xk, ck = their_curve(g.td.values, g.h_px.values)
            except Exception: xk, ck = g.td.values, g.h_px.values
            curves[band] = (np.asarray(xk, float), np.asarray(ck, float))
        rows = []
        for _, r in v.iterrows():
            x0 = POS.loc[(cam, r.plant)]; here = b[b.date == r.date]; rec = dict(r)
            for m in ["KAT4IA", "SS-CNN"]:
                h = here[here.method == m]
                val = np.nan
                if len(h):
                    j = int(np.argmin(np.abs(h.col.values-x0)))
                    if abs(h.col.values[j]-x0) <= MATCH:
                        xk, ck = curves[h.band.values[j]]; tq = (r.date-t0).days
                        val = float(np.interp(tq, xk, ck)) if (len(xk) >= 2 and xk.min() <= tq <= xk.max()) else float(h.h_px.values[j])
                rec[m] = val
            rows.append(rec)
        out.append(pd.DataFrame(rows))
    W = pd.concat(out, ignore_index=True)
    for m in ["KAT4IA", "SS-CNN"]: W[m+"_cm"] = GEO*W[m].astype(float)
    return W
def st(v, m):
    e = (v-m).dropna(); return f"found {len(e):3d}: {e.mean():+5.1f} / {np.sqrt((e**2).mean()):5.1f} / {e.abs().mean():5.1f}" if len(e) else "found   0"
# ---- 2024 ----
R = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"])
REC = pd.DataFrame(dict(plant=R.uid, cam=R.cam, date=R.date, manual=R.manual)); POS = R.groupby(["cam", "uid"]).x_col.median()
B = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in sorted((WORK/"baselines_2024").glob("*.csv"))], ignore_index=True).rename(columns={"camera": "cam", "plant_ltr": "band"})
W24 = score(B, REC, POS, 0.344881, pd.Timestamp("2024-06-01")); W24.to_csv(out("aspub_2024.csv"), index=False)
per = pd.cut(W24.date, [pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-12"), pd.Timestamp("2024-07-20"), pd.Timestamp("2024-08-01")], labels=["early", "mid", "late"]).astype(str)
print("2024 as published (232 records): bias / RMSE / MAE cm")
for p, s in [(p, W24 if p == "all" else W24[per == p]) for p in ["early", "mid", "late", "all"]]: print(f"  {p:5s} n={len(s):3d} | KAT4IA {st(s['KAT4IA_cm'], s.manual)} | SS-CNN {st(s['SS-CNN_cm'], s.manual)}")
last = W24.sort_values("date").groupby("plant").tail(1); print(f"  final n={len(last):3d} | KAT4IA {st(last['KAT4IA_cm'], last.manual)} | SS-CNN {st(last['SS-CNN_cm'], last.manual)}")
# ---- 2021 ----
R21 = pd.read_csv(DATA/"records_2021.csv", parse_dates=["date"])
REC21 = pd.DataFrame(dict(plant=R21.uid, cam=R21.cam, date=R21.date, manual=R21.manual, x=R21.x_root))
POS21 = REC21.groupby(["cam", "plant"]).x.median(); REC21 = REC21.drop(columns="x")
B21 = pd.read_csv(WORK/"baseline_2021_per_image.csv", parse_dates=["date"])
W21 = score(B21, REC21, POS21, 0.415886, pd.Timestamp("2021-06-01")); W21.to_csv(out("aspub_2021.csv"), index=False)
print("2021 as published (61 records): bias / RMSE / MAE cm")
for d, s in W21.groupby("date"): print(f"  {d.date()} n={len(s):3d} | KAT4IA {st(s['KAT4IA_cm'], s.manual)} | SS-CNN {st(s['SS-CNN_cm'], s.manual)}")
print(f"  all        n={len(W21):3d} | KAT4IA {st(W21['KAT4IA_cm'], W21.manual)} | SS-CNN {st(W21['SS-CNN_cm'], W21.manual)}")
last = W21.sort_values("date").groupby("plant").tail(1); print(f"  final      n={len(last):3d} | KAT4IA {st(last['KAT4IA_cm'], last.manual)} | SS-CNN {st(last['SS-CNN_cm'], last.manual)}")
# consistency with the cumulative runs: same records
C24 = pd.read_csv(DATA/"causal_stakes_2024.csv"); C21 = pd.read_csv(DATA/"causal_baselines_2021.csv")
print("record sets match cumulative files:", len(C24) == len(W24) and set(C24.plant) == set(W24.plant), len(C21) == len(W21) and set(C21.plant) == set(W21.plant))
for y in (2024, 2021): print(f"results/aspub_{y}.csv identical to data/aspub_{y}.csv:", pd.read_csv(out(f"aspub_{y}.csv")).equals(pd.read_csv(DATA/f"aspub_{y}.csv")))
