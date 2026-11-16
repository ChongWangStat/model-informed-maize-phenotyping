"""Tables 1-3 and every number in the text of the article, from the per-record estimates in data/:
  ours_final_<year>.csv            longitudinal AI (the proposed model; columns L_*) and the flat-prior ablation (P_h_cm)
  single_image_ai_<year>.csv       single-image AI prediction (code/single_image_ai.py)
  causal_stakes_2024.csv, causal_baselines_2021.csv    KAT4IA and SS-CNN given the images cumulatively
  aspub_<year>.csv                 KAT4IA and SS-CNN run as published, once over the finished season
  ours_reference_<year>.csv        reference intervals for the manual height and the growth between images (run_reference.py)
  cross_view_2024.csv              the seven plants seen by two cameras (cross_view.py)
  ours_v6_<year>.csv               the first version of the model (Section 2.2, "How the model was developed"; run_variants.py v6)
  app_daily_2024.csv               the application run over every daily image of 2024 (Discussion), from run_app_daily.py
                                   (results/app_daily_2024.csv, copied to data/); not released
Writes to results/: paper_records_<year>.csv (every method on every record), tables_final.tex (Tables 1 and 3),
table_coverage.tex (Table 2), numbers_pp.tex (one macro per number), proper_scores.csv (CRPS and interval score).
Usage: python make_paper.py"""
import numpy as np, pandas as pd
from scipy import stats
from paths import DATA, out

GEO24, GEO21 = 0.344881, 0.415886
PER = [("early", "Early, 5--10 Jul", pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-12")),
       ("mid", "Mid, 15--18 Jul", pd.Timestamp("2024-07-12"), pd.Timestamp("2024-07-20")),
       ("late", "Late, 23--28 Jul", pd.Timestamp("2024-07-20"), pd.Timestamp("2024-08-01"))]
TAGS = [("Kat", "KAT"), ("Ss", "SS"), ("L", "L"), ("P", "P"), ("S", "S"), ("KatPub", "KATpub"), ("SsPub", "SSpub")]
METHODS = [("KAT4IA, cumulative", "KAT"), ("SS-CNN, cumulative", "SS"), ("Single-image AI prediction", "S"), ("Longitudinal AI (proposed)", "L")]
BOOT_N, BOOT_SEED = 4000, 20260930
PHYS = dict(pd.read_csv(DATA/"validation_stakes_2024.csv")[["uid", "plant"]].drop_duplicates().values)      # plant-view -> physical plant (2024; in 2021 a plant has one view)


def day(d): d = pd.Timestamp(d); return f"{d.day} {d:%b}"
def st(v, m):
    e = np.asarray(v, float)-np.asarray(m, float); k = np.isfinite(e)
    return (int(k.sum()), e[k].mean(), np.sqrt((e[k]**2).mean()), np.abs(e[k]).mean()) if k.any() else (0, np.nan, np.nan, np.nan)
def fm(x, signed=False):
    if not np.isfinite(x): return "--"
    s = f"{x:+.1f}" if signed else f"{x:.1f}"; return s.replace("-", "$-$", 1) if s.startswith("-") else s


# ---------------------------------------------------------------- every method on every record
def records(year):
    O = pd.read_csv(DATA/f"ours_final_{year}.csv", parse_dates=["date"])
    C = pd.read_csv(DATA/("causal_stakes_2024.csv" if year == 2024 else "causal_baselines_2021.csv"), parse_dates=["date"])
    C = C[["plant", "date", "KAT4IA_cm", "SS-CNN_cm"]].rename(columns={"KAT4IA_cm": "KAT", "SS-CNN_cm": "SS"})
    A = pd.read_csv(DATA/f"aspub_{year}.csv", parse_dates=["date"])[["plant", "date", "KAT4IA_cm", "SS-CNN_cm"]].rename(columns={"KAT4IA_cm": "KATpub", "SS-CNN_cm": "SSpub"})
    S = pd.read_csv(DATA/f"single_image_ai_{year}.csv", parse_dates=["date"])[["plant", "date", "S_h_cm"]].rename(columns={"S_h_cm": "S"})
    E = O.rename(columns={"L_h_cm": "L", "P_h_cm": "P", "L_q05_cm": "lo90", "L_q95_cm": "hi90", "L_q10_cm": "lo80", "L_q90_cm": "hi80", "L_sd_cm": "sdL"})
    E["first"] = E.L_first.astype(bool)
    E = E[["plant", "cam", "date", "manual", "L", "P", "lo90", "hi90", "lo80", "hi80", "sdL", "first", "L_prior_mean_cm", "L_prior_sd_cm", "L_pose_top_cm", "L_ext_px_cm", "L_g", "L_track"]]
    E = E.merge(C, on=["plant", "date"], how="left").merge(A, on=["plant", "date"], how="left").merge(S, on=["plant", "date"], how="left")
    assert len(E) == len(O) == len(C) == len(A) == len(S), (len(E), len(O), len(C), len(A), len(S))
    if year == 2024:
        E["period"] = ""
        for key, lab, a, b in PER: E.loc[(E.date >= a) & (E.date < b), "period"] = key
        E["block"] = E.period
    else: E["block"] = E.date.map(day)
    E.to_csv(out(f"paper_records_{year}.csv"), index=False); return E


E24, E21 = records(2024), records(2021)


# ---------------------------------------------------------------- Tables 1 and 3: one block of four methods per period / date, then all records
def table(E, blocks):
    rows = []
    for lab, s in [(lab, E[E.block == key]) for key, lab in blocks]+[("All", E)]:
        for i, (name, col) in enumerate(METHODS):
            n, b, r, a = st(s[col], s.manual)
            cells = [f"{n} of {len(s)}"]+(["--", "--", "--"] if n == 0 else [fm(b, True), fm(r), fm(a)])
            rows.append((f"\\multirow{{4}}{{*}}{{{lab}}}" if i == 0 else "")+f" & {name} & "+" & ".join(cells)+" \\\\")
        rows.append("\\midrule")
    return "\n".join(rows[:-1])


with open(out("tables_final.tex"), "w") as f:
    f.write("\\newcommand{\\HdrMain}{Period & Method & Found & Bias & RMSE & MAE}\n")
    f.write(f"\\newcommand{{\\TabMain}}{{{table(E24, [(k, l) for k, l, _, _ in PER])}}}\n")
    f.write("\\newcommand{\\HdrTwentyOne}{Date & Method & Found & Bias & RMSE & MAE}\n")
    f.write(f"\\newcommand{{\\TabTwentyOne}}{{{table(E21, [(day(d), day(d)) for d in sorted(E21.date.unique())])}}}\n")


# ---------------------------------------------------------------- macros
mac = {}
def M(name, val, fmt="{:.1f}"):
    assert not any(ch.isdigit() for ch in name), name
    mac[name] = fmt.format(val) if isinstance(val, (int, float, np.floating, np.integer)) and np.isfinite(val) else str(val)
def emit(prefix, sub):
    for tag, col in TAGS:
        n, b, r, a = st(sub[col], sub.manual); M(f"{prefix}{tag}N", n, "{:d}"); M(f"{prefix}{tag}Bias", b, "{:+.1f}"); M(f"{prefix}{tag}RMSE", r); M(f"{prefix}{tag}MAE", a)
def cover(sub, prefix):
    """posterior interval for the tip in the frame (not the reference interval of Table 2)"""
    m = sub.manual.values; k = np.isfinite(sub.L.values)
    M(f"{prefix}CovNinety", 100*np.mean((sub.lo90.values[k] <= m[k]) & (m[k] <= sub.hi90.values[k])), "{:.0f}"); M(f"{prefix}WidthNinety", np.mean((sub.hi90-sub.lo90).values[k]))
    M(f"{prefix}CovEighty", 100*np.mean((sub.lo80.values[k] <= m[k]) & (m[k] <= sub.hi80.values[k])), "{:.0f}"); M(f"{prefix}SdPost", np.sqrt(np.mean(sub.sdL.values[k]**2)))
def varcomp(sub):
    """one-way random-effects ANOVA of the error: between-plant and within-plant sd"""
    F = sub.assign(e=sub.L-sub.manual); G = F.groupby("plant").e; ni = G.size(); mi = G.mean(); N = len(F); k = len(ni)
    ss_w = ((F.e-F.plant.map(mi))**2).sum(); ss_b = (ni*(mi-F.e.mean())**2).sum(); ms_w = ss_w/(N-k); ms_b = ss_b/(k-1); n0 = (N-(ni**2).sum()/N)/(k-1)
    return np.sqrt(max(0, (ms_b-ms_w)/n0)), np.sqrt(ms_w)
def last_of(E): return E.sort_values("date").groupby("plant").tail(1)
def boot(F, prefix):
    """L - S on the records the single-image AI prediction returned: difference in RMSE and in |bias|, with a 90% interval
    from a paired bootstrap over physical plants (BOOT_N resamples of the plants, with replacement, all records of a drawn
    plant kept; a 2024 plant seen by two cameras is drawn with its records from both views, PHYS maps a plant-view to its plant)."""
    F = F[F.S.notna()].assign(plant=lambda V: V.plant.map(lambda u: PHYS.get(u, u)))
    def dif(V):
        eL, eS = V.L-V.manual, V.S-V.manual
        return np.sqrt((eL**2).mean())-np.sqrt((eS**2).mean()), abs(eL.mean())-abs(eS.mean())
    rng = np.random.default_rng(BOOT_SEED); ps = sorted(F.plant.unique()); G = {p: F[F.plant == p] for p in ps}; r, b = [], []
    for _ in range(BOOT_N):
        x, y = dif(pd.concat([G[q] for q in rng.choice(ps, len(ps))])); r.append(x); b.append(y)
    x, y = dif(F)
    for nm, v, bs in (("DRmse", x, r), ("DBias", y, b)):
        lo, hi = np.percentile(bs, [5, 95]); M(f"{prefix}{nm}", v); M(f"{prefix}{nm}Lo", lo); M(f"{prefix}{nm}Hi", hi)


M("GeoScale", GEO24, "{:.6f}")
# 2024
last = last_of(E24)
M("NRecords", len(E24), "{:d}"); M("NPlants", E24.plant.nunique(), "{:d}")
M("NPlantsPhys", pd.read_csv(DATA/"validation_stakes_2024.csv").plant.nunique(), "{:d}")
M("NFirst", int(E24["first"].sum()), "{:d}"); M("UpdatedLN", int((~E24["first"]).sum()), "{:d}")
for key, lab, a, b in PER: M(f"N{key.capitalize()}", int((E24.period == key).sum()), "{:d}")
for tag, col in TAGS:
    M(f"Found{tag}", int(E24[col].notna().sum()), "{:d}"); M(f"FoundFinal{tag}", int(last[col].notna().sum()), "{:d}")
    for key, lab, a, b in PER: M(f"Found{key.capitalize()}{tag}", int(E24[E24.period == key][col].notna().sum()), "{:d}")
for key, lab, a, b in PER:
    s = E24[E24.period == key]; emit(f"All{key.capitalize()}", s); emit(f"OnSs{key.capitalize()}", s[s.SS.notna()]); emit(f"OnKat{key.capitalize()}", s[s.KAT.notna()]); emit(f"OnSsPub{key.capitalize()}", s[s.SSpub.notna()])
emit("AllAll", E24); emit("AllFinal", last); emit("OnSsAll", E24[E24.SS.notna()]); emit("OnKatAll", E24[E24.KAT.notna()]); emit("OnSsPubAll", E24[E24.SSpub.notna()]); emit("OnKatPubAll", E24[E24.KATpub.notna()])
emit("OnSAll", E24[E24.S.notna()]); emit("OnSFinal", last[last.S.notna()])
emit("Updated", E24[~E24["first"]]); cover(E24, ""); cover(E24[~E24["first"]], "Upd")
b_, w_ = varcomp(E24); M("PlantSd", b_); M("RecordSd", w_)
# 2021
lastY = last_of(E21); dates = sorted(E21.date.unique())
M("YNRecords", len(E21), "{:d}"); M("YNPlants", E21.plant.nunique(), "{:d}"); M("YNRows", E21.cam.nunique(), "{:d}"); M("YNDates", len(dates), "{:d}")
M("YDateList", ", ".join(f"{pd.Timestamp(d).day} {pd.Timestamp(d):%B}" for d in dates), "{}")
for tag, col in TAGS: M(f"YFound{tag}", int(E21[col].notna().sum()), "{:d}")
names = {"2021-07-02": "JulTwo", "2021-07-11": "JulEleven", "2021-07-18": "JulEighteen", "2021-07-30": "JulThirty", "2021-08-06": "AugSix"}
for d in dates:
    s = E21[E21.date == d]; emit("Y"+names[str(pd.Timestamp(d).date())], s); M("YN"+names[str(pd.Timestamp(d).date())], len(s), "{:d}")
emit("YAll", E21); emit("YFinal", lastY); emit("YOnKatAll", E21[E21.KAT.notna()]); emit("YOnSsAll", E21[E21.SS.notna()])
emit("YOnSAll", E21[E21.S.notna()]); emit("YOnSFinal", lastY[lastY.S.notna()]); cover(E21, "Y")
b_, w_ = varcomp(E21); M("YPlantSd", b_); M("YRecordSd", w_)
# what the longitudinal AI adds to the single-image AI prediction (Section 3.2, 3.3)
boot(E24, "BootAll"); boot(last, "BootFinal"); boot(E21, "YBootAll"); boot(lastY, "YBootFinal"); M("BootN", BOOT_N, "{:d}")
# growth-rate state: posterior mean rate at the final record, cm/day
M("GrowthFinalMean", float((last.L_g*GEO24).mean()), "{:.1f}"); M("GrowthFinalMin", float((last.L_g*GEO24).min()), "{:.1f}"); M("GrowthFinalMax", float((last.L_g*GEO24).max()), "{:.1f}")
# the first version of the model (single prompt from the prediction, half-normal ground, square-root-gap innovation, kernel pan)
for y, pre in ((2024, ""), (2021, "Y")):
    f = DATA/f"ours_v6_{y}.csv"
    if not f.exists(): print(f"missing {f.name}: {pre}First* macros not written"); continue
    V = pd.read_csv(f, parse_dates=["date"]); n, b, r, a = st(V.L_h_cm, V.manual); M(pre+"FirstAllBias", b, "{:+.1f}"); M(pre+"FirstAllRMSE", r)
    if y == 2021:
        s30 = V[V.date == "2021-07-30"]; n, b, r, a = st(s30.L_h_cm, s30.manual); M("YFirstJulThirtyBias", b, "{:+.1f}"); M("YFirstJulThirtyRMSE", r)
# cross-view consistency: the seven plants in the overlap of the two cameras of a row
S24 = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"])[["uid", "date", "plant"]].rename(columns={"uid": "view", "plant": "phys"})
CV = E24.rename(columns={"plant": "view"}).merge(S24, on=["view", "date"])
both = CV.groupby(["phys", "date"]).filter(lambda g: g.cam.nunique() == 2).sort_values("cam")
W = both.groupby(["phys", "date"]).agg(a=("L", "first"), b=("L", "last")).dropna(); d = (W.a-W.b).values
M("CrossPlants", both.phys.nunique(), "{:d}"); M("CrossN", len(W), "{:d}"); M("CrossAbs", float(np.abs(d).mean())); M("CrossRMS", float(np.sqrt((d**2).mean())))
M("CrossOne", float(np.sqrt((d**2).mean())/np.sqrt(2))); M("CrossMean", float(d.mean()))
# the measurement layer: the two components identified by the cameras that overlap (Section 2.2, reference interval)
def _anova(y, g):
    D = pd.DataFrame(dict(y=np.asarray(y, float), g=np.asarray(g))); G = D.groupby("g").y; ni = G.size(); mi = G.mean(); N = len(D); k = len(ni)
    msw = ((D.y-D.g.map(mi))**2).sum()/(N-k); msb = (ni*(mi-D.y.mean())**2).sum()/(k-1); n0 = (N-(ni**2).sum()/N)/(k-1)
    return max(0., (msb-msw)/n0), msw
def _crps(mu, sd, y):
    z = (np.asarray(y, float)-np.asarray(mu, float))/np.asarray(sd, float)
    return float((np.asarray(sd, float)*(z*(2*stats.norm.cdf(z)-1)+2*stats.norm.pdf(z)-1/np.sqrt(np.pi))).mean())
def _wis(lo, hi, y, a=0.10):
    lo, hi, y = map(lambda v: np.asarray(v, float), (lo, hi, y))
    return float(((hi-lo)+2/a*(lo-y)*(y < lo)+2/a*(y-hi)*(y > hi)).mean())
XV = pd.read_csv(DATA/"cross_view_2024.csv", parse_dates=["date"]); XV["d"] = XV.L1-XV.L2
_vb, _vw = _anova(XV.d.values, XV.plant.values); _sp2 = float(((XV.s1**2+XV.s2**2)/2).mean())
TAU_B = float(np.sqrt(_vb/2)); TAU_U = float(np.sqrt(max(0., _vw/2-_sp2))); TAU = float(np.hypot(TAU_B, TAU_U))
M("TauB", TAU_B); M("TauU", TAU_U); M("TauTotal", TAU)
M("CrossDiffSd", float(XV.d.std())); M("CrossDiffPersist", float(np.sqrt(_vb))); M("CrossDiffTrans", float(np.sqrt(_vw))); M("CrossOneView", float(np.sqrt(_vb/2+_vw/2)))
_ps = sorted(XV.plant.unique()); _loo = []
for _p in _ps:
    _V = XV[XV.plant != _p]; _b, _w = _anova(_V.d.values, _V.plant.values)
    _loo.append(float(np.hypot(np.sqrt(_b/2), np.sqrt(max(0., _w/2-float(((_V.s1**2+_V.s2**2)/2).mean()))))))
M("TauLooLow", min(_loo)); M("TauLooHigh", max(_loo))
_rng = np.random.default_rng(7); _bs = []
for _ in range(2000):
    _pick = _rng.choice(_ps, len(_ps)); _V = pd.concat([XV[XV.plant == q].assign(plant=f"{q}_{i}") for i, q in enumerate(_pick)])
    _b, _w = _anova(_V.d.values, _V.plant.values)
    _bs.append(float(np.hypot(np.sqrt(_b/2), np.sqrt(max(0., _w/2-float(((_V.s1**2+_V.s2**2)/2).mean()))))))
M("TauBootLow", float(np.percentile(_bs, 5))); M("TauBootHigh", float(np.percentile(_bs, 95)))
# Table 2 (reference intervals for the manual height), growth between images, and the proper scores
scores = []
for _y, _pre, _E in ((2024, "", E24), (2021, "Y", E21)):
    _F = pd.read_csv(DATA/f"ours_reference_{_y}.csv", parse_dates=["date"])
    _m = _E[["plant", "date", "manual"]].merge(_F[["plant", "date", "L_h_cm", "L_sd_cm", "L_q05_cm", "L_q95_cm", "L_r_sd_cm", "L_r05_cm", "L_r95_cm", "L_r10_cm", "L_r90_cm", "L_dh_cm", "L_dh05_cm", "L_dh95_cm", "L_dt"]], on=["plant", "date"])
    assert len(_m) == len(_E), (len(_m), len(_E))
    _y_ = _m.manual.values
    M(_pre+"RefCovFifty", 100*float(((_m.L_h_cm-0.6745*_m.L_r_sd_cm <= _y_) & (_y_ <= _m.L_h_cm+0.6745*_m.L_r_sd_cm)).mean()), "{:.0f}")
    M(_pre+"RefCovEighty", 100*float(((_m.L_r10_cm <= _y_) & (_y_ <= _m.L_r90_cm)).mean()), "{:.0f}")
    M(_pre+"RefCovNinety", 100*float(((_m.L_r05_cm <= _y_) & (_y_ <= _m.L_r95_cm)).mean()), "{:.0f}")
    M(_pre+"RefCovNinetyFive", 100*float(((_m.L_h_cm-1.96*_m.L_r_sd_cm <= _y_) & (_y_ <= _m.L_h_cm+1.96*_m.L_r_sd_cm)).mean()), "{:.0f}")
    M(_pre+"RefWidthNinety", float((_m.L_r95_cm-_m.L_r05_cm).mean()))
    M(_pre+"CrpsTip", _crps(_m.L_h_cm, _m.L_sd_cm, _y_), "{:.2f}"); M(_pre+"CrpsRef", _crps(_m.L_h_cm, _m.L_r_sd_cm, _y_), "{:.2f}")
    M(_pre+"WisTip", _wis(_m.L_q05_cm, _m.L_q95_cm, _y_), "{:.0f}"); M(_pre+"WisRef", _wis(_m.L_r05_cm, _m.L_r95_cm, _y_), "{:.0f}")
    scores += [dict(season=_y, interval="posterior interval for the tip in the frame", CRPS_cm=_crps(_m.L_h_cm, _m.L_sd_cm, _y_), interval_score_90_cm=_wis(_m.L_q05_cm, _m.L_q95_cm, _y_),
                    coverage_90=float(((_m.L_q05_cm <= _y_) & (_y_ <= _m.L_q95_cm)).mean()), width_90_cm=float((_m.L_q95_cm-_m.L_q05_cm).mean())),
               dict(season=_y, interval="reference interval for the manual height (Table 2)", CRPS_cm=_crps(_m.L_h_cm, _m.L_r_sd_cm, _y_), interval_score_90_cm=_wis(_m.L_r05_cm, _m.L_r95_cm, _y_),
                    coverage_90=float(((_m.L_r05_cm <= _y_) & (_y_ <= _m.L_r95_cm)).mean()), width_90_cm=float((_m.L_r95_cm-_m.L_r05_cm).mean()))]
    M(_pre+"RefEstimateShift", float((_m.L_h_cm-_E.set_index(["plant", "date"]).loc[list(zip(_m.plant, _m.date)), "L"].values).__abs__().max()), "{:.0e}")
    _G = _m.sort_values(["plant", "date"]).copy(); _G["dm"] = _G.groupby("plant").manual.diff(); _G["gap"] = _G.groupby("plant").date.diff().dt.days
    _G = _G[_G.L_dh_cm.notna() & _G.dm.notna() & (_G.gap == _G.L_dt)]
    M(_pre+"GrowthN", len(_G), "{:d}"); M(_pre+"GrowthBias", float((_G.L_dh_cm-_G.dm).mean()), "{:+.1f}")
    M(_pre+"GrowthRMSE", float(np.sqrt(((_G.L_dh_cm-_G.dm)**2).mean())))
    M(_pre+"GrowthCov", 100*float(((_G.L_dh05_cm) <= _G.dm).mul((_G.dm <= _G.L_dh95_cm)).mean()), "{:.0f}")
    if _y == 2024:
        for key, lab, a, b in PER:
            s = _m[(_m.date >= a) & (_m.date < b)]
            M(f"RefCovNinety{key.capitalize()}", 100*float(((s.L_r05_cm <= s.manual) & (s.manual <= s.L_r95_cm)).mean()), "{:.0f}")
pd.DataFrame(scores).to_csv(out("proper_scores.csv"), index=False, float_format="%.4f")
with open(out("table_coverage.tex"), "w") as f:
    f.write("Season & 80\\% interval & 90\\% interval & Width of the 90\\% interval \\\\\n\\midrule\n")
    f.write(f"2024 & {mac['RefCovEighty']}\\% & {mac['RefCovNinety']}\\% & {mac['RefWidthNinety']} cm \\\\\n")
    f.write(f"2021 & {mac['YRefCovEighty']}\\% & {mac['YRefCovNinety']}\\% & {mac['YRefWidthNinety']} cm \\\\\n")
# reference-variation layer: components from one season applied to the other, and leave-one-camera-out
def _comp(D):
    G = D.assign(e=D.L-D.manual).groupby("plant").e; ni = G.size(); mi = G.mean(); N = ni.sum(); k = len(ni)
    e = (D.L-D.manual); ms_w = ((e-D.plant.map(mi))**2).sum()/(N-k); ms_b = (ni*(mi-e.mean())**2).sum()/(k-1); n0 = (N-(ni**2).sum()/N)/(k-1)
    return np.sqrt(max(0., (ms_b-ms_w)/n0)), np.sqrt(max(0., ms_w-(D.sdL**2).mean()))
def _cov(D, extra, level=0.90):
    z = stats.norm.ppf(0.5+level/2); s_ = np.sqrt(D.sdL**2+extra**2)
    return 100*float((((D.L-z*s_) <= D.manual) & (D.manual <= (D.L+z*s_))).mean())
b21, w21 = _comp(E21); b24, w24 = _comp(E24)
M("CovRefTwentyFour", _cov(E24, np.hypot(b21, w21)), "{:.0f}"); M("CovRefTwentyOne", _cov(E21, np.hypot(b24, w24)), "{:.0f}")
loco = []
for D in (E24, E21):
    for cam in sorted(D.cam.unique()):
        bb, ww = _comp(D[D.cam != cam]); sub = D[D.cam == cam]; loco.append((len(sub), _cov(sub, np.hypot(bb, ww))))
M("CovRefLoco", float(np.average([c for _, c in loco], weights=[n for n, _ in loco])), "{:.0f}")
# the application over every daily image of 2024, scored on the same records (Discussion)
_ov = pd.read_csv(DATA/"overlap_daily_2024.csv")
_b, _w = _anova(_ov.d.values, _ov.plant.values); _dtau = float(np.hypot(np.sqrt(_b/2), np.sqrt(max(0., _w/2-_ov.sp2.mean()))))
M("DailyOverlapPairs", len(_ov), "{:d}"); M("DailyOverlapPlants", _ov.plant.nunique(), "{:d}"); M("DailyOverlapTau", _dtau)
if (DATA/"app_daily_2024.csv").exists():
    _H = pd.read_csv(DATA/"app_daily_2024.csv", parse_dates=["date"])
    _R = pd.read_csv(DATA/"validation_stakes_2024.csv", parse_dates=["date"])
    _v, _sd = [], []
    for _, r in _R.iterrows():
        h = _H[(_H.camera_id == r.cam) & (_H.date == r.date)]
        if len(h) == 0: _v.append(np.nan); _sd.append(np.nan); continue
        dd = (h.x_px-r.x_col).abs(); j = dd.idxmin()
        _v.append(float(h.loc[j, "height_cm"]) if dd[j] <= 45 else np.nan); _sd.append(float(h.loc[j, "height_sd_cm"]))
    _v, _sd = np.asarray(_v), np.asarray(_sd); _e = _v-_R.manual.values; _k = np.isfinite(_e)
    M("DailyImages", int(_H.filename.nunique()), "{:d}"); M("DailyN", int(_k.sum()), "{:d}")
    M("DailyBias", float(_e[_k].mean()), "{:+.1f}"); M("DailyRMSE", float(np.sqrt((_e[_k]**2).mean()))); M("DailyMAE", float(np.abs(_e[_k]).mean()))
    _kk = np.isfinite(_v) & np.isfinite(_sd); _zz = stats.norm.ppf(0.95)*np.sqrt(_sd[_kk]**2+_dtau**2)
    M("DailyOverlapCov", 100*float(((_v[_kk]-_zz <= _R.manual.values[_kk]) & (_R.manual.values[_kk] <= _v[_kk]+_zz)).mean()), "{:.0f}")
else: print("missing app_daily_2024.csv: DailyImages, DailyN, DailyBias, DailyRMSE, DailyMAE, DailyOverlapCov not written")

with open(out("numbers_pp.tex"), "w") as f:
    for k, v in mac.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(len(mac), "macros written to results/numbers_pp.tex; tables to results/tables_final.tex and results/table_coverage.tex")
