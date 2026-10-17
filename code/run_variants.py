"""The model versions compared in Section 2.2 ("How the model was developed"), from the photographs, one code path per row of
data/model_variants.md. The first row is the first version of the model (single prompt from the prediction, half-normal
ground, square-root-gap innovation, kernel pan); the frozen model of the article is
"v9 + ground + gap-growth + both prompts" (run_final.py).
Needs the photographs, the plant-pixel masks (plant_masks.py) and the segmenter weights. The segmenter's image embeddings
are computed once per image and shared by all versions.
Writes results/variants/<tag>_<year>.csv (every record, columns L_* as in ours_final) and results/model_variants.md
(compared with data/model_variants.md).   Usage: python run_variants.py [2024,2021] [tag,tag,...]
"python run_variants.py check" needs no photographs: it rebuilds the table from the released per-record files
data/variants/<tag>_<year>.csv and compares it with data/model_variants.md."""
import sys, importlib, numpy as np, pandas as pd
from paths import DATA, RESULTS, out

N9 = 20000
v5, v8, v9 = "final_filter_v5", "final_filter_v8", "final_filter_v9"
VARIANTS = [   # (row label, tag, module, options)
    ("v6 (paper: kernel-mode pan)", "v6", v5, dict()),
    ("v6 + registration pan", "v6_regpan", v8, dict(pan_prior=True)),
    ("v9 tracking rewrite", "v9", v9, dict(N=N9)),
    ("v9 + gap-growth", "v9_glin", v9, dict(N=N9, g_lin=True)),
    ("v9 + gap-growth + both prompts", "v9_glin_both", v9, dict(N=N9, g_lin=True, prompt="both")),
    ("v9 + gap-growth + min prompt", "v9_glin_min", v9, dict(N=N9, g_lin=True, prompt="min")),
    ("v9 + ground", "v9_hid", v9, dict(N=N9, p_hid=0.3)),
    ("v9 + ground + gap-growth", "v9_hid_glin", v9, dict(N=N9, p_hid=0.3, g_lin=True)),
    ("v9 + ground + gap-growth + min prompt", "v9_hid_glin_min", v9, dict(N=N9, p_hid=0.3, g_lin=True, prompt="min")),
    ("v9 + ground + gap-growth + both prompts", "v9_hid_glin_both", v9, dict(N=N9, p_hid=0.3, g_lin=True, prompt="both")),
    ("v9 + gap-growth + box prompt", "v9_glin_box", v9, dict(N=N9, g_lin=True, prompt="box")),
    ("v9 + ground + gap-growth + box prompt", "v9_hid_glin_box", v9, dict(N=N9, p_hid=0.3, g_lin=True, prompt="box")),
    ("v9 + gap-growth + box-updated prompt", "v9_glin_post", v9, dict(N=N9, g_lin=True, prompt="post")),
    ("v9 + ground + gap-growth + box-updated prompt", "v9_hid_glin_post", v9, dict(N=N9, p_hid=0.3, g_lin=True, prompt="post"))]


def st(v, m):
    e = np.asarray(v, float)-np.asarray(m, float); k = np.isfinite(e)
    return (int(k.sum()), e[k].mean(), np.sqrt((e[k]**2).mean()), np.abs(e[k]).mean()) if k.any() else (0, np.nan, np.nan, np.nan)
def trip(n, b, r, a): return f"{b:+.1f} / {r:.1f} / {a:.1f}" if n > 1 else (f"{b:+.1f}" if n == 1 else "--")
def pub(v, m): n, b, r, a = st(v, m); return f"found {n}" if n == 0 else f"found {n}: {trip(n, b, r, a)}"
def groups(F, year):
    if year == 2024:
        per = pd.cut(F.date, [pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-12"), pd.Timestamp("2024-07-20"), pd.Timestamp("2024-08-01")], labels=["early", "mid", "late"]).astype(str)
        g = [(p, F[per == p]) for p in ["early", "mid", "late"]]
    else: g = [(f"{pd.Timestamp(d).day} {pd.Timestamp(d):%b}", F[F.date == d]) for d in sorted(F.date.unique()) if pd.Timestamp(d) <= pd.Timestamp("2021-07-30")]
    return g+[("all", F), ("final", F.sort_values("date").groupby("plant").tail(1))]


def table(files):
    """data/model_variants.md: every version, the flat-prior ablation and the cumulative baselines, bias / RMSE / MAE (cm)"""
    lines = []
    O = {y: pd.read_csv(DATA/f"ours_final_{y}.csv", parse_dates=["date"]) for y in (2024, 2021)}
    B = {2024: pd.read_csv(DATA/"causal_stakes_2024.csv", parse_dates=["date"]), 2021: pd.read_csv(DATA/"causal_baselines_2021.csv", parse_dates=["date"])}
    for year in (2024, 2021):
        hdr = [k for k, _ in groups(O[year], year)]
        lines += [f"### {year} — bias / RMSE / MAE (cm)", "", "| model | "+" | ".join(hdr)+" |", "|---|"+"---|"*len(hdr)]
        for label, tag, _, _ in VARIANTS:
            f = files.get((tag, year))
            if f is None or not f.exists(): lines.append(f"| {label} | (not run) |"); continue
            F = pd.read_csv(f, parse_dates=["date"]); miss = int(F.L_h_cm.isna().sum())
            lines.append(f"| {label}{' (missing '+str(miss)+')' if miss else ''} | "+" | ".join(trip(*st(s.L_h_cm, s.manual)) for _, s in groups(F, year))+" |")
        lines.append("| **picture alone** | "+" | ".join(trip(*st(s.P_h_cm, s.manual)) for _, s in groups(O[year], year))+" |")
        Bf = B[year].rename(columns={"KAT4IA_cm": "KAT", "SS-CNN_cm": "SS"})
        lines.append("| KAT4IA, cumulative | "+" | ".join(pub(s.KAT, s.manual) for _, s in groups(Bf, year))+" |")
        lines.append("| SS-CNN, cumulative | "+" | ".join(pub(s.SS, s.manual) for _, s in groups(Bf, year))+" |")
        lines += ["", ""] if year == 2024 else []
    return "\n".join(lines)+"\n"


def check():
    """model_variants.md rebuilt from the released per-record files data/variants/<tag>_<year>.csv, against data/model_variants.md"""
    md = table({(t, y): DATA/"variants"/f"{t}_{y}.csv" for _, t, _, _ in VARIANTS for y in (2024, 2021)})
    same = md.split() == open(DATA/"model_variants.md").read().split()
    print("model_variants.md from data/variants/ identical to data/model_variants.md:", same); return same


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]: sys.exit(0 if check() else 1)
    from final_filter_v5 import Data2024, Data2021, to_frame
    years = [int(y) for y in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2024, 2021]
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    (RESULTS/"variants").mkdir(parents=True, exist_ok=True)
    for year in years:
        D = Data2024() if year == 2024 else Data2021()
        for label, tag, mod, opt in VARIANTS:
            if only and tag not in only: continue
            if (RESULTS/"variants"/f"{tag}_{year}.csv").exists(): print(f"{year} {label}: done already", flush=True); continue
            L = importlib.import_module(mod).run(D, g0=(4.0/D.scale, 2.0/D.scale), maskdir=None, verbose=False, **opt)
            F = to_frame({k: {kk: vv for kk, vv in v.items() if kk != "track"} for k, v in L.items()}, D, "L_")
            F.to_csv(RESULTS/"variants"/f"{tag}_{year}.csv", index=False)
            n, b, r, a = st(F.L_h_cm, F.manual); print(f"{year} {label}: {n} records, {b:+.1f} / {r:.1f} / {a:.1f}", flush=True)
    files = {(tag, y): RESULTS/"variants"/f"{tag}_{y}.csv" for _, tag, _, _ in VARIANTS for y in (2024, 2021)}
    md = table(files); open(out("model_variants.md"), "w").write(md)
    ref = open(DATA/"model_variants.md").read()
    print("results/model_variants.md identical to data/model_variants.md:", md.split() == ref.split())
