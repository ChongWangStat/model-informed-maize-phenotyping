"""Figure 3 (scatter.pdf): estimated against manual height for every record, 2024 (top) and 2021 (bottom), one panel per
method: the longitudinal AI, the single-image AI prediction, and the published pipelines given the images cumulatively
(SS-CNN open, KAT4IA filled), which show only the records they returned. Reads data/paper_records_<year>.csv; writes results/figures/scatter.pdf."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import DATA, FIGURES_OUT
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
COL = dict(L="#3273c4", S="#cc8400", SS="#c0392b", KAT="#2f9e77")
E24 = pd.read_csv(DATA/"paper_records_2024.csv", parse_dates=["date"]); E21 = pd.read_csv(DATA/"paper_records_2021.csv", parse_dates=["date"])
MK24 = {"early": ("o", "5–10 Jul"), "mid": ("^", "15–18 Jul"), "late": ("s", "23–28 Jul")}
def mk21(d): return {"2021-07-02": "o", "2021-07-11": "^", "2021-07-18": "s", "2021-07-30": "D", "2021-08-06": "v"}[str(pd.Timestamp(d).date())]
def day(d): d = pd.Timestamp(d); return f"{d.day} {d:%b}"
lo, hi = 0, 230
fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.0))
def panel(a, E, col, color, label, year, filled=False):
    s = E[E[col].notna()]; off = int((s[col] > hi).sum())             # records above the axis are counted, not shown
    face = (lambda c: c) if filled else (lambda c: "none")
    if year == 2024:
        for key, (m, lab) in MK24.items():
            q = s[s.period == key]; a.plot(q.manual, q[col], m, ms=3.6, mfc=face(color), mec=color, mew=0.9, label=lab, alpha=0.85 if filled else 1)
    else:
        for d in sorted(s.date.unique()):
            q = s[s.date == d]; a.plot(q.manual, q[col], mk21(d), ms=3.6, mfc=face(color), mec=color, mew=0.9, label=day(d), alpha=0.85 if filled else 1)
    return s, off
for row, (E, year) in enumerate([(E24, 2024), (E21, 2021)]):
    for a, (col, label) in zip(axs[row], [("L", "Longitudinal AI (proposed)"), ("S", "Single-image AI prediction"), ("SS", "SS-CNN, cumulative")]):
        a.plot([lo, hi], [lo, hi], color="0.6", lw=0.8, ls=":")
        s, off = panel(a, E, col, COL[col], label, year); e = (s[col]-s.manual).values
        a.text(0.03, 0.97, f"{label}\n{len(s)} of {len(E)} records\nbias {e.mean():+.1f}, RMSE {np.sqrt((e**2).mean()):.1f} cm", transform=a.transAxes, va="top", fontsize=7.5)
        if off: a.text(0.97, 0.64, f"{off} records above {hi} cm\nnot shown", transform=a.transAxes, va="center", ha="right", fontsize=7.5, color=COL[col])
        a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal"); a.set_xticks([0, 50, 100, 150, 200]); a.set_yticks([0, 50, 100, 150, 200])
        a.grid(color="0.93", lw=0.5)
    a = axs[row, 2]; s, off = panel(a, E, "KAT", COL["KAT"], "", year, filled=True)
    if len(s):
        e = (s.KAT-s.manual).values
        a.text(0.97, 0.03, f"KAT4IA, cumulative (filled): {len(s)} of {len(E)}\nbias {e.mean():+.1f}, RMSE {np.sqrt((e**2).mean()):.1f} cm", transform=a.transAxes, va="bottom", ha="right", fontsize=7.5, color=COL["KAT"])
    axs[row, 0].set_ylabel(f"{year}: estimate, cm")
for a in axs[1]: a.set_xlabel("manual height, cm")
h, l = axs[0, 0].get_legend_handles_labels(); h2, l2 = axs[1, 0].get_legend_handles_labels()
leg1 = fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.22, -0.005), ncol=3, fontsize=7.5, frameon=False, title="2024 periods", title_fontsize=7.5, columnspacing=0.9, handletextpad=0.3)
leg2 = fig.legend(h2, l2, loc="lower center", bbox_to_anchor=(0.70, -0.005), ncol=5, fontsize=7.5, frameon=False, title="2021 dates", title_fontsize=7.5, columnspacing=0.9, handletextpad=0.3)
for lg in (leg1, leg2):
    for hh in lg.legend_handles: hh.set_markeredgecolor("0.3")
fig.tight_layout(rect=(0, 0.07, 1, 1)); FIGURES_OUT.mkdir(parents=True, exist_ok=True); fig.savefig(FIGURES_OUT/"scatter.pdf"); print("results/figures/scatter.pdf")
