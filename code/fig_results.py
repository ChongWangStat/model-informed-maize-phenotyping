"""Figure 4 (trajectories.pdf): posterior height trajectories of the recorded plants of one 2024 camera (the proposed model),
with the single-image AI prediction, SS-CNN given the images cumulatively where it returned a height (KAT4IA returned none
on this camera), and the manual heights. Reads data/paper_records_2024.csv; writes results/figures/trajectories.pdf.   Usage: python fig_results.py [camera]"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from paths import DATA, FIGURES_OUT
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = dict(L="#3273c4", S="#cc8400", SS="#c0392b", KAT="#2f9e77")
E = pd.read_csv(DATA/"paper_records_2024.csv", parse_dates=["date"])
cam = sys.argv[1] if len(sys.argv) > 1 else "C-W-0015-R.23-M1619-5_M1619-8"
G = E[E.cam == cam].sort_values("date"); plants = sorted(G.plant.unique(), key=lambda s: int(s.split("_p")[1]))
fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.3), sharex=True, sharey=True)
for a, u in zip(axs.ravel(), plants):
    g = G[G.plant == u]; d = g.date
    a.fill_between(d, g.lo90, g.hi90, color=COL["L"], alpha=0.18, lw=0, label="90% posterior interval")
    a.plot(d, g.L, "-o", color=COL["L"], ms=3.5, lw=1.3, label="posterior mean (longitudinal AI)")
    a.plot(d, g.S, "^", color=COL["S"], ms=4.5, mfc="none", mew=1.2, label="single-image AI prediction")
    a.plot(d, g.SS, "s", color=COL["SS"], ms=4, mfc="none", mew=1.1, label="SS-CNN, cumulative")
    a.plot(d, g.manual, "o", color="black", ms=4.2, label="manual height")
    a.set_title(f"plant {int(u.split('_p')[1])}", fontsize=9); a.grid(color="0.92", lw=0.6)
for a in axs.ravel()[len(plants):]: a.axis("off")
for a in axs[1]: a.tick_params(axis="x", rotation=40, labelsize=8)
for a in axs[:, 0]: a.set_ylabel("height, cm")
axs[1, 0].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{mdates.num2date(x).day} {mdates.num2date(x):%b}")); axs[1, 0].xaxis.set_major_locator(mdates.DayLocator(bymonthday=[5, 15, 25]))
h, l = axs[0, 0].get_legend_handles_labels()
axs.ravel()[-1].legend(h, l, loc="center", fontsize=8, frameon=False) if len(plants) < 8 else fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
fig.tight_layout(); FIGURES_OUT.mkdir(parents=True, exist_ok=True); fig.savefig(FIGURES_OUT/"trajectories.pdf")
print("ok", cam, len(G), "records", len(plants), "plants")
