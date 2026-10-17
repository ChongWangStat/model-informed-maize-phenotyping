"""Figure 2 (schematic.pdf): the proposed framework for one image. Drawn from code, no data; writes results/figures/schematic.pdf."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from paths import FIGURES_OUT
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "stix", "text.color": "#333333"})
EDGE = "#333333"
fig = plt.figure(figsize=(6.6, 4.0)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 6.6); ax.set_ylim(0, 4.0); ax.axis("off")
def box(x0, y0, x1, y1, fc, title=None, body=None, r=0.09, BY=0.08):
    ax.add_patch(FancyBboxPatch((x0, y0), x1-x0, y1-y0, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=EDGE, lw=1))
    if title and body is None: ax.text((x0+x1)/2, (y0+y1)/2, title, ha="center", va="center", fontsize=13, fontweight="bold")
    elif title:
        ax.text((x0+x1)/2, y1-0.08, title, ha="center", va="top", fontsize=13, fontweight="bold")
        ax.text((x0+x1)/2, (y0+y1)/2-BY, body, ha="center", va="center", fontsize=12, linespacing=1.25)
def line(pts, head=True, ls="-"):
    for k, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        last = k == len(pts)-2
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>" if (head and last) else "-", mutation_scale=12, lw=1, color=EDGE, linestyle=ls, shrinkA=0, shrinkB=0))
box(2.38, 2.03, 6.5, 3.88, "#f6f6f6", r=0.12)
ax.text(2.54, 3.78, "Image $t$", ha="left", va="top", fontsize=13, fontweight="bold")
box(0.25, 0.95, 2.25, 1.85, "#e8eef7", "Prior", "height, growth rate,\nposition")
box(2.6, 2.95, 4.25, 3.45, "#f7f1e3", "Plant detector")
box(2.6, 2.25, 4.25, 2.75, "#f7f1e3", "Plant segmenter")
box(4.65, 2.25, 6.3, 3.45, "#eaf5ea", "Likelihood", "height\nmeasurements")
box(4.65, 0.95, 6.3, 1.85, "#e8eef7", "Posterior", "height, growth rate,\nposition")
line([(0.85, 1.85), (0.85, 3.2), (2.6, 3.2)])
line([(1.45, 1.85), (1.45, 2.5), (2.6, 2.5)])
line([(4.25, 3.2), (4.65, 3.2)]); line([(4.25, 2.5), (4.65, 2.5)])
line([(5.475, 2.25), (5.475, 1.85)])
line([(2.25, 1.4), (4.65, 1.4)])
line([(5.475, 0.95), (5.475, 0.38), (1.25, 0.38), (1.25, 0.95)], ls="--")
ax.text(3.3625, 0.45, "prior for image $t+1$", ha="center", va="bottom", fontsize=11.5)
FIGURES_OUT.mkdir(parents=True, exist_ok=True); fig.savefig(FIGURES_OUT/"schematic.pdf"); print("results/figures/schematic.pdf")
