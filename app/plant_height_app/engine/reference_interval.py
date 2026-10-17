"""The reference interval: the posterior of the tip in the image, widened by the difference between that tip and the
height a field crew writes down.

The model's own interval, `height_90_*`, is the posterior of the tip position in the frame. Validated against manual
heights it under-covers (90 % nominal; 63 % in the study's 2024 season, 77 % in 2021), because the manual height differs
from the tip in the frame by an amount the images cannot see. Writing e_it for that difference,

    e_it = b_i + u_it,      b_i ~ N(0, tau_view^2),   u_it ~ N(0, tau_image^2),

b_i is persistent for a plant seen by one camera (leaf architecture, which leaf the crew reads, where the plant is judged
to start) and u_it changes from image to image. In the manuscript both components are identified without any manual
height: two cameras of the study see the same plants from opposite ends of their row, and the disagreement between their
independent estimates of one plant on one day carries 2 tau_image^2 of image-level variance and, across days, 2 tau_view^2
of persistent variance, beyond what the two posteriors already claim. A one-way random-effects decomposition of those
differences (7 plants, 42 plant-dates) gives tau_view = 9.69 cm and tau_image = 4.00 cm, 10.5 cm together. The reference
interval is the particle cloud convolved with N(0, tau_view^2 + tau_image^2) (`model._conv`), reported as
`reference_90_*` and `reference_80_*`; the point estimate is untouched. So calibrated, the 90 % interval covers 90 % of
the manual heights in 2024 and, inheriting the same two numbers, 90 % in 2021, a season with no overlapping cameras.

`calibrate_from_overlap` repeats that identification on your own data when two cameras see the same plants; pass the
result to the engine as `tau_view_cm` / `tau_image_cm`. `calibrate_from_manual` is the alternative when you have manual
heights instead: it is tied to the crew and the season that produced them, which the overlap calibration is not."""
from __future__ import annotations
import numpy as np, pandas as pd

def _components(diff: np.ndarray, group: np.ndarray, claimed_var: float, shared: bool) -> tuple[float, float]:
    """one-way random-effects decomposition of `diff` grouped by `group`, minus the variance the posteriors already claim.
    shared=True: diff is the difference of two independent estimates of the same plant, so each component is halved."""
    D = pd.DataFrame(dict(d=diff, g=group)); G = D.groupby("g").d; ni = G.size(); mi = G.mean(); N = len(D); k = len(ni)
    if k < 2 or N <= k: raise ValueError("need several plants with several records each")
    ms_w = ((D.d-D.g.map(mi))**2).sum()/(N-k); ms_b = (ni*(mi-D.d.mean())**2).sum()/(k-1); n0 = (N-(ni**2).sum()/N)/(k-1)
    f = 2.0 if shared else 1.0
    return float(np.sqrt(max(0.0, (ms_b-ms_w)/n0)/f)), float(np.sqrt(max(0.0, ms_w/f-claimed_var)))

def calibrate_from_overlap(view1: pd.DataFrame, view2: pd.DataFrame, plant_col="plant", height_col="height_cm", sd_col="height_sd_cm", date_col="date") -> dict:
    """(tau_view_cm, tau_image_cm) from two cameras' estimates of the same plants. `view1` and `view2` carry one row per plant
    and date, with a shared plant identifier in `plant_col`; rows are matched on plant and date. No manual height is used."""
    W = view1.merge(view2, on=[plant_col, date_col], suffixes=("_1", "_2"))
    if not len(W): raise ValueError("no plant-dates in common between the two views")
    tv, ti = _components((W[height_col+"_1"]-W[height_col+"_2"]).values, W[plant_col].values, float(((W[sd_col+"_1"]**2+W[sd_col+"_2"]**2)/2).mean()), shared=True)
    return dict(tau_view_cm=tv, tau_image_cm=ti, n_plants=int(W[plant_col].nunique()), n_plant_dates=int(len(W)), source="calibrated on the supplied overlapping views")

def calibrate_from_manual(estimates: pd.DataFrame, manual_col="manual", height_col="height_cm", sd_col="height_sd_cm", plant_col="plant_id") -> dict:
    """(tau_view_cm, tau_image_cm) from records that carry a manual height; the alternative when no camera overlap exists."""
    D = estimates.dropna(subset=[manual_col, height_col])
    tv, ti = _components((D[height_col]-D[manual_col]).values, D[plant_col].values, float((D[sd_col]**2).mean()), shared=False)
    return dict(tau_view_cm=tv, tau_image_cm=ti, n_records=int(len(D)), n_plants=int(D[plant_col].nunique()), source="calibrated on the supplied manual heights")
