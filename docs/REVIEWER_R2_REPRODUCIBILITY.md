# Reviewer R2 numerical reproduction checks (November 16, 2026)

These checks use the `data/` files already released with the October 17 reproduction package. They do not replace or revise the principal model, tables, or original dataset.

Run from the repository root:

```bash
python code/reviewer_r2_numeric_checks.py
```

Results are written into `results/reviewer_r2_numeric_checks/`, including `checks.json` and `variant_selection_2021_to_2024.csv`. The `results/` directory is ignored by Git. The script was executed against the October 17 archive using NumPy and pandas (with the existing repository's SciPy-dependent model import).

## Precisely what was reproduced

- **Reviewer 1 Major 3:** 14 archived variants, 2021-only selection and retrospective 2024 assessment. The 2021-selected box-updated prompt (`v9_hid_glin_post`) had 2024 bias -6.325 cm and RMSE 12.571 cm, while the originally reported pooled-prompt model was **not** independently selected.
- **Reviewer 1 Minor 5:** 4,000-resample bootstrap clusters observations from each **physical plant** across dates and overlapping cameras. 2024 RMSE difference -18.623 cm and 90% CI [-21.802, -14.997] cm.
- **Reviewer 1 Major 2 / Reviewer 2 Comment 3:** the 36-pass tallest-box-top detector readout reproduces 2024 bias/RMSE -9.615/18.251 cm and 2021 +0.091/12.398 cm. Removing the segmentation candidate likelihood in the archived filter reproduces 2024 -17.664/22.278 and 2021 -2.901/14.454 cm. The original 14 variant files also provide the different prompt choices.
- **Reviewer 2 Comment 4:** the seven-plant two-camera measurement layer has persistent SD 9.690 cm and per-date SD 4.002 cm; the grouped-bootstrap 90% interval for the total additional SD is [4.545, 14.248] cm.
- **Calibration:** 90% manual-height interval coverage is 90.09% in 2024 and 90.16% in 2021, with mean widths 41.83 and 43.45 cm.

## Limitations of the archived snapshot

The output of these checks must not be represented as the same as *full photograph-based reproduction* of the new R2 analyses. The repository does **not** presently include the full per-record and script outputs for:

1. Table 2's no-plant-pixel-classifier re-segmentation;
2. Supplementary S3's exact sensitivity reruns where changed priors and likelihoods may alter SAM prompts;
3. Supplementary S4's deliberate wrong-mask and missed-date re-prompting experiments;
4. Supplementary S5's four-frequency image-processing runs; or
5. image-stage timing on the reported hardware.

The original archive's `replay_<year>.npz` files are from the final model's **manual-date** image processing. A parameter or date perturbation may change track IDs or prompt locations; reusing those cached segmentation measurements then estimates a conditional sensitivity, not the published complete-image sensitivity. Do not report such conditional reruns as exact reproductions of S3/S4.

All these R2 results are **already reported** in the manuscript. No new field experiment is demanded by the reviewers. This branch adds verifiable numerical checks but does not claim the missing full image-processing materials have been deposited. The raw field photographs are subject to the existing data-use restrictions.
