# Reproduction package

*Model-informed AI image analysis: a Bayesian framework for longitudinal maize phenotyping*
(Methods Article submitted to Plant Phenomics, special issue VSI: PMBDA2025)

The package contains the code, per-record estimates of every method and model version, manual heights with their
stake-based assignment to plants, numeric image-analysis inputs, archived outputs for the revision analyses, the ported
implementations of KAT4IA and SS-CNN, and the application. The principal estimates, numerical results and Figures 2–4
can be reproduced without the original photographs; regenerating Figure 1 and rerunning the photograph-dependent
image-processing stages require the original photographs. No author or affiliation of the article is named in the package.

## 1. Check the article without the photographs (a few minutes)

Python 3.11-3.13 with `numpy pandas scipy pillow matplotlib` is enough.

    cd code
    python verify.py

`verify.py` runs the steps below and compares every output with the released file in `data/` and with the article:

| step | script | what is checked | result |
|---|---|---|---|
| the proposed model, replayed from the recorded image-derived numbers | `run_replay.py` | every posterior (mean, 80 % and 90 % limits, sd, growth rate) of the 232 records of 2024 and the 61 of 2021 against `data/ours_final_<year>.csv` | identical (largest difference 3e-14 cm) |
| reference intervals and growth between images (Section 2.2, Table 2) | `run_reference.py` | against `data/ours_reference_<year>.csv` | identical (3e-14 cm) |
| stake-based assignment of the 2024 manual heights | `rebuild_records.py` | against `data/validation_stakes_2024.csv` | identical |
| the seven plants two cameras see | `cross_view.py` | against `data/cross_view_2024.csv` | identical |
| the model-version table (Section 2.2, "How the model was developed") | `run_variants.py check` | `data/model_variants.md` rebuilt from the per-record files of all 14 versions in `data/variants/`, both years | identical |
| Tables 1-3 and every number in the text | `make_paper.py` | against the article: `data/manuscript_tables.tex`, and the 117 numbers of `data/manuscript_numbers.csv` (each with the sentence it appears in) | identical; 113 of 117. The other four (`DailyImages`, `DailyN`, `DailyBias`, `DailyOverlapCov`) come from the application's run over every daily image, a run over the photographs (Section 2) |
| Figures 2-4 | `fig_schematic.py`, `fig_scatter.py`, `fig_results.py` | drawn into `results/figures/`, against the submitted figures in `figures/` | identical* |

\*With matplotlib 3.10.9 the drawing operations of the regenerated PDFs agree with the submitted ones to within 1e-4 pt;
only the glyph outlines of the embedded font differ with the installed version of Liberation Sans.

`make_paper.py` writes `results/tables_final.tex` (Tables 1 and 3), `results/table_coverage.tex` (Table 2),
`results/numbers_pp.tex` (one macro per number; the macro names are those of `data/manuscript_numbers.csv`),
`results/proper_scores.csv` (CRPS and interval score of both intervals, "reported in the reproduction package" in
Section 2.6) and `results/paper_records_<year>.csv` (every method on every record, as in `data/`). The paired bootstrap of
Sections 3.2-3.3 is in `make_paper.py` (function `boot`: 4,000 resamples of the plants, with replacement, seed 20260930,
5th and 95th percentiles).

## 2. Run from the photographs

The photographs cannot be redistributed; they are available from the authors for research use under a data-use agreement.
Point the scripts at them with two environment variables (see `code/paths.py`):

    MAIZE_PHOTOS_2024   folder with the 2024 daily images, in any sub-folders (file names as in data/validation_stakes_2024.csv)
    MAIZE_PHOTOS_2021   folder with the 2021 images, named <camera>_<YYYY-MM-DD>.JPG (as in data/records_2021.csv)

Additional packages: `torch torchvision ultralytics==8.4.100 segment-anything h5py`, and for the two published pipelines
`keras scikit-image` (Keras 3 with the PyTorch or TensorFlow backend). The pose detector is in `app/models/`; the segmenter
(Segment Anything ViT-B, Meta AI) and the plant-pixel classifier (KAT4IA `PlantMod2.hdf5`) are downloaded on first use and
checked against their SHA-256, and so is the SS-CNN classifier (`SS_CNN.hdf5`) for the published pipelines.
Every script writes to `results/` (intermediate files to `work/`) and compares its output with the released file in `data/`.
The last column says what the comparison gave when the step was re-run from the photographs on a CPU-only machine
(PyTorch 2.x, Keras 3) before release.

| step | command | output, and check against `data/` |
|---|---|---|
| plant-pixel masks | `python plant_masks.py` | `work/kat4ia_masks_<year>/` |
| the proposed model (Section 2) | `python run_final.py` | `results/ours_final_<year>.csv`: identical to `data/` (3e-14 cm) |
| the replay inputs | `python run_record.py` | `results/replay_<year>.npz`: segmentation candidates and frame registration identical to `data/` |
| pose proposals, 36 augmented passes | `python predictive_cloud.py` | `results/proposals_<year>.csv`: equal to `data/` to within 0.002 px (floating-point differences between PyTorch builds) |
| single-image AI prediction | `python single_image_ai.py` | `results/single_image_ai_<year>.csv`: equal to `data/` to within 1e-4 cm |
| flat-prior ablation (Section 2.2, "How the model was developed") | `python picture_alone.py` | `results/picture_alone_<year>.csv`, column `P_h_cm` of `data/ours_final_<year>.csv` |
| model versions (Section 2.2, "How the model was developed") | `python run_variants.py` | `results/variants/<tag>_<year>.csv`, `results/model_variants.md`: identical to `data/variants/` and `data/model_variants.md` (every version, both years) |
| the application over every 2024 daily image (Discussion) | `python run_app_daily.py`, then `python overlap_daily.py` | `results/app_daily_2024.csv` (one row per tracked plant and image; the daily-run numbers of the Discussion are computed from it by `make_paper.py` once it is copied to `data/`), `results/overlap_daily_2024.csv` against `data/` |
| KAT4IA and SS-CNN, cumulative and as published (Sections 2.5 and 3.1) | `python plant_masks.py 2024 all`, `python run_baselines.py`, `python run_baselines_2021.py`, `python causal_baselines.py prep 2024`, `python causal_baselines.py run 2024` (and the same with `2021`), `python aspub_records.py` | `results/causal_stakes_2024.csv`, `results/causal_baselines_2021.csv`, `results/aspub_<year>.csv` against `data/` (the released files are the outputs of these scripts; not re-run before release) |
| Figure 1 | `python fig_example.py` (after `predictive_cloud.py` and `run_final.py`) | `results/figures/example_image.pdf` |
| the application against the article | `python app/plant_height_app/tests/test_equivalence_paper.py` | heights and reference intervals of the 232 records of 2024 identical to the article |

The model scripts read the released proposals in `data/`, so a run from the photographs reproduces the article's estimates
exactly; `predictive_cloud.py` shows how those proposals were produced.

## 3. What is in the package

    code/   paths.py                    where everything is (inputs, outputs, photographs, weights)
            final_filter*.py            the model: final_filter_v9.run with run_final.FINAL is the model of the article;
                                        v5 and v8 hold the shared likelihood terms and the earlier versions; v10 adds the
                                        reference layer (Table 2); likelihoods.py the channels of the earliest version
            run_final.py, run_record.py, run_replay.py, run_reference.py, run_variants.py, picture_alone.py, frame_shift.py
            predictive_cloud.py, plant_masks.py, single_image_ai.py
            kat4ia_seg.py, kat4ia_height.py, sscnn_sep.py, load_models.py      the two published pipelines, ported from R
            run_baselines.py, run_baselines_2021.py, causal_baselines.py, aspub_records.py
            rebuild_records.py, cross_view.py, overlap_daily.py, run_app_daily.py
            make_paper.py, verify.py, fig_*.py
            coverage_study.py, coverage_overlap.py, eval_uncert.py           further analyses of the intervals
    data/   see below
    app/    the application (version 2.2.0): the same model behind a command line and a browser interface
    figures/  the four figures of the article as submitted (the scripts draw into results/figures/)

Data (one row per manual-height record unless stated):

| file | content |
|---|---|
| `validation_stakes_2024.csv` | the 232 manual heights of 2024 with the plant each belongs to (stake-based), the camera, the recorded stem column `x_col`, the image; `uid` = one plant seen by one camera |
| `manual_height_2024.csv` | every manual height of the four 2024 rows (input of `rebuild_records.py`) |
| `records_2021.csv` | the 61 manual heights of 2021 with camera, recorded stem column and image |
| `proposals_<year>.csv` | every pose proposal of every image (36 augmented passes): root, box top, confidence |
| `replay_<year>.npz` | per image the frame registration against the camera's first frame; per tracked plant and image the topmost rows of the segmentation candidates |
| `ours_final_<year>.csv` | the proposed model (columns `L_*`, pixels and `_cm`) and the flat-prior ablation (`P_h_cm`) |
| `ours_reference_<year>.csv` | the same with the reference interval for the manual height (`L_r*`) and the growth between images (`L_dh*`) |
| `single_image_ai_<year>.csv` | the single-image AI prediction |
| `causal_stakes_2024.csv`, `causal_baselines_2021.csv`, `causal_stage_info_<year>.csv` | KAT4IA and SS-CNN given the images cumulatively, and their stage decisions |
| `aspub_<year>.csv` | KAT4IA and SS-CNN run as published, once over the finished season |
| `paper_records_<year>.csv` | every method on every record (written by `make_paper.py`; read by the figure scripts) |
| `variants/<tag>_<year>.csv`, `ours_v6_<year>.csv` | every record under each of the 14 model versions of `model_variants.md` (`v6` = the first version of the model, also as `ours_v6_<year>.csv`) |
| `model_variants.md` | bias / RMSE / MAE of every model version, by period and date |
| `cross_view_2024.csv`, `overlap_daily_2024.csv` | the two-view comparisons that identify the reference interval |
| `detections_<year>.csv`, `per_camera_final.csv` | every plant the flat-prior ablation found; per-camera errors |
| `manuscript_numbers.csv`, `manuscript_tables.tex` | the numbers and tables as printed in the article, for `verify.py` |

## 4. Analyses added in the revision (`revision/`)

The original reported model and its estimates are unchanged. The scripts below produced the reviewer-requested results in the article, the supplement and
the response to the reviewers; their outputs are in `revision/out/`. Run them from `revision/` (`cd revision; python <script>`).

| script | needs photographs | what it gives | output |
|---|---|---|---|
| `rev_numbers.py` | no | bootstrap of the RMSE difference over physical plants (Sections 2.6, 3.2); the configurations that pass the two-season RMSE screen (seven of fourteen), their absolute bias averaged over the two seasons and the one chosen, and the same rule applied to one season and tested on the other (Section 2.2); Table 2 rows from the released per-record files; the model without the segmentation channel (replay with no candidates) | `rev_numbers.json`, `nosam_prior_<year>.csv` |
| `rev_numbers2.py` | no | records with no segmentation candidate (K = 0), first sightings, posterior growth rate by period and date, effective sample size before resampling, bootstrap over cameras | `rev_numbers2.json` |
| `rev_numbers3.py` | no | Table 2, test-time augmentation alone: the tallest box top above the observed root, one image | `rev_numbers3.json`, `boxes_only_<year>.csv` |
| `rev_filter.py`, then `collect_live.py` | yes | the released model run again with one thing changed: no plant-pixel classifier (Table 2), Equation 3 variants and the constants one at a time (Supplementary Table S1), a wrong segmentation candidate or an omitted image-date (Supplementary Table S2) | `live/<tag>_<year>.csv`, `live_summary.json` |
| `daily_prepare.py`, `daily_run.py`, `daily_score.py` | yes | the application's model on the 2024 images at four observation frequencies (Discussion, Supplementary Table S3) | `daily/<frequency>_<camera>.csv`, `daily/scored_<frequency>.csv`, `daily_cadence.json` |
| `bench.py <threads>` | yes | runtime by stage (Section 2.7) | `bench_<n>threads.json` |

Table numbers in sections 1 to 3 of this file and in the messages of the scripts are those of the submitted version: its
Tables 2 and 3 are Tables 3 and 4 of the revised article, whose new Table 2 comes from the scripts above.

`rev_filter.py` loads `code/final_filter_v9.py` from its source and adds three switches that are off by default, so its
run named `base` is the released model (bias and RMSE identical to two decimals on the machine of the revision; 217 of the
232 records of 2024 identical, the others within 0.23 cm, from floating-point differences of the segmenter between machines).
The paired bootstrap in `code/make_paper.py` now resamples physical plants (a plant seen by two cameras is drawn with its
records from both views).

## 5. Licences

The pose detector was trained by the authors on 2021 images of this camera system (AGPL-3.0 through Ultralytics).
Segment Anything ViT-B is Meta AI's (Apache-2.0). The plant-pixel classifier and the SS-CNN classifier are those of
Guo et al. (Plant Phenomics 2021, 2023), used with their published weights. The code of this package is released under
the MIT licence.
