# Bayesian Plant Height application (version 2.2.0)

A local browser application that turns dated fixed-camera maize images into plant-level heights with
uncertainty, using the released model of the manuscript *Model-informed AI image analysis: a Bayesian framework for longitudinal maize phenotyping*. The estimator is that model, unchanged: it is the same code path that
produced every number in the manuscript, and `tests/test_equivalence_paper.py` checks its heights and its
reference intervals against the manuscript's per-record estimates to the last decimal. Version 2.1.0 carries
the manuscript's reference interval as published, identified from the study's overlapping cameras (below).

## What it does

For each camera the images are analysed in date order. In every image

1. the released YOLOv8-pose detector proposes plants under 36 augmented passes (top and root of each plant);
2. the KAT4IA plant-pixel classifier of Guo et al. (2021), with its published weights, marks plant pixels;
3. every plant the detector finds is tracked from image to image; the camera's pan and vertical drift are
   estimated from the static upper scene and from the plants' roots;
4. Segment Anything (ViT-B) is prompted at each tracked plant's stem, from the model's prediction of its
   height and, when the two disagree, from the tallest detector box, and the candidate extents are pooled;
5. a particle filter combines the prediction carried from earlier images with the detector's box tops
   (which stop below the tip) and the segmentation extents (which can overshoot) into a posterior height,
   growth rate and 90 % interval for that day.

Nothing from a later image is used, so adding an image leaves earlier results unchanged. Plants nearest
the camera (the front row) are numbered from the left (or right) of the first image in which they were
seen and reported; the background-row plants the model tracked as neighbours are kept in the table with
`front_row = False`.

## Fastest start (Windows)

1. Install 64-bit Python 3.11–3.14 from python.org if it is not installed, ticking "Add python.exe to PATH" in the installer.
2. Double-click `START_APP.bat` in this folder. The first start creates a Python environment, installs
   PyTorch, Ultralytics, Segment Anything and Streamlit (several minutes), and downloads two weight files
   (Segment Anything ViT-B, 358 MB, from Meta AI; the KAT4IA classifier, 4 MB, from its authors' public
   repository). Both downloads are verified by checksum. The pose detector ships with the application.
3. When the browser opens, choose **Try an included example** and run it, or upload your own images.

macOS or Linux: `chmod +x plant_height_app/start_app.sh && ./plant_height_app/start_app.sh`.

Command line (batch use): `python -m plant_height_app.cli IMAGE_DIR --out RESULTS --dates dates.csv --cm-per-px 0.344881 --plants 6`.

## Inputs

* Images (JPG, PNG, BMP, TIFF) from one or more fixed cameras. Give every unchanged camera view its own
  camera ID; images from several cameras can be analysed in one run.
* Dates: `YYYY-MM-DD` in the filename is read automatically; otherwise supply a CSV with columns
  `filename, capture_datetime, camera_id` or edit the table on screen. One image per camera per day is
  the intended schedule; wider or irregular gaps are accepted, and the model widens its prediction with
  the gap.
* Scale: centimetres per pixel of your images, vertically, at the plants' distance. The two installations
  of the study are offered as presets (10.25 ft, 0.415886 cm/px; 8.5 ft, 0.344881 cm/px). Images are
  analysed at the study's working size (longer side 1030 px); the scale is rescaled accordingly.
* Plants: the number of plants in the front row of each view. It selects which tracked plants are numbered
  and given a growth curve; it does not change the analysis. All the plants a camera sees are analysed
  together in one pass, never one plant at a time.

## Outputs

`height_estimates.csv`, one row per tracked plant per image: `height_cm`, `height_90_low_cm`,
`height_90_high_cm`, `height_80_*`, `height_sd_cm`, `growth_cm_day`, `first_sighting` (the prior was
flat), `status` (`boxes and mask` when a segmentation candidate was used, `boxes only` otherwise),
`both_prompts`, the detector box top and the used extent in cm, and pixel-level diagnostics (stem column,
ground row, camera offset and pan, registration signal-to-noise). Also `tracks.csv`, `images.csv`,
`run_config.json` (every model constant), annotated images, and one growth curve for every numbered plant
(a single figure per plant and a sheet of all of them per camera), all in one ZIP. A curve that looks wrong is
checked against the annotated images of that camera, which carry the tracked stem, the ground and the tip.

Two intervals are reported. `height_90_*` is the posterior of the tip position in the frame: the image
analysis's own uncertainty. In the manuscript's validation it covered 63 % (2024) and 77 % (2021) of the
manual heights, because the manual height differs from the tip in the frame by an amount the images cannot
see — a persistent per-plant part (leaf architecture, which leaf the crew reads) and a part that changes from
image to image. `reference_90_*` (and `reference_80_*`, `reference_sd_cm`) widens the posterior by both,
exactly as the manuscript does: the two components, 9.7 cm per plant-view and 4.0 cm per image, were identified
from the plants that two cameras of the study saw at once, with no manual height involved, and so calibrated
the interval covered 90 % of the manual heights in 2024 and 90 % in 2021, a season with no overlapping cameras.
Use `height_90_*` to judge the image analysis and `reference_90_*` when you want an interval for what a crew
would measure. If two of your cameras see the same plants, `engine/reference_interval.py` repeats the
identification on your own data (`calibrate_from_overlap`); `calibrate_from_manual` is the alternative when
you have hand measurements instead.

## Examples

`examples/` holds two series from one row of the study's 2024 season, with their expected outputs in
`examples_expected/`: the row's two cameras, C-M-0013-L and C-M-0013-R, which view it from opposite ends and
share three or four plants. Each series is 12 images between 1 and 28 July, kept every two or three days and on
every date with a hand measurement, so that a run can be compared with the field sheet. Every plant in the front
row grows steadily through the period; the frames are trimmed at the border so that no plant cut in half by the
edge of the picture is included. Running an example takes a few minutes on a laptop CPU (about 30 s per image,
mostly the 36 detector passes and the Segment Anything embedding).

## Provenance and licences

Pose detector: trained by the authors on 2021 images of this camera system (AGPL-3.0 through Ultralytics).
Segment Anything ViT-B: Meta AI, Apache-2.0. KAT4IA plant-pixel classifier: Guo, Qiu, Nettleton, Yeh,
Zheng, Hey and Schnable, Plant Phenomics 2021, weights downloaded from the authors' repository at first
use. The application processes images on the computer that runs it and sends nothing to any service
other than the two weight downloads.
