# Design decisions

Each entry: context, options, choice, consequence. Sources were read on 2026-12-12.

## Re-scope from polyp segmentation to La Palma lava

Context: the repository began as a medical segmentation idea with no data,
no evaluation and no fractal code. Options: finish it on Kvasir-SEG, or keep
the architecture question and move it to a remote-sensing problem with a
public, dated reference. Choice: the 2021 Tajogaite eruption, scored against
Copernicus EMS activation EMSR546. Consequence: the fractal-encoder question
survives unchanged, and every number can be traced to public data with a
licence that allows redistribution with attribution.

## Labels: EMSR546 `observedEventA`, class `Lava flow`

Context: the activation page
(<https://mapping.emergency.copernicus.eu/activations/EMSR546/>) lists one
grading product and 62 monitoring products (MONIT41 is absent), all for AOI01
La Palma, each with a public vector package on
`cems-mapping-website.s3.eu-west-1.amazonaws.com`; no login is needed. The
activation API
(<https://mapping.emergency.copernicus.eu/activations/api/activations/EMSR546/>)
confirms "Volcano eruption in La Palma- Spain", activated 2021-09-19 19:08,
64 products. Each package holds `observedEventA` (polygons with `obj_desc`
"Lava flow" or "Ash fall") and a `source` table with image name, date, time
and ground sampling distance. Choice: the union of `Lava flow` polygons per
product, label time = latest acquisition among the images those polygons
reference through `dmg_src_id`. Consequence: delineations are cumulative
(area grows from 103 ha on 20 September to 1241 ha on 17 December). They
were drawn from COSMO-SkyMed, PAZ, Pleiades and GeoEye images; none
lists Sentinel-2 as a source, so labels do not share a sensor with the input.
Products that mosaic two images (for example MONIT06) report overlapping
features whose `area` fields sum to more than the union; rasterising the
union avoids that double count.

## Licence and attribution

EMS terms (<https://mapping.emergency.copernicus.eu/terms-and-conditions/>,
last modified 2023-06-07) allow reproduction, distribution and adaptation
with a source notice. Options for the notice: the activation-level form of
the citation guidelines ("Copernicus Emergency Management Service (©
activation_year European Union), Activation ID"), or the per-product form EMS
prints on its own maps. Choice: the per-product form, "Copernicus EMS © 2021
EU, [EMSR546: AOI 01 La Palma: <product>]", one line for each of the twelve
products that label a paired date, because the results depend on those
products and not on the whole activation. Sentinel data follow the Legal
Notice on the use of Copernicus Sentinel Data and Service Information, which
requires "Contains modified Copernicus Sentinel data [Year]"; every scene used
was acquired in 2021, so the year is 2021. Consequence: real-data runs write
both notices to `ATTRIBUTION.txt` next to their outputs and figures carry
them as a footer, from one module (`fractal_transunet.data.attribution`).
Planetary Computer hands out SAS tokens anonymously (its SAS documentation
states no subscription key is needed). The exact texts are in `data/ATTRIBUTION.md`.
Only metadata is committed; imagery and vectors are downloaded.

## Imagery: Planetary Computer `sentinel-2-l2a`, tile 27RYM, baseline 03.00

Context: the study window (the AOI of the monitoring products) intersects
tiles 28RBS and 27RYM. 28RBS has no item over the window from 15 October to
4 November 2021; 27RYM has every date. From December, both the original
(processing baseline 03.00) and a reprocessed copy (04.00, with a +1000
digital-number offset) exist. Choice: 27RYM only, baseline 03.00 only, one
grid in EPSG:32627. The offset is still handled in code. Consequence: one
CRS, no mosaicking, consistent radiometry; the window is clipped about 150 m
on the east by the tile edge and trimmed to whole 64-pixel patches
(1152 x 1088 pixels, 125 km²).

## Bands and patch size

Choice: B02, B03, B04, B08 at 10 m and B11, B12 at 20 m repeated 2 x 2 onto
the 10 m grid, patches of 64 x 64. Reason: SWIR carries the hot-lava signal,
NIR separates fresh lava from vegetation, and six bands keep a laptop epoch
near one minute. Measured with two threads on a shared 8-core machine: one
U-Net epoch over 1815 patches plus validation took 65 s.

## Cloud and plume screening

Context: Sen2Cor's SCL has no plume class. `lava scl-census` tabulates SCL
classes inside the EMS lava extent; on 2021-09-30, 45.0 % of lava pixels are
class 10 (thin cirrus) against 0.17 % of other pixels
(`results/scl_census/scl_in_lava_2021-09-30.csv`). The rest of the lava is
mostly class 2 (dark area, 37.7 %) and 5 (not vegetated, 10.9 %). Options:
mask the usual cloud classes (3, 8, 9, 10), or only no-data, saturated and
medium or high cloud (0, 1, 8, 9). Choice: the latter. Class 10 stays
unmasked because masking it would remove the flow. Class 3 (cloud shadow)
covers no lava pixel in the census and 1.5 % of other pixels; I leave it
unmasked as well and have not measured the effect of masking it. A scene is
kept when at most 55 % of the window is masked; masked pixels are excluded
from training loss and from every metric. Consequence: 12 dates pair with a
label (`data/manifest.json`). Thin plume stays in the data; it is visible
over the vent on 2021-10-30 (a training date) and is not masked.

## Pairing and split

Pairs keep the EMS product nearest in time with a gap of at most 1.5 days
(observed gaps: 0.0 to 1.3 days). Split by date: the 7 earliest dates train,
the next validates, the last 4 test. The pre-event reference is the kept
scene before the onset with the fewest masked pixels (2021-09-10, 1.1 %).

## Model matching

A depth-3 fractal block holds 7 convolutions against 2 in a U-Net stage, so
the fractal model is narrower. Widths 22, 21 and 18 match parameters within
1.1 % (912k, 920k, 922k). FLOPs are not matched: 0.55, 0.48 and 0.64 GFLOPs
per 64 x 64 patch (FlopCounterMode, multiply-add = 2 FLOPs).

## Training budget

Context: the brief targets under 3 h on a laptop CPU for the threshold and
the three models at the headline seed, and under 2 h per model. With two
threads one epoch plus validation took 65, 86 and 110 s
(U-Net, TransUNet-style, fractal), so 35 epochs cost at most about 2.5 h.
Choice: `max_epochs: 35` and early stopping after 8 epochs without a better
validation IoU, the same for every model. Consequence: fractal seed 2 peaked at
epoch 34, so the cap may undertrain the fractal model; the README names it
as a confounder of the architecture comparison.

## Transformer positions

Fixed 2-D sine-cosine positions instead of learned ones, so one model runs
on 64-pixel patches and on 512-pixel tiles without interpolation.

## ONNX exporter

Context: with torch 2.15 (`uv.lock`), `torch.onnx.export` defaults to the
`torch.export`-based exporter (`dynamo=True`, the default since PyTorch 2.9).
That path imports `onnxscript`, which is not in `uv.lock`; the default call
raises `ModuleNotFoundError: No module named 'onnxscript'`. Options: (a) add `onnxscript` and use the new exporter, with
dynamic shapes declared through `torch.export`; (b) keep the legacy
TorchScript-based exporter with `dynamo=False`. Choice: (b), the legacy
exporter, in eval mode (drop-path inactive) at fixed input sizes, one file per
size. It needs no new dependency, and parity with PyTorch is checked on logits
at two sizes by `lava deploy` and by
`test_train_resume_evaluate_and_deploy_end_to_end`.
Consequence: every export prints two `DeprecationWarning`s (four in the test
run), the legacy path will disappear in a future torch release, and each input
size needs its own ONNX file. Moving to (a) means adding `onnxscript`,
dropping `dynamo=False` and rerunning the parity test; I have not tried it.

## Baseline indices

`nhi_swir` is the SWIR normalised hotspot form, `darkening` a normalised drop
of mean NIR-SWIR reflectance from the pre-event scene. Both thresholds are
tuned on training dates by pooled IoU and applied unchanged.

## Seeds

Context: the brief asks for several seeds, and one seed per model fits the
3 h CPU budget. Options: one config file per seed, or a `--seed` flag on
`lava train`. Choice: the flag. It replaces the config seed before anything
is seeded and renames the output directory's `_seed<k>` suffix to the new
seed, so the resolved `config.yaml`, `provenance.json` and `summary.json`
all record it and two seeds never share a directory. Headline configs use
seed 1; seeds 2 and 3 are extra runs scored by `configs/evaluate_seeds.yaml`.
Consequence: no copy of the training configs per seed.

## Seed statistics: location bootstrap and t interval

Context: three seeds per model, four test dates that cover the same 306 tile
locations (64 px, an 18 x 17 grid), one EMS reference per date shared across
methods. Options for the interval on the pooled IoU difference: tiles only,
one seed at a time; seeds only (three values per model); or both stages
together. Choice: `lava evaluate-seeds` (`fractal_transunet.seed_statistics`)
reports mean and sample std (ddof 1) of IoU, F1, signed and absolute area
error per test date, pooled, and as the equal-weight mean over test dates,
and two intervals on the seed-mean pooled IoU difference.

- A two-stage bootstrap. Each of 2000 resamples draws tile locations with
  replacement once and applies the draw to every test date and to every run
  of both methods (a cluster bootstrap by location, paired on the reference
  pixels), then draws each method's runs with replacement, independently for
  the two methods. Interval: 2.5 and 97.5 percentiles.
- A Welch t interval over the per-seed pooled IoUs. Against a method with
  one run (a deterministic threshold) it reduces to the one-sample interval
  with n - 1 degrees of freedom; between two single-run methods it is left
  out.

Seeds are drawn independently rather than paired by seed index. Pairing is
valid here, since data order and augmentation depend on the run seed alone,
and would give narrower intervals; the independent draw is the conservative
choice. The first version drew tiles independently within each date, which
treated the four appearances of one location as independent draws and gave
U-Net minus threshold [0.006, 0.079] against [-0.003, 0.100] now. A plug-in
bootstrap over three seeds also understates seed variance, hence the t
interval next to it. The generator is `numpy.random.default_rng(seed)` with
`seed: 0` in `configs/evaluate_seeds.yaml`; one generator serves the
comparisons in config order, so the file is reproducible bit for bit.
Consequence: neighbouring locations are still correlated and three seeds
give 2 to 4 degrees of freedom, so both intervals are descriptive.

## Provenance records the tracked-tree state

Context: a SHA alone does not show that outputs came from committed code.
Choice: `provenance.json` adds `git_tracked_clean` from
`git status --porcelain --untracked-files=no`. Untracked files are ignored
because run outputs sit untracked until committed. `lava deploy` now writes
`config.yaml` and `provenance.json` as well. Consequence: run records made
before this change (the nine training runs at fa30682) lack the flag.

## Test-date grid at 90 dpi

At 150 dpi the eight-column grid PNG was about 1 MB, over the 500 kB
`check-added-large-files` limit. Choice: 90 dpi for the grid only (about
400 kB); the other figures keep 150 dpi.

## mypy

Rasterio, affine, ONNX Runtime and parts of matplotlib ship no type
information; their imports are skipped and `fractal_transunet.figures`
allows untyped calls into `matplotlib.dates`.
