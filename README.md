# FractalTransUNet: La Palma 2021 lava flows from Sentinel-2

[![ci](https://github.com/victormedinaa/la-palma-lava-mapping/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/la-palma-lava-mapping/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

Four lava-extent mappers for the Tajogaite eruption, trained on early dates and
scored against the Copernicus EMS delineations on later ones, with a CPU cost
next to each accuracy figure.

## Question

On Sentinel-2 L2A imagery of the 2021 La Palma eruption, how well do a tuned
spectral-index threshold, a U-Net, a TransUNet-style model and FractalTransUNet
at matched parameters reproduce the Copernicus EMS lava extent on dates later
than those they were trained on? And does a FractalNet-style encoder block
(mean joins, local and global drop-path) help a CNN-ViT U-Net at equal size?

## Results

Test dates: 2021-11-29, 12-04, 12-09 and 12-14. Scores are over pixels the
cloud screen kept, against the EMS EMSR546 extent paired with each scene.
Pooled IoU and F1 sum the confusion counts over the four dates, so dates
with more lava weigh more; the date-mean IoU averages the four per-date IoUs
with equal weight. Area error is predicted minus EMS hectares over the same
pixels, averaged over dates. Model cells are mean ± sample standard deviation
over 3 seeds (1, 2, 3); the thresholds are deterministic.

| Method | Params | GFLOPs / 64 px patch | Seeds | Pooled IoU | Date-mean IoU | Pooled F1 | Mean abs. area error (ha) | ONNX ms / 64 px patch, 1 thread |
|---|---|---|---|---|---|---|---|---|
| Threshold, SWIR hotspot index | 0 | n/a | 1 | 0.224 | 0.251 | 0.365 | 365 | n/a |
| Threshold, NIR-SWIR darkening | 0 | n/a | 1 | 0.104 | 0.112 | 0.189 | 7075 | n/a |
| U-Net | 912k | 0.55 | 3 | 0.264 ± 0.007 | 0.241 ± 0.007 | 0.418 ± 0.009 | 502 ± 31 | 5.82 |
| TransUNet-style | 920k | 0.48 | 3 | 0.259 ± 0.022 | 0.235 ± 0.022 | 0.411 ± 0.028 | 536 ± 29 | 5.95 |
| FractalTransUNet (depth 3) | 922k | 0.64 | 3 | 0.247 ± 0.022 | 0.225 ± 0.023 | 0.396 ± 0.028 | 556 ± 31 | 9.47 |

Sources: `results/evaluation_seeds/seed_summary.csv` (rows `pooled` and
`date_mean`, all methods) and `results/complexity/complexity.csv` (size), from
`uv run lava evaluate-seeds --config configs/evaluate_seeds.yaml`. The ONNX
column is the median of 50 timed runs after 10 warm-up runs of the seed-1
checkpoint, from `results/deployment/latency.csv` and `uv run lava deploy
--config configs/deploy.yaml` at 0ddc418, on an idle x86_64 CPU with 8
logical cores under WSL2 Linux, onnxruntime 1.32.0
(`results/deployment/hardware.json`). At 512 px the single-thread medians
are 356 ms (U-Net), 792 ms (TransUNet-style) and 958 ms (FractalTransUNet).
The largest absolute logit difference between PyTorch and ONNX Runtime over
all models and sizes is 3.8e-6, under the 1e-4 tolerance.

**No evidence of a gain from the fractal encoder at this recipe.**
Differences in pooled test IoU, with the 95 % location bootstrap interval and
the seed-level t interval:

| Comparison | Difference | Bootstrap | t over seeds |
|---|---|---|---|
| FractalTransUNet - U-Net | -0.017 | [-0.044, 0.012] | [-0.066, 0.032] |
| FractalTransUNet - TransUNet-style | -0.012 | [-0.044, 0.021] | [-0.061, 0.038] |
| TransUNet-style - U-Net | -0.005 | [-0.030, 0.015] | [-0.053, 0.043] |
| U-Net - SWIR threshold | +0.040 | [-0.003, 0.100] | [0.023, 0.057] |
| FractalTransUNet - SWIR threshold | +0.024 | [-0.031, 0.085] | [-0.031, 0.078] |

Every interval between networks contains zero, and differences under about
0.05 IoU cannot be resolved with three seeds. The fractal model also costs
31 % more FLOPs than TransUNet-style. The recipe may hide a gain: training
stops at 35 epochs, seven of the nine runs reach their best validation IoU
by epoch 13 while fractal seed 2 peaks at epoch 34, and the fractal encoder
trains under heavy drop-path (local 0.15, global 0.5), which may need a
longer schedule than the plain encoders.

**Networks and the tuned threshold cannot be separated.** U-Net beats the
SWIR hotspot threshold by 0.040 in pooled IoU, but the bootstrap interval,
which also resamples tile locations, contains zero. The t interval excludes
zero, but it holds the test pixels fixed and counts only seed variation:
against the deterministic threshold it is a one-sample interval over three
U-Net seeds (2 degrees of freedom). The order also depends on the
aggregation. With every test date weighted equally the threshold leads,
0.251 against 0.241, 0.235 and 0.225, and it beats every network on
2021-11-29 and 2021-12-04. In area, every
network is worse than the threshold: all three underestimate the EMS extent
on every test date, by 438 to 656 ha on average across seeds (no run
overestimates on any test date, `results/evaluation_seeds/per_run.csv`),
while the threshold errs in both directions.

Intervals come from `results/evaluation_seeds/seed_bootstrap.json`. The
bootstrap uses 2000 resamples. Each draws the 306 tile locations (64 px, an
18 x 17 grid) with replacement once and applies that draw to every test date
and to every run of both methods, then draws each method's seeds with
replacement; NumPy `default_rng(0)`. The t interval is Welch's over the
per-seed pooled IoUs (2.4 to 4.0 degrees of freedom between networks).
Neighbouring locations are still correlated and three seeds are few, so both
intervals are descriptive. An earlier version drew tiles independently per
date, treating the four appearances of one location as independent; it gave
U-Net minus threshold [0.006, 0.079].

The best validation IoU (2021-11-19) of the nine runs lies between 0.54 and
0.61 (`results/runs/*/summary.json`), against 0.23 to 0.27 pooled on the test
dates: the later flow field is harder than the date the models were selected
on. Per date, the networks peak on 2021-12-09 (0.40 to 0.43 mean IoU) and fall
below 0.10 on 2021-12-14, where the SWIR threshold also drops to 0.06 by
firing on speckle over the sea.

![Test IoU per date for every run, with the mean over seeds](docs/figures/seeds/seed_iou_by_date.png)

![Lava area per date, EMS against every method, seed 1](docs/figures/area_over_time.png)

![Test dates: RGB, SWIR false colour, EMS and every method at seed 1; grey is masked](docs/figures/test_dates_grid.png)

The seed-1 figures and `results/evaluation/` come from
`uv run lava evaluate --config configs/evaluate.yaml` and
`uv run lava figures --config configs/evaluate.yaml`.
The two thresholds alone: `results/evaluation_baseline/`, with figures in
`docs/figures/baseline/`.

## Run it

```bash
uv sync
uv run lava data-synthetic --config configs/smoke/data.yaml
uv run lava train --config configs/smoke/fractal.yaml
```

That trains a small FractalTransUNet for two epochs on synthetic scenes with
the real band layout in a few seconds and writes a checkpoint, a resolved
config, provenance and per-date predictions under `results/smoke/`. The real
data take about a minute more:

```bash
uv run lava data-fetch          # 12 scenes + pre-event scene, 12 EMS packages, SHA-256 checked
uv run lava baseline --config configs/baseline.yaml
uv run lava evaluate --config configs/evaluate_baseline.yaml
uv run lava figures --config configs/evaluate_baseline.yaml
```

Every command has `--help`. No account or key is needed: Planetary Computer
issues read tokens anonymously and the EMS packages are public.

## Data

| | Source | Use |
|---|---|---|
| Imagery | Sentinel-2 L2A, Microsoft Planetary Computer STAC `sentinel-2-l2a`, tile 27RYM, processing baseline 03.00 | B02, B03, B04, B08 (10 m), B11, B12 (20 m, repeated to 10 m), SCL for screening |
| Labels | Copernicus EMS Rapid Mapping EMSR546, AOI01 La Palma, grading and monitoring products | union of `Lava flow` polygons in `observedEventA` |

`data/manifest.json` pins everything: the 24 Sentinel-2 items considered with
their masked fraction and why each was kept or dropped, all 63 EMS packages
with SHA-256, the images each lava delineation was drawn from, the 12
scene-label pairs and the split. `lava data-manifest` rebuilds it from the live
services.

Decisions that shape the numbers, with evidence in `docs/decisions.md`:

- Labels are cumulative and come from COSMO-SkyMed, PAZ, Pleiades and GeoEye
  images, never from Sentinel-2. Label time is the latest of those images;
  pairs keep a gap of at most 1.5 days (observed 0.0 to 1.3).
- The standard SCL layer labels much of the active flow as thin cirrus. On
  2021-09-30, 45.0 % of the EMS lava pixels are class 10 against 0.17 % of
  all other pixels (`uv run lava scl-census --date 2021-09-30`, output in
  `results/scl_census/scl_in_lava_2021-09-30.csv`; it reads one SCL window
  and needs `lava data-fetch` first). Masking cirrus would remove the flow,
  so I mask only SCL classes 0, 1, 8 and 9 (no data, saturated, medium and
  high cloud) and drop scenes with more than 55 % of the window masked.
  Masked pixels count neither in the loss nor in any score.
- Split by date: 7 training dates (25 Sep to 9 Nov), 1 validation date
  (19 Nov), 4 test dates (29 Nov to 14 Dec).

Attribution. Contains modified Copernicus Sentinel data 2021. Each EMS
product used is credited as "Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La
Palma: <product>]" with <product> one of MONIT06, MONIT12, MONIT18, MONIT22,
MONIT38, MONIT44, MONIT49, MONIT53, MONIT56, MONIT58, MONIT60 and MONIT62.
Every real-data result directory holds the full lines in `ATTRIBUTION.txt`;
`data/ATTRIBUTION.md` has them with the package names and the terms.

## Method

```mermaid
flowchart LR
    S2[Sentinel-2 L2A<br/>27RYM, 6 bands] --> G[10 m grid<br/>1152 x 1088 px]
    SCL[SCL] --> M[valid mask]
    EMS[EMSR546 lava polygons] --> R[rasterised label]
    G --> P[64 px patches<br/>train dates]
    M --> P
    R --> P
    P --> U[U-Net]
    P --> T[TransUNet-style]
    P --> F[FractalTransUNet]
    G --> I[spectral indices<br/>threshold tuned on train dates]
    U & T & F & I --> E[per-date IoU, F1, ha error<br/>test dates]
```

The three networks share everything except the encoder stage and the
bottleneck: the same three-level decoder with transposed convolutions and
skip concatenation, no attention gates, the same loss (Dice plus BCE over
valid pixels), AdamW with linear warmup and cosine decay, early stopping on
validation IoU, flips and right-angle rotations, batch 16, from scratch.

- **U-Net**: two 3x3 convolutions per stage, widths 22, 44, 88, convolutional bottleneck at 176.
- **TransUNet-style**: the same stages at width 21; at 1/8 resolution each pixel becomes a token (168 dims), with fixed sine-cosine positions and two pre-norm transformer layers.
- **FractalTransUNet**: the same transformer bottleneck; each encoder stage is a FractalNet block of depth 3 at width 18, with 7 convolutions in three columns joined by the mean, and drop-path (local rate 0.15, global 0.5) during training only.

Widths were chosen so parameters agree within 1.1 %. FLOPs do not: the fractal
model costs 31 % more than the TransUNet-style one per patch.

## Reproduce

All on CPU. Measured training times of the nine runs, from
`train_seconds` in `results/runs/*/summary.json` (PyTorch used 4 threads on a
shared 8-core laptop): U-Net 516 to 1128 s, TransUNet-style 736 to 2284 s,
FractalTransUNet 968 to 2866 s. Seeds 1, 2 and 3 took 90, 98 and 37 min for
the three models; a run stops after 35 epochs or 8 epochs without a better
validation IoU, which explains the spread.

```bash
uv run lava data-fetch                                  # about 30 s
uv run lava baseline --config configs/baseline.yaml     # about 10 s
for seed in 1 2 3; do
  for model in unet transunet fractal; do
    uv run lava train --config configs/train/$model.yaml --seed $seed
  done
done
uv run lava evaluate-seeds --config configs/evaluate_seeds.yaml   # under a minute
uv run lava figures-seeds --config configs/evaluate_seeds.yaml
uv run lava evaluate --config configs/evaluate.yaml               # seed 1 only
uv run lava figures --config configs/evaluate.yaml
uv run lava complexity --config configs/complexity.yaml
uv run lava deploy --config configs/deploy.yaml   # about 6 min: export, parity, latency at 64 and 512 px
```

`--seed` replaces the config seed and renames the output directory to
`results/runs/<model>_seed<N>`, so no run overwrites another. Each run writes
its resolved config, git SHA, whether tracked files matched that commit, seed
and package versions next to its outputs, and

```bash
uv run lava train --config configs/train/unet.yaml --resume results/runs/unet_seed1/last.pt
```

continues an interrupted run (add the same `--seed` for seeds 2 and 3).
Training is seeded (Python, PyTorch, and a per-item NumPy generator for
augmentation), but the seed does not pin the outcome. On 2026-12-12 the
U-Net and TransUNet-style seed-1 runs completed at commit fa30682 with best
validation IoU 0.658 (epoch 11) and 0.614 (epoch 3); the fractal seed-1 run
of that chain stopped after epoch 9. On 2026-12-14 all three were rerun at
the same commit, seed and config, and the reruns overwrote the first runs:
U-Net reached 0.608 (epoch 5) and TransUNet-style 0.590 (epoch 10). Only the
reruns are committed; the first runs survive as lines in my training log.
The runs already differ at epoch 1 (loss 1.3722 against 1.3718). A 0.05
swing in validation IoU from one commit, seed and config is larger than every
architecture difference in "Results". I have not tried
`torch.use_deterministic_algorithms(True)` with a fixed thread count, and the
thread count of the 2026-12-12 runs was not recorded.

## How this differs from existing work

Kelko and Gil (2026) map the same eruption from Sentinel-1 and Sentinel-2 with
spectral differencing and Rao's quadratic entropy, scoring one pre/post pair
against the final EMSR546 delineation with stratified points; their best
direct variable is a SWIR hotspot index. Kyriou and Nikolakopoulos (2022)
track the flow with Sentinel-1 offset tracking and compare it with EMSR546.
The `rapid_mapping_la_palma` repository estimates the extent with k-means on
one Sentinel image. Here the reference is every EMS delineation that has a
cloud-screened Sentinel-2 scene within 1.5 days, models are trained on early
dates and scored on later ones per pixel, and learned models sit next to
tuned thresholds with their size and CPU latency.

## What did not work

- **Darkening index.** Tuned on the training dates, its best threshold is
  -0.90, which labels almost every pixel as lava (train IoU 0.05, the lava
  fraction). I have not measured why the index fails to separate the flow.
- **Fractal encoder.** At matched parameters it scores lowest of the three
  networks in pooled IoU (0.247 ± 0.022 over 3 seeds), and every interval on
  its difference from the other networks contains zero (see "Results"). At
  this recipe and budget I find no evidence of a gain; differences under
  about 0.05 IoU cannot be resolved with three seeds, and the 35-epoch cap,
  early best epochs and heavy drop-path are possible confounders.
- **Standard SCL cloud mask.** Masking thin cirrus (class 10) would remove
  much of the active flow itself: 45.0 % of the EMS lava pixels on
  2021-09-30 are class 10, while cloud shadow (class 3) covers none of them
  (`results/scl_census/scl_in_lava_2021-09-30.csv`, see "Data").

## Limitations

- One eruption, one tile, four test dates. Per-date numbers are descriptive;
  the location bootstrap ignores correlation between neighbouring locations,
  so its intervals are still too narrow.
- Training is not reproducible from the seed: reruns at the same commit,
  seed and config moved best validation IoU by up to 0.05 (see
  "Reproduce"), more than any architecture difference reported here.
- EMS is a reference, not ground truth. It was drawn from SAR and very high
  resolution optical images at other times of day; disagreements can be label
  error or timing.
- Plume is not masked unless Sen2Cor calls it cloud; it covers the vent on
  2021-10-30, a training date.
- Every model is trained from scratch with one recipe and no pretrained
  weights; a pretrained TransUNet backbone is not compared. Three seeds per
  model; the bootstrap draws from only three runs per method.
- The study window loses about 150 m on the east to the tile edge and is trimmed to
  whole 64-pixel patches; the flow lies well inside it.
- ONNX export uses the TorchScript-based exporter at fixed input sizes.
  Latency comes from one run on one machine, timed on random inputs.

## References

- Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. MICCAI. arXiv:1505.04597.
- Chen, J. et al. (2021). TransUNet: Transformers make strong encoders for medical image segmentation. arXiv:2102.04306.
- Larsson, G., Maire, M., Shakhnarovich, G. (2016). FractalNet: Ultra-deep neural networks without residuals. arXiv:1605.07648.
- Dosovitskiy, A. et al. (2020). An image is worth 16x16 words: Transformers for image recognition at scale. arXiv:2010.11929.
- Kelko, M., Gil, A. (2026). Extending multidimensional Rao's quadratic entropy to optical-radar lava-flow mapping using Sentinel-1 and Sentinel-2: evidence from the 2021 La Palma eruption. Remote Sensing 18(18), 3115. doi:10.3390/rs18183115.
- Kyriou, A., Nikolakopoulos, K. G. (2022). Lava mapping using Sentinel-1 data after the occurrence of a volcanic eruption: the case of Cumbre Vieja eruption on La Palma, Canary Islands, Spain. Sensors 22(22), 8768. doi:10.3390/s22228768.
- `rapid_mapping_la_palma`, <https://github.com/Blitu82/rapid_mapping_la_palma> (MIT).
- Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT06 to MONIT62], twelve products listed in `data/ATTRIBUTION.md`, <https://mapping.emergency.copernicus.eu/activations/EMSR546/>.

## Citation

See `CITATION.cff`.

## License

Code: MIT, 2024-2026, Victor Medina. Data: Copernicus terms, see `data/ATTRIBUTION.md`.
