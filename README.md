# FractalTransUNet: La Palma 2021 lava flows from Sentinel-2

[![ci](https://github.com/victormedinaa/FractalTransUNet/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/FractalTransUNet/actions/workflows/ci.yml)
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
Pooled IoU and F1 sum the confusion counts over the four dates. Area error is
predicted minus EMS hectares over the same pixels, averaged over dates.

| Method | Params | GFLOPs / 64 px patch | Seeds | Pooled IoU | Pooled F1 | Mean abs. area error (ha) | ONNX ms / 64 px patch, 1 thread |
|---|---|---|---|---|---|---|---|
| Threshold, SWIR hotspot index | 0 | n/a | n/a | 0.224 | 0.365 | 365 | n/a |
| Threshold, NIR-SWIR darkening | 0 | n/a | n/a | 0.104 | 0.189 | 7075 | n/a |
| U-Net | 912k | 0.55 | 1 | pending | pending | pending | pending |
| TransUNet-style | 920k | 0.48 | 1 | pending | pending | pending | pending |
| FractalTransUNet (depth 3) | 922k | 0.64 | 1 | pending | pending | pending | pending |

Sources: `results/evaluation_baseline/summary.csv` (thresholds) and
`results/complexity/complexity.csv` (size). The model rows and the paired
bootstrap of IoU differences (fractal minus TransUNet-style, fractal minus
U-Net) are pending: training needs up to 2 h 45 min of CPU at two
threads and has not been run yet. The commands are under "Reproduce".
For the two thresholds the bootstrap (2000 resamples of 64 px tiles within
dates, `results/evaluation_baseline/bootstrap.json`) puts the pooled IoU
difference at 0.119, 95 % interval [0.079, 0.162].

The two thresholds already say something. The SWIR hotspot index finds hot
lava and misses cooled flow, so it never exceeds 0.35 IoU on a test date, and
on 2021-12-14 it fires on speckle over the sea and drops to 0.06. The
darkening index, tuned on the training dates, collapses to labelling almost
everything as lava: tephra fall darkened the ground around the flow as much as
the lava did (see "What did not work").

![Lava area per date, EMS against the two thresholds](docs/figures/baseline/area_over_time.png)

![Test dates: RGB, SWIR false colour, EMS and the two thresholds; grey is masked](docs/figures/baseline/test_dates_grid.png)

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

All on CPU. The training times are upper-bound estimates, not measurements of
full runs: one epoch plus validation took 65 s (U-Net), 86 s (TransUNet-style)
and 110 s (FractalTransUNet) with two threads on a shared 8-core machine, and
a run stops after 35 epochs or 8 epochs without a better validation IoU. The
predictions for all 12 dates add about a minute per model. The whole headline
fits in about 2 h 45 min at two threads; more threads shorten it.

```bash
uv run lava data-fetch                                  # about 30 s
uv run lava baseline --config configs/baseline.yaml     # about 10 s
uv run lava train --config configs/train/unet.yaml      # estimate at most 40 min
uv run lava train --config configs/train/transunet.yaml # estimate at most 52 min
uv run lava train --config configs/train/fractal.yaml   # estimate at most 66 min
uv run lava evaluate --config configs/evaluate.yaml     # under a minute
uv run lava figures --config configs/evaluate.yaml
uv run lava complexity --config configs/complexity.yaml
uv run lava deploy --config configs/deploy.yaml         # estimate 10 min: export, parity, latency at 64 and 512 px
```

The headline configs train seed 1. Seeds 2 and 3 come from the same configs
with `--seed`, which also renames the output directory to
`results/runs/<model>_seed<N>`, so no run overwrites another (about 2 h 40 min
per extra seed for the three models, estimated as above):

```bash
for seed in 2 3; do
  for model in unet transunet fractal; do
    uv run lava train --config configs/train/$model.yaml --seed $seed
  done
done
uv run lava evaluate --config configs/evaluate_seeds.yaml  # seeds 1-3 as separate rows
```

`configs/evaluate_seeds.yaml` scores every seed directory as its own method in
`results/evaluation_seeds/`, one row per seed; it does not average over seeds.
Each run writes its resolved config, git SHA, seed and package versions next
to its outputs, and

```bash
uv run lava train --config configs/train/unet.yaml --resume results/runs/unet_seed1/last.pt
```

continues an interrupted run (add the same `--seed` for seeds 2 and 3).
Training is seeded (Python, PyTorch, and a per-item NumPy generator for
augmentation); I have not checked bitwise reproducibility across thread
counts or machines.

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
  fraction). On 2021-10-15 the median darkening is 0.32 inside the EMS lava
  and 0.46 outside: tephra fall, and possibly seasonal change, darkened the
  surroundings more than the flow, and hot lava brightens SWIR, which
  pushes the index the wrong way. EMS maps tephra as a separate "Ash fall" class.
- **Standard SCL cloud mask.** Masking thin cirrus and shadow removed the
  active flow itself (45.0 % of the lava on 2021-09-30, see "Data") and left
  4 usable dates; see `docs/decisions.md`.

## Limitations

- One eruption, one tile, four test dates. Per-date numbers are descriptive;
  the tile bootstrap ignores spatial autocorrelation, so its intervals are
  too narrow.
- EMS is a reference, not ground truth. It was drawn from SAR and very high
  resolution optical images at other times of day; disagreements can be label
  error or timing.
- Plume is not masked unless Sen2Cor calls it cloud; it covers the vent on
  2021-10-30, a training date.
- Every model is trained from scratch with one recipe and no pretrained
  weights; a pretrained TransUNet backbone is not compared. One seed (seed 1) per
  model in the headline.
- The study window loses about 150 m on the east to the tile edge and is trimmed to
  whole 64-pixel patches; the flow lies well inside it.
- ONNX export uses the TorchScript-based exporter at fixed input sizes.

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
