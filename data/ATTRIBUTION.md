# Data sources and attribution

Checked on 2026-12-12. This directory commits only metadata (`manifest.json`,
`ems_products.csv`); imagery and vector packages are downloaded by
`lava data-manifest` and `lava data-fetch` into `data/raw/` and
`data/processed/`, which are not versioned.

## Copernicus EMS Rapid Mapping, activation EMSR546

Labels are the `Lava flow` features of the `observedEventA` layer in the
grading and monitoring vector packages of activation EMSR546 ("Volcano eruption
in La Palma- Spain", activated 2021-09-19 19:08, AOI01 La Palma). Packages are
public on the activation page and need no login.

Attribution follows the form Copernicus EMS prints on its own products, one
line per product, with the product id from `manifest.json`:

> Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: <product>]

The twelve products that label a paired date, so the lines owed by every
result built on the real data:

- Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT06]
- Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT12]
- Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT18]
- Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT22]
- Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT38]
- Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT44]
- Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT49]
- Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT53]
- Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT56]
- Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT58]
- Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT60]
- Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: MONIT62]

| Product | Paired Sentinel-2 date | Package |
|---|---|---|
| MONIT06 | 2021-09-25 | `EMSR546_AOI01_GRA_MONIT06_r1_RTP01_v1_vector.zip` |
| MONIT12 | 2021-09-30 | `EMSR546_AOI01_GRA_MONIT12_r1_RTP01_v2_vector.zip` |
| MONIT18 | 2021-10-10 | `EMSR546_AOI01_GRA_MONIT18_r1_RTP01_v1_vector.zip` |
| MONIT22 | 2021-10-15 | `EMSR546_AOI01_GRA_MONIT22_r1_RTP01_v1_vector.zip` |
| MONIT38 | 2021-10-30 | `EMSR546_AOI01_GRA_MONIT38_r1_RTP01_v1_vector.zip` |
| MONIT44 | 2021-11-04 | `EMSR546_AOI01_GRA_MONIT44_r1_RTP01_v1_vector.zip` |
| MONIT49 | 2021-11-09 | `EMSR546_AOI01_GRA_MONIT49_r1_RTP01_v1_vector.zip` |
| MONIT53 | 2021-11-19 | `EMSR546_AOI01_GRA_MONIT53_r1_RTP01_v1_vector.zip` |
| MONIT56 | 2021-11-29 | `EMSR546_AOI01_GRA_MONIT56_r1_RTP01_v2_vector.zip` |
| MONIT58 | 2021-12-04 | `EMSR546_AOI01_GRA_MONIT58_r1_RTP01_v1_vector.zip` |
| MONIT60 | 2021-12-09 | `EMSR546_AOI01_GRA_MONIT60_r1_RTP01_v1_vector.zip` |
| MONIT62 | 2021-12-14 | `EMSR546_AOI01_GRA_MONIT62_r1_RTP01_v1_vector.zip` |

The same lines are written to `ATTRIBUTION.txt` next to every real-data
result (`results/baseline/`, `results/evaluation_baseline/`, `results/runs/*`
and `results/evaluation/`). Figure footers list the products inside one
bracket to fit the page.

Terms: <https://mapping.emergency.copernicus.eu/terms-and-conditions/> (last
modified 2023-06-07) grant reproduction, distribution, communication to the
public, adaptation and combination with other data, provided recipients are
informed of the source as above. The data come without warranty. Each product
id, URL, SHA-256 and the images its lava delineation was drawn from are listed
in `manifest.json`.

## Copernicus Sentinel-2 L2A

Imagery is the `sentinel-2-l2a` collection of the Microsoft Planetary Computer
STAC API (<https://planetarycomputer.microsoft.com/api/stac/v1>), MGRS tile
27RYM, read as windowed cloud-optimised GeoTIFFs with anonymous SAS tokens.

Required notice, from the Legal Notice on the use of Copernicus Sentinel Data
and Service Information (European Commission), with the acquisition year of
every scene used (all are from 2021):

> Contains modified Copernicus Sentinel data 2021

The Planetary Computer hosts the data under the Copernicus terms; its
supplemental terms of use (<https://planetarycomputer.microsoft.com/terms>)
cover the token service.
