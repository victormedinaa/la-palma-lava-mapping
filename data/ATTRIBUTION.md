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

Required attribution, from the CEMS citation guidelines
(<https://mapping.emergency.copernicus.eu/about/citation-guidelines/>):

> Copernicus Emergency Management Service (© 2021 European Union), EMSR546

and, for the geospatial datasets used:

> Copernicus Emergency Management Service (© 2021 European Union), [EMSR546] La Palma (AOI01): Grading Map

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
and Service Information (European Commission):

> Contains modified Copernicus Sentinel data 2021

The Planetary Computer hosts the data under the Copernicus terms; its
supplemental terms of use (<https://planetarycomputer.microsoft.com/terms>)
cover the token service.
