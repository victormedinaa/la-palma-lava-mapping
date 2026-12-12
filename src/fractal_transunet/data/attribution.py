"""Source notices required by the Copernicus Sentinel data and Copernicus EMS terms.

The Sentinel notice follows the Legal Notice on the use of Copernicus Sentinel
Data and Service Information, with the acquisition year 2021. The EMS notice
follows the form Copernicus EMS prints on its own products, one line per
product: `Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: <product>]`,
where `<product>` is the product id recorded in the data manifest.
"""

from pathlib import Path

from fractal_transunet.data.manifest import DataManifest

SENTINEL_NOTICE = "Contains modified Copernicus Sentinel data 2021"
EMS_NOTICE_TEMPLATE = "Copernicus EMS © 2021 EU, [EMSR546: AOI 01 La Palma: {product}]"
ATTRIBUTION_FILENAME = "ATTRIBUTION.txt"


def ems_notice(product_id: str) -> str:
    """EMS attribution line for one EMSR546 product, for example `MONIT06`."""
    return EMS_NOTICE_TEMPLATE.format(product=product_id)


def labelled_products(manifest: DataManifest) -> list[str]:
    """Ids of the EMS products that label a paired date, in date order."""
    known = {record.product_id for record in manifest.products}
    ordered = sorted(manifest.pairs, key=lambda pair: pair.date)
    return list(dict.fromkeys(pair.product_id for pair in ordered if pair.product_id in known))


def notices(manifest: DataManifest) -> list[str]:
    """Every notice owed by outputs derived from `manifest`.

    Empty for a synthetic manifest, which lists no Sentinel-2 scene and no
    EMS product.
    """
    sentinel = [SENTINEL_NOTICE] if manifest.scenes else []
    return sentinel + [ems_notice(product) for product in labelled_products(manifest)]


def write_attribution(manifest: DataManifest, output_dir: Path) -> Path | None:
    """Write `ATTRIBUTION.txt` into `output_dir`; return its path, or None if nothing is owed."""
    lines = notices(manifest)
    if not lines:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / ATTRIBUTION_FILENAME
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
