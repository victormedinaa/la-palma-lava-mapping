"""Sentinel-2 L2A search on the Planetary Computer STAC API and asset URL signing.

The Planetary Computer serves assets from Azure Blob Storage; reading them needs
a short-lived SAS token, which the token endpoint issues anonymously.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx

PAGE_LIMIT = 100


@dataclass(frozen=True)
class SceneItem:
    """One Sentinel-2 L2A granule with its unsigned asset URLs."""

    item_id: str
    acquired: datetime
    mgrs_tile: str
    processing_baseline: str
    cloud_cover: float
    hrefs: dict[str, str]


@dataclass(frozen=True)
class SceneQuery:
    """Search parameters: collection, bounding box in lon/lat, date range and MGRS tile."""

    search_url: str
    collection: str
    bbox: tuple[float, float, float, float]
    start: str
    end: str
    mgrs_tile: str


def _parse_item(feature: dict[str, Any]) -> SceneItem:
    properties = feature["properties"]
    return SceneItem(
        item_id=feature["id"],
        acquired=datetime.fromisoformat(properties["datetime"].replace("Z", "+00:00")),
        mgrs_tile=properties["s2:mgrs_tile"],
        processing_baseline=properties["s2:processing_baseline"],
        cloud_cover=float(properties["eo:cloud_cover"]),
        hrefs={name: asset["href"] for name, asset in feature["assets"].items()},
    )


def search_scenes(client: httpx.Client, query: SceneQuery) -> list[SceneItem]:
    """Return all items of `query.mgrs_tile` intersecting the box, oldest first.

    Follows `next` links with POST bodies as the STAC API search spec allows.

    Raises
    ------
    httpx.HTTPStatusError
        On a non-2xx response.
    """
    body: dict[str, Any] | None = {
        "collections": [query.collection],
        "bbox": list(query.bbox),
        "datetime": f"{query.start}T00:00:00Z/{query.end}T23:59:59Z",
        "limit": PAGE_LIMIT,
    }
    url = query.search_url
    items: list[SceneItem] = []
    while body is not None:
        response = client.post(url, json=body)
        response.raise_for_status()
        page = response.json()
        items.extend(_parse_item(feature) for feature in page["features"])
        next_links = [link for link in page.get("links", []) if link.get("rel") == "next"]
        body = next_links[0].get("body") if next_links else None
        url = next_links[0]["href"] if next_links else url
    tile_items = [item for item in items if item.mgrs_tile == query.mgrs_tile]
    return sorted(tile_items, key=lambda item: (item.acquired, item.item_id))


def fetch_token(client: httpx.Client, token_url: str) -> str:
    """Request a SAS token for the Sentinel-2 L2A blob container."""
    response = client.get(token_url)
    response.raise_for_status()
    token: str = response.json()["token"]
    return token


def sign(href: str, token: str) -> str:
    """Append a SAS token to a blob URL."""
    return f"{href}?{token}"
