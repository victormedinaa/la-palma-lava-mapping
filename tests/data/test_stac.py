import json
from datetime import UTC, datetime

import httpx

from fractal_transunet.data.stac import SceneQuery, fetch_token, search_scenes, sign

QUERY = SceneQuery(
    search_url="https://stac.example/search",
    collection="sentinel-2-l2a",
    bbox=(-17.95, 28.55, -17.83, 28.66),
    start="2021-09-01",
    end="2021-12-31",
    mgrs_tile="27RYM",
)


def item(item_id, when, tile):
    return {
        "id": item_id,
        "properties": {
            "datetime": when,
            "s2:mgrs_tile": tile,
            "s2:processing_baseline": "03.00",
            "eo:cloud_cover": 5.0,
        },
        "assets": {"B04": {"href": f"https://blob.example/{item_id}/B04.tif"}},
    }


def test_search_follows_next_link_filters_tile_and_sorts():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if body.get("token") == "page2":
            return httpx.Response(
                200, json={"features": [item("a", "2021-09-05T12:03:19Z", "27RYM")], "links": []}
            )
        page = {
            "features": [
                item("c", "2021-10-05T12:03:19Z", "27RYM"),
                item("b", "2021-09-10T12:03:19Z", "28RBS"),
            ],
            "links": [
                {
                    "rel": "next",
                    "href": "https://stac.example/search",
                    "body": {**body, "token": "page2"},
                }
            ],
        }
        return httpx.Response(200, json=page)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    scenes = search_scenes(client, QUERY)
    assert [scene.item_id for scene in scenes] == ["a", "c"]
    assert scenes[0].acquired == datetime(2021, 9, 5, 12, 3, 19, tzinfo=UTC)
    assert bodies[0]["collections"] == ["sentinel-2-l2a"]
    assert bodies[0]["datetime"] == "2021-09-01T00:00:00Z/2021-12-31T23:59:59Z"
    assert len(bodies) == 2


def test_token_and_signing():
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"token": "sv=1&sig=x"})
        )
    )
    token = fetch_token(client, "https://token.example")
    assert sign("https://blob.example/a.tif", token) == "https://blob.example/a.tif?sv=1&sig=x"
