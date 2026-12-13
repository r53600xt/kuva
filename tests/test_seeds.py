import io
import json

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from kuva.app import Kuva, create_app
from kuva.config import Settings
from kuva.embed import HashEmbedder
from kuva.seeds import _jpeg_under_limit, describe, find_start_points

from .conftest import make_image


def fake_apis(calls):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        url = request.url
        if url.host == "serpapi.com" and url.path == "/image":
            return httpx.Response(200, json={"message": "ok", "image_id": "img123"})
        if url.host == "serpapi.com" and url.params.get("engine") == "google_lens":
            assert url.params["image_id"] == "img123"
            return httpx.Response(200, json={
                "visual_matches": [{"link": "https://a.example/p1"}, {"link": "https://b.example/p2"}],
                "exact_matches": [{"link": "https://c.example/same"}]})
        if url.host == "serpapi.com" and url.params.get("engine") == "google_images":
            assert url.params.get("start_date") == "20100101"
            return httpx.Response(200, json={"images_results": [{"link": "https://a.example/p1"},
                                                                {"link": "https://d.example/x"}]})
        if url.host == "commons.wikimedia.org":
            return httpx.Response(200, json={"query": {"search": [{"title": "File:Red circle.jpg"}]}})
        if url.host == "api.openverse.org":
            return httpx.Response(200, json={"results": [{"foreign_landing_url": "https://www.flickr.com/photos/a/1/",
                                                          "url": "https://live.staticflickr.com/1.jpg"}]})
        if url.host == "archive.org":
            assert "mediatype:image" in url.params["q"]
            return httpx.Response(200, json={"response": {"docs": [{"identifier": "old-photos"}]}})
        if url.host == "api2.marginalia-search.com":
            assert request.headers["API-Key"] == "public"
            return httpx.Response(200, json={"results": [{"url": "https://small.example/page"}]})
        if url.host == "api.search.brave.com":
            assert request.headers["X-Subscription-Token"] == "bk"
            if url.path.endswith("/images/search"):
                return httpx.Response(200, json={"results": [{"url": "https://e.example/img-page"}]})
            assert url.params["freshness"].startswith("2010-01-01to")
            return httpx.Response(200, json={"web": {"results": [{"url": "https://e.example/web"}]}})
        if url.host == "api.mojeek.com":
            assert url.params["since"] == "20100101"
            return httpx.Response(200, json={"response": {"results": [{"url": "https://m.example/x"}]}})
        if url.host == "www.flickr.com":
            assert url.params["min_upload_date"] == "2010-01-01"
            return httpx.Response(200, json={"stat": "ok", "photos": {"photo": [{"owner": "o1", "id": "9"}]}})
        return httpx.Response(404)
    return httpx.MockTransport(handler)


async def test_start_points_from_all_sources():
    calls = []
    im = Image.open(io.BytesIO(make_image()))
    sp = await find_start_points(
        embedder=HashEmbedder(), settings=Settings(serpapi_key="k", brave_key="bk", mojeek_key="mk",
                                                    flickr_key="fk"),
        image=im, words=None, keyword="circle", date_from="2010-01-01", date_to=None, transport=fake_apis(calls))
    assert sp.urls[0] == "https://c.example/same"  # exact matches first
    assert sp.counts() == {"Google Lens": 3, "Google Images": 1, "Brave Search": 2, "Mojeek": 1, "Flickr": 1,
                           "Openverse": 1, "Wikimedia Commons": 1, "Internet Archive": 1, "Marginalia": 1}
    assert "https://commons.wikimedia.org/wiki/File%3ARed_circle.jpg" in sp.urls
    assert "https://archive.org/details/old-photos" in sp.urls
    assert len(sp.description) == 4 and not sp.notes


async def test_without_key_uses_free_source_and_says_so():
    calls = []
    sp = await find_start_points(
        embedder=HashEmbedder(), settings=Settings(), image=None, words="red barn", keyword=None,
        date_from=None, date_to=None, transport=fake_apis(calls))
    assert sp.counts() == {"Openverse": 1, "Wikimedia Commons": 1, "Internet Archive": 1, "Marginalia": 1}
    assert any("SerpApi" in n for n in sp.notes)
    assert all(c.url.host not in ("serpapi.com", "api.search.brave.com", "api.mojeek.com", "www.flickr.com")
               for c in calls)


async def test_a_failing_source_does_not_stop_the_others():
    def handler(request):
        if request.url.host == "api.openverse.org":
            return httpx.Response(500)
        return fake_apis([]).handle_request(request)
    sp = await find_start_points(
        embedder=HashEmbedder(), settings=Settings(), image=None, words="barn", keyword=None,
        date_from=None, date_to=None, transport=httpx.MockTransport(handler))
    assert "Openverse" not in sp.counts() and sp.counts()["Marginalia"] == 1
    assert any(n.startswith("Openverse failed") for n in sp.notes)


def test_upload_stays_under_serpapi_limit():
    big = Image.effect_noise((3000, 3000), 100).convert("RGB")
    assert len(_jpeg_under_limit(big)) <= 500_000


def test_describe_is_cached():
    emb = HashEmbedder()
    im = Image.open(io.BytesIO(make_image()))
    assert describe(emb, im) == describe(emb, im)
    assert emb._concept_vectors.shape[0] > 100


def test_auto_hunt_needs_a_search_first(tmp_path):
    client = TestClient(create_app(Kuva(tmp_path, embedder=HashEmbedder())))
    r = client.post("/api/crawl?use_last_search=true", json={"seeds": []})
    assert r.status_code == 400 and "search first" in r.json()["detail"]
