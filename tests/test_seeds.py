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
            if url.params.get("type") == "exact_matches":
                return httpx.Response(200, json={"exact_matches": [{"link": "https://c.example/same"}]})
            return httpx.Response(200, json={
                "visual_matches": [{"link": "https://a.example/p1", "image": "https://a.example/full.jpg"},
                                   {"link": "https://b.example/p2"}]})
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
        if url.host == "www.flickr.com" and url.path.startswith("/services/feeds"):
            return httpx.Response(200, json={"items": [
                {"link": "https://www.flickr.com/photos/f/5/", "title": "barn",
                 "media": {"m": "https://live.staticflickr.com/1/5_abc_m.jpg"}, "published": "2019-04-01T10:00:00Z"}]})
        if url.host == "www.flickr.com":
            assert url.params["min_upload_date"] == "2010-01-01"
            assert "url_l" in url.params["extras"]
            return httpx.Response(200, json={"stat": "ok", "photos": {"photo": [
                {"owner": "o1", "id": "9", "url_l": "https://live.staticflickr.com/9_l.jpg", "dateupload": "1400000000"}]}})
        if url.host == "naverapihub.apigw.ntruss.com":
            assert request.headers["X-NCP-APIGW-API-KEY-ID"] == "nid"
            return httpx.Response(200, json={"items": [
                {"link": "https://blog.naver.com/seoulpics/2233", "postdate": "20170605"},
                {"link": "https://blog.naver.com/old/1", "postdate": "20050101"}]})
        if url.host == "api.tumblr.com":
            assert url.params["api_key"] == "tk"
            if url.params.get("before"):
                return httpx.Response(200, json={"response": []})
            return httpx.Response(200, json={"response": [
                {"blog_name": "oldcars", "post_url": "https://oldcars.tumblr.com/post/1", "timestamp": 1500000000,
                 "photos": [{"original_size": {"url": "https://64.media.tumblr.com/a/s1280/1.jpg"}}]},
                {"blog_name": "oldcars", "post_url": "https://oldcars.tumblr.com/post/2", "timestamp": 1300000000,
                 "content": [{"type": "image", "media": [{"url": "https://64.media.tumblr.com/b/small.jpg", "width": 100},
                                                        {"url": "https://64.media.tumblr.com/b/big.jpg", "width": 1280}]}]}]})
        return httpx.Response(404)
    return httpx.MockTransport(handler)


async def test_start_points_from_all_sources():
    calls = []
    im = Image.open(io.BytesIO(make_image()))
    sp = await find_start_points(
        embedder=HashEmbedder(), settings=Settings(serpapi_key="k", brave_key="bk", mojeek_key="mk",
                                                    flickr_key="fk", tumblr_key="tk",
                                                    naver_client_id="nid", naver_client_secret="ns"),
        image=im, words=None, keyword="circle", date_from="2010-01-01", date_to=None, transport=fake_apis(calls))
    assert sp.urls[0] == "https://c.example/same"  # exact matches first
    lens_pictures = [d for d in sp.direct if d.source == "Google Lens"]
    assert [(d.image_url, d.page_url) for d in lens_pictures] == [("https://a.example/full.jpg", "https://a.example/p1")]
    assert sp.counts() == {"Google Lens": 4, "Google Images": 1, "Brave Search": 2, "Mojeek": 1, "Flickr": 1,
                           "Tumblr": 3, "Naver Blog": 2, "Openverse": 1, "Wikimedia Commons": 1, "Internet Archive": 1,
                           "Marginalia": 1}
    # Flickr pages are off limits to crawlers, so Flickr comes back as pictures with their pages.
    assert not any("flickr.com" in u for u in sp.urls)
    flickr = {d.image_url: d for d in sp.direct}
    assert flickr["https://live.staticflickr.com/9_l.jpg"].published == "2014-05-13"
    assert flickr["https://live.staticflickr.com/1.jpg"].page_url == "https://www.flickr.com/photos/a/1/"
    # Tumblr: pictures from matching posts, plus the blog's feed to crawl further.
    assert "https://oldcars.tumblr.com/rss" in sp.urls
    assert "https://64.media.tumblr.com/b/big.jpg" in flickr
    assert flickr["https://64.media.tumblr.com/a/s1280/1.jpg"].published == "2017-07-14"
    # Naver: the post's mobile page with its date, and the blog's feed; the 2005 post is outside the dates.
    assert sp.dates["https://m.blog.naver.com/seoulpics/2233"] == "2017-06-05"
    assert "https://rss.blog.naver.com/seoulpics.xml" in sp.urls
    assert not any("/old/" in u for u in sp.urls)
    assert "https://commons.wikimedia.org/wiki/File%3ARed_circle.jpg" in sp.urls
    assert "https://archive.org/details/old-photos" in sp.urls
    assert len(sp.description) == 4 and not sp.notes


async def test_without_key_uses_free_source_and_says_so():
    calls = []
    sp = await find_start_points(
        embedder=HashEmbedder(), settings=Settings(), image=None, words="red barn", keyword=None,
        date_from=None, date_to=None, transport=fake_apis(calls))
    assert sp.counts() == {"Flickr feed": 1, "Openverse": 1, "Wikimedia Commons": 1, "Internet Archive": 1,
                           "Marginalia": 1}
    assert any("SerpApi" in n and "Tumblr" in n for n in sp.notes)
    assert all(c.url.host not in ("serpapi.com", "api.search.brave.com", "api.mojeek.com", "api.tumblr.com")
               for c in calls)
    assert not any(c.url.path == "/services/rest/" for c in calls)
    feed = [d for d in sp.direct if d.source == "Flickr feed"][0]
    assert feed.image_url == "https://live.staticflickr.com/1/5_abc_b.jpg" and feed.published == "2019-04-01"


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
