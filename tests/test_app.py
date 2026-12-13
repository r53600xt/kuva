import time

from fastapi.testclient import TestClient

from kuva.app import Kuva, create_app
from kuva.embed import HashEmbedder

from .conftest import make_image


def test_settings_and_search_endpoints(tmp_path):
    kuva = Kuva(tmp_path, embedder=HashEmbedder())
    client = TestClient(create_app(kuva))
    r = client.post("/api/settings", json={"shared_cap_mb": 1234, "serpapi_key": "abc"})
    assert r.status_code == 200
    s = r.json()["settings"]
    assert s["shared_cap_mb"] == 1234 and s["serpapi_key"] == "set"
    # Saving the masked value must not overwrite the real key.
    client.post("/api/settings", json={"serpapi_key": "set"})
    assert kuva.settings.serpapi_key == "abc"
    assert (tmp_path / "settings.json").exists()

    r = client.post("/api/search", files={"image": ("q.jpg", make_image(), "image/jpeg")}, data={"limit": "10"})
    assert r.status_code == 200 and r.json()["count"] == 0
    r = client.post("/api/search", files={"image": ("q.txt", b"nope", "text/plain")})
    assert r.status_code == 400
    assert client.get("/").status_code == 200


def test_crawl_needs_seeds(tmp_path):
    client = TestClient(create_app(Kuva(tmp_path, embedder=HashEmbedder())))
    assert client.post("/api/crawl", json={"seeds": []}).status_code == 400


def test_delete_images_removes_rows_and_thumbnails(tmp_path):
    import io

    from PIL import Image

    from kuva.storage import perceptual_hash

    kuva = Kuva(tmp_path, embedder=HashEmbedder())
    im = Image.open(io.BytesIO(make_image()))
    rel, n = kuva.thumbs.save("https://x/a.jpg", im)
    img_id = kuva.db.add_image(url="https://x/a.jpg", page_url="https://x/", page_title=None, alt=None,
                               width=300, height=300, phash=perceptual_hash(im),
                               embedding=kuva.embedder.embed_images([im])[0], published=None,
                               date_source=None, thumb_path=rel, nbytes=n)
    kuva.crawler.status.match_ids = [img_id]
    client = TestClient(create_app(kuva))
    r = client.post("/api/images/delete", json={"ids": [img_id, 999]})
    assert r.json() == {"deleted": 1, "indexed": 0}
    assert not (kuva.thumbs.root / rel).exists()
    assert kuva.crawler.status.match_ids == []


def test_any_concurrency_value_is_accepted(tmp_path):
    client = TestClient(create_app(Kuva(tmp_path, embedder=HashEmbedder())))
    r = client.post("/api/settings", json={"max_concurrency": 1000})
    assert r.json()["settings"]["max_concurrency"] == 1000


def test_browse_endpoint_pages(tmp_path):
    client = TestClient(create_app(Kuva(tmp_path, embedder=HashEmbedder())))
    r = client.post("/api/search", data={"offset": "0", "page_size": "500"})
    body = r.json()
    assert r.status_code == 200 and body["total"] == 0 and body["page_size"] == 200


def test_page_shows_version_and_is_not_cached(tmp_path):
    from kuva import __version__
    client = TestClient(create_app(Kuva(tmp_path, embedder=HashEmbedder())))
    r = client.get("/")
    assert f"version {__version__}" in r.text and r.headers["cache-control"] == "no-store"


def test_keys_are_saved_whole_and_shown_by_their_last_characters(tmp_path):
    kuva = Kuva(tmp_path, embedder=HashEmbedder())
    client = TestClient(create_app(kuva))
    key = "0123456789abcdef" * 4
    client.post("/api/settings", json={"serpapi_key": f"  {key}\n"})
    assert kuva.settings.serpapi_key == key
    d = client.get("/api/settings").json()
    assert d["key_hints"]["serpapi_key"] == {"length": 64, "ends": "cdef"}
    assert key not in str(d)  # the key itself never goes back to the page
    client.post("/api/settings", json={"shared_cap_mb": 5000})  # other settings leave the key alone
    assert kuva.settings.serpapi_key == key
    client.post("/api/settings", json={"serpapi_key": ""})  # Remove
    assert kuva.settings.serpapi_key == ""


def test_key_saved_with_the_old_placeholder_in_front_is_repaired(tmp_path):
    import json
    key = "ab12" * 16
    (tmp_path / "settings.json").write_text(json.dumps({"serpapi_key": "set" + key, "brave_key": "setBSAx"}))
    kuva = Kuva(tmp_path, embedder=HashEmbedder())
    assert kuva.settings.serpapi_key == key
    assert kuva.settings.brave_key == "setBSAx"  # unknown format: left alone


async def test_errors_never_show_keys():
    import httpx

    from kuva.config import Settings
    from kuva.seeds import explain
    s = Settings(serpapi_key="secretkey123")
    req = httpx.Request("GET", "https://serpapi.com/search?engine=x&api_key=secretkey123")
    err = httpx.HTTPStatusError("Client error '401' for url 'https://serpapi.com/search?api_key=secretkey123'",
                                request=req, response=httpx.Response(401, request=req))
    assert "secretkey123" not in explain(err, s) and "did not accept the key" in explain(err, s)
    assert "secretkey123" not in explain(RuntimeError("bad key secretkey123"), s)
