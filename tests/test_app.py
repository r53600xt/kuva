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
