import io

import httpx
import pytest
from PIL import Image, ImageDraw

from kuva.config import Settings
from kuva.db import Database
from kuva.embed import HashEmbedder
from kuva.storage import ThumbStore


def make_image(color=(200, 30, 30), shape="circle", size=300) -> bytes:
    im = Image.new("RGB", (size, size), (240, 240, 240))
    d = ImageDraw.Draw(im)
    if shape == "circle":
        m = size // 7
        d.ellipse((m, m, size - m, size - m), fill=color)
    else:
        d.rectangle((10, 120, size - 10, size - 120), fill=color)
    buf = io.BytesIO()
    im.save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def env(tmp_path):
    settings = Settings(per_host_delay_s=0.0, max_concurrency=4, similarity_threshold=0.9)
    db = Database(tmp_path / "index.sqlite")
    thumbs = ThumbStore(tmp_path / "thumbs")
    return settings, db, thumbs, HashEmbedder()


class FakeWeb:
    """A tiny in-memory website for the crawler to crawl."""

    def __init__(self, routes: dict[str, tuple[str, bytes, dict]]):
        self.routes = routes
        self.requests: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requests.append(url)
        if url in self.routes:
            ctype, body, headers = self.routes[url]
            return httpx.Response(200, content=body, headers={"content-type": ctype, **headers})
        return httpx.Response(404)

    @property
    def transport(self):
        return httpx.MockTransport(self.handler)
