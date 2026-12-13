import io

import httpx
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageEnhance

from kuva.app import Kuva, create_app, crop_to
from kuva.crawler import Crawler, CrawlJob, Target
from kuva.embed import HashEmbedder
from kuva.match import FINGERPRINT_VERSION, fingerprint, picture_score
from kuva.search import Query, SearchIndex

from .conftest import FakeWeb, make_image


def jpeg(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "JPEG")
    return buf.getvalue()


def photo(seed=1, size=400) -> Image.Image:
    """A photo-like picture with structure everywhere, so crops and edits are realistic."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    im = Image.fromarray(base).resize((size, size), Image.BICUBIC)
    return im


def test_visual_score_is_put_on_clips_scale_and_falls_back():
    clip = np.array([0.8, 0.8], dtype=np.float32)
    vis = np.array([0.9, np.nan], dtype=np.float32)
    s = picture_score(clip, vis)
    assert s[1] == np.float32(0.8)          # not re-indexed yet: CLIP alone
    assert s[0] > 0.8                         # looks alike: counts more than CLIP alone
    assert picture_score(clip, np.array([0.2, 0.2]))[0] < 0.7  # same subject, looks different


async def test_hunt_finds_cropped_resized_and_recoloured_copies(env):
    settings, db, thumbs, emb = env
    ref = photo(1)
    cropped = ref.crop((40, 40, 360, 360)).resize((250, 250))
    recoloured = ImageEnhance.Color(ImageEnhance.Brightness(ref).enhance(1.25)).enhance(0.4)
    other = photo(7)
    page = b"""<html><body><img src="/crop.jpg"><img src="/recol.jpg"><img src="/other.jpg"></body></html>"""
    web = FakeWeb({
        "https://ex.com/": ("text/html", page, {}),
        "https://ex.com/crop.jpg": ("image/jpeg", jpeg(cropped), {}),
        "https://ex.com/recol.jpg": ("image/jpeg", jpeg(recoloured), {}),
        "https://ex.com/other.jpg": ("image/jpeg", jpeg(other), {}),
    })
    target = Target(fp=fingerprint(emb, ref), threshold=0.99)  # only near copies can pass
    st = await Crawler(db, thumbs, emb, settings, transport=web.transport).run(
        CrawlJob(seeds=["https://ex.com/"], target=target))
    found = {r.url for r in db.get_images(st.match_ids).values()}
    assert found == {"https://ex.com/crop.jpg", "https://ex.com/recol.jpg"}

    res = SearchIndex(db).search(Query(fp=fingerprint(emb, ref), min_similarity=0.99))
    assert {r.url for r in res if r.exact} == found


async def test_links_from_close_pages_are_followed_first(env):
    settings, db, thumbs, emb = env
    settings.max_concurrency = 1
    red, blue = make_image((200, 30, 30), "circle"), make_image((30, 30, 200), "bar")
    web = FakeWeb({
        "https://ex.com/": ("text/html", b'<a href="/b">b</a><a href="/a">a</a>', {}),
        "https://ex.com/b": ("text/html", b'<img src="/blue.jpg"><a href="/b2">more</a>', {}),
        "https://ex.com/a": ("text/html", b'<img src="/red.jpg"><a href="/a2">more</a>', {}),
        "https://ex.com/a2": ("text/html", b"<p>x</p>", {}),
        "https://ex.com/b2": ("text/html", b"<p>x</p>", {}),
        "https://ex.com/blue.jpg": ("image/jpeg", blue, {}),
        "https://ex.com/red.jpg": ("image/jpeg", red, {}),
    })
    ref = Image.open(io.BytesIO(red))
    target = Target(fp=fingerprint(emb, ref), threshold=0.9)
    await Crawler(db, thumbs, emb, settings, transport=web.transport).run(
        CrawlJob(seeds=["https://ex.com/"], target=target))
    pages = [u for u in web.requests if u.endswith(("/a2", "/b2"))]
    assert pages == ["https://ex.com/a2", "https://ex.com/b2"]


def test_crop_box_is_used_for_the_search(tmp_path):
    im = Image.new("RGB", (200, 100), (255, 255, 255))
    assert crop_to(im, "0.5,0,1,1").size == (100, 100)
    assert crop_to(im, "nonsense").size == (200, 100)
    assert crop_to(im, "0.5,0.5,0.5,0.5").size == (200, 100)  # empty box: whole picture

    kuva = Kuva(tmp_path, embedder=HashEmbedder())
    for name, data in (("red", make_image((200, 30, 30), "circle")), ("blue", make_image((30, 30, 200), "bar"))):
        pic = Image.open(io.BytesIO(data))
        rel, n = kuva.thumbs.save(f"https://x/{name}.jpg", pic)
        kuva.db.add_image(url=f"https://x/{name}.jpg", page_url="https://x/", page_title=None, alt=None,
                          width=300, height=300, phash="0" * 16, embedding=kuva.embedder.embed_images([pic])[0],
                          published=None, date_source=None, thumb_path=rel, nbytes=n)
    client = TestClient(create_app(kuva))
    both = Image.new("RGB", (400, 200), (240, 240, 240))
    both.paste(Image.open(io.BytesIO(make_image((200, 30, 30), "circle"))).resize((200, 200)), (0, 0))
    both.paste(Image.open(io.BytesIO(make_image((30, 30, 200), "bar"))).resize((200, 200)), (200, 0))
    r = client.post("/api/search", files={"image": ("q.jpg", jpeg(both), "image/jpeg")},
                    data={"crop": "0,0,0.5,1", "similar_only": "false"})
    assert r.json()["results"][0]["url"] == "https://x/red.jpg"
    r = client.post("/api/search", files={"image": ("q.jpg", jpeg(both), "image/jpeg")},
                    data={"crop": "0.5,0,1,1", "similar_only": "false"})
    assert r.json()["results"][0]["url"] == "https://x/blue.jpg"


async def test_older_images_get_the_new_fingerprints_from_thumbnails(tmp_path):
    kuva = Kuva(tmp_path, embedder=HashEmbedder())
    im = photo(3)
    rel, n = kuva.thumbs.save("https://x/a.jpg", im)
    kuva.db.add_image(url="https://x/a.jpg", page_url="https://x/", page_title=None, alt=None, width=400,
                      height=400, phash="0" * 16, embedding=kuva.embedder.embed_images([im])[0],
                      published=None, date_source=None, thumb_path=rel, nbytes=n)
    assert kuva.db.count_outdated(FINGERPRINT_VERSION) == 1
    await kuva.update_old_fingerprints()
    assert kuva.db.count_outdated(FINGERPRINT_VERSION) == 0
    m = kuva.db.all_embeddings()
    assert m.visual is not None and not np.isnan(m.visual[0]).any() and m.dhashes[0]
    assert kuva.reindex == {"left": 0, "done": 1, "running": False}


def test_search_defaults_are_strict(tmp_path):
    kuva = Kuva(tmp_path, embedder=HashEmbedder())
    client = TestClient(create_app(kuva))
    html = client.get("/").text
    assert 'name="similar_only" checked' in html and 'value="80" id="weight"' in html
