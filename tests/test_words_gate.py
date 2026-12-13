import io

import numpy as np
from PIL import Image

from kuva.crawler import Crawler, CrawlJob, Target
from kuva.embed import HashEmbedder
from kuva.match import fingerprint
from kuva.search import Query, SearchIndex
from kuva.words import WordGate

from .conftest import FakeWeb, make_image

RED_CIRCLE = make_image((200, 30, 30), "circle")
RED_BAR = make_image((200, 30, 30), "bar")
BLUE_BAR = make_image((30, 30, 200), "bar")


class Words(HashEmbedder):
    """Test stand-in with one 'redness' dimension, so 'a photo of red thing' means red."""

    dim = HashEmbedder.dim + 1

    def embed_images(self, images):
        layout = super().embed_images(images) * 0.5
        red = [(np.asarray(im.convert("RGB"), np.float32)[..., 0].mean()
                - np.asarray(im.convert("RGB"), np.float32)[..., 2].mean()) / 255 * 3 for im in images]
        m = np.hstack([np.array(red, np.float32)[:, None], layout])
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    def embed_text(self, text):
        if text == "a photo of red thing":
            v = np.zeros(self.dim, np.float32)
            v[0] = 1.0
            return v
        rng = np.random.default_rng(abs(hash(text)) % 2**32)
        v = rng.standard_normal(self.dim).astype(np.float32)
        v[0] = 0.0
        return v / np.linalg.norm(v)


def add(db, thumbs, emb, url, data):
    im = Image.open(io.BytesIO(data))
    rel, n = thumbs.save(url, im)
    db.add_image(url=url, page_url="https://x/", page_title=None, alt=None, width=300, height=300,
                 phash="0" * 16, embedding=emb.embed_images([im])[0], published=None, date_source=None,
                 thumb_path=rel, nbytes=n, visual=emb.embed_visual([im])[0])


def test_words_decide_what_counts_and_the_picture_ranks(env):
    settings, db, thumbs, _ = env
    emb = Words()
    for name, data in (("redcircle", RED_CIRCLE), ("redbar", RED_BAR), ("bluebar", BLUE_BAR)):
        add(db, thumbs, emb, f"https://x/{name}.jpg", data)
    gate = WordGate(emb, "red thing", rank=1)
    ref = Image.open(io.BytesIO(BLUE_BAR))
    res = SearchIndex(db).search(Query(fp=fingerprint(emb, ref), gate=gate))
    urls = [r.url for r in res]
    # The blue bar looks most like the search picture, but it isn't red, so it's out.
    assert "https://x/bluebar.jpg" not in urls
    # Of the red pictures, the one shaped like the search picture comes first.
    assert urls == ["https://x/redbar.jpg", "https://x/redcircle.jpg"]
    # Words alone: only red pictures.
    assert {r.url for r in SearchIndex(db).search(Query(gate=gate))} == set(urls)


async def test_hunts_keep_only_pictures_that_show_the_words(env):
    settings, db, thumbs, _ = env
    emb = Words()
    web = FakeWeb({
        "https://ex.com/": ("text/html", b'<img src="/red.jpg"><img src="/blue.jpg">', {}),
        "https://ex.com/red.jpg": ("image/jpeg", RED_BAR, {}),
        "https://ex.com/blue.jpg": ("image/jpeg", BLUE_BAR, {}),
    })
    ref = Image.open(io.BytesIO(RED_CIRCLE))
    target = Target(fp=fingerprint(emb, ref), threshold=0.0, gate=WordGate(emb, "red thing", rank=1))
    st = await Crawler(db, thumbs, emb, settings, transport=web.transport).run(
        CrawlJob(seeds=["https://ex.com/"], target=target))
    found = {r.url for r in db.get_images(st.match_ids).values()}
    assert "https://ex.com/red.jpg" in found
    assert "https://ex.com/blue.jpg" not in found
