import io

from fastapi.testclient import TestClient
from PIL import Image

from kuva.app import Kuva, create_app
from kuva.crawler import Crawler, CrawlJob, Target
from kuva.embed import HashEmbedder
from kuva.match import fingerprint

from .conftest import FakeWeb, make_image
from .test_precision import jpeg, photo


def test_matching_test_reports_each_edited_copy(tmp_path):
    kuva = Kuva(tmp_path, embedder=HashEmbedder())
    client = TestClient(create_app(kuva))
    r = client.post("/api/diagnose", files={"image": ("q.jpg", jpeg(photo(2)), "image/jpeg")})
    assert r.status_code == 200
    d = r.json()
    assert d["copies_tested"] == 10 and len(d["copies"]) == 10
    assert d["index"]["images"] == 0 and d["visual_model_on"] is True
    # Simple edits of the picture itself must be recognised.
    by = {c["edit"]: c for c in d["copies"]}
    for name in ("Smaller (30% size)", "Heavily compressed", "Mirrored"):
        assert by[name]["matched"], name
    assert "SerpApi" in d["verdict"] or d["copies_found"] < 8


async def test_hunt_reports_closest_pictures_and_their_sources(env, tmp_path):
    settings, db, thumbs, emb = env
    ref = photo(1)
    web = FakeWeb({
        "https://lens.example/p": ("text/html", b'<img src="/near.jpg"><img src="/far.jpg">', {}),
        "https://words.example/p": ("text/html", b'<img src="/x.jpg">', {}),
        "https://lens.example/near.jpg": ("image/jpeg", jpeg(ref.resize((300, 300))), {}),
        "https://lens.example/far.jpg": ("image/jpeg", jpeg(photo(9)), {}),
        "https://words.example/x.jpg": ("image/jpeg", make_image((30, 30, 200), "bar"), {}),
    })
    target = Target(fp=fingerprint(emb, ref), threshold=0.95)
    st = await Crawler(db, thumbs, emb, settings, transport=web.transport).run(CrawlJob(
        seeds=["https://lens.example/p", "https://words.example/p"], target=target, follow_other_sites=True,
        seed_sources={"https://lens.example/p": "Google Lens", "https://words.example/p": "Openverse"}))
    assert st.sources["Google Lens"]["matches"] == 1 and st.sources["Google Lens"]["images"] == 2
    assert st.sources["Openverse"]["matches"] == 0 and st.sources["Openverse"]["pages"] == 1
    assert len(st.closest) == 3 and st.closest[0][0] == 1.0  # the copy, scored as the same picture
    assert sum(st.score_buckets.values()) == 3
