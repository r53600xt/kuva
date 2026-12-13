import httpx

from kuva.crawler import Crawler, CrawlJob, registered_domain
from kuva.db import Database
from kuva.storage import ThumbStore

from .conftest import FakeWeb, make_image

RED = make_image((200, 30, 30), "circle")


def dated(d, img):
    meta = f'<meta property="article:published_time" content="{d}">' if d else ""
    return f'<html><head>{meta}</head><body><img src="{img}"></body></html>'.encode()


def test_registered_domain():
    assert registered_domain("www.example.co.uk") == "example.co.uk"
    assert registered_domain("img.blog.example.com") == "example.com"
    assert registered_domain("example.fi") == "example.fi"


async def test_pictures_on_pages_outside_the_dates_are_skipped(env, tmp_path):
    settings, db, thumbs, emb = env
    links = '<a href="/old">a</a><a href="/in">b</a><a href="/new">c</a><a href="/nodate">d</a>'
    web = FakeWeb({
        "https://ex.com/": ("text/html", links.encode(), {}),
        "https://ex.com/old": ("text/html", dated("2001-05-01", "/1.jpg"), {}),
        "https://ex.com/in": ("text/html", dated("2010-05-01", "/2.jpg"), {}),
        "https://ex.com/new": ("text/html", dated("2023-05-01", "/3.jpg"), {}),
        "https://ex.com/nodate": ("text/html", dated(None, "/4.jpg"), {}),
        **{f"https://ex.com/{i}.jpg": ("image/jpeg", RED, {}) for i in range(1, 5)},
    })
    st = await Crawler(db, thumbs, emb, settings, transport=web.transport).run(
        CrawlJob(seeds=["https://ex.com/"], date_from="2005-01-01", date_to="2015-12-31"))
    assert "https://ex.com/1.jpg" not in web.requests and "https://ex.com/3.jpg" not in web.requests
    assert {"https://ex.com/2.jpg", "https://ex.com/4.jpg"} <= set(web.requests)
    assert st.skipped_by_date == 2

    strict = FakeWeb(web.routes)
    await Crawler(Database(tmp_path / "x.sqlite"), ThumbStore(tmp_path / "t"), emb, settings,
                  transport=strict.transport).run(
        CrawlJob(seeds=["https://ex.com/"], date_from="2005-01-01", date_to="2015-12-31", keep_undated=False))
    assert "https://ex.com/4.jpg" not in strict.requests  # undated page skipped when asked
    assert "https://ex.com/2.jpg" in strict.requests


async def test_sites_registered_after_the_dates_are_skipped(env):
    settings, db, thumbs, emb = env
    rdap = {"newsite.com": "2020-03-01T00:00:00Z", "oldsite.com": "1999-01-01T00:00:00Z"}
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requests.append(url)
        if request.url.host == "rdap.org":
            dom = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(200, json={"events": [{"eventAction": "registration", "eventDate": rdap[dom]}]})
        if request.url.path == "/":
            return httpx.Response(200, html='<img src="/a.jpg">')
        if request.url.path == "/a.jpg":
            return httpx.Response(200, content=RED, headers={"content-type": "image/jpeg"})
        return httpx.Response(404)

    st = await Crawler(db, thumbs, emb, settings, transport=httpx.MockTransport(handler)).run(
        CrawlJob(seeds=["https://www.newsite.com/", "https://oldsite.com/"], date_to="2015-12-31"))
    assert st.sites_too_new == 1
    assert not any("newsite.com/" in u and "rdap" not in u for u in requests)
    assert "https://oldsite.com/a.jpg" in requests
