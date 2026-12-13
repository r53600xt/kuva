import json

import httpx
import pytest

import kuva.crawler as crawler_mod
from kuva.crawler import Crawler, CrawlJob
from kuva.wayback import archived_url, cdx_query_url, parse_archive_url, parse_cdx

from .conftest import FakeWeb, make_image


@pytest.fixture(autouse=True)
def fast_archive(monkeypatch):
    monkeypatch.setattr(crawler_mod, "ARCHIVE_DELAY_S", 0.0)


def test_helpers():
    q = cdx_query_url("https://old.example/", "2010-01-01", "2012-12-31", 50)
    assert "url=old.example" in q and "from=20100101" in q and "to=20121231" in q
    assert "matchType=domain" in q and "collapse=urlkey" in q
    caps = parse_cdx([["timestamp", "original"], ["20110203040506", "http://old.example/a"]])
    assert caps[0].date == "2011-02-03"
    assert caps[0].raw_url == "https://web.archive.org/web/20110203040506id_/http://old.example/a"
    assert parse_archive_url(caps[0].raw_url) == ("20110203040506", "http://old.example/a")
    assert parse_cdx([]) == []


async def test_crawls_archived_copies_with_capture_dates(env):
    settings, db, thumbs, emb = env
    ts = "20110203040506"
    page = b'<html><head><title>Old</title></head><body><img src="/pic.jpg" alt="old pic"><a href="/x">x</a></body></html>'
    cdx = json.dumps([["timestamp", "original"], [ts, "http://old.example/"]]).encode()
    web = FakeWeb({
        "https://web.archive.org/robots.txt": ("text/plain", b"", {}),
        cdx_query_url("https://old.example/", "2010-01-01", "2012-12-31", 2000): ("application/json", cdx, {}),
        archived_url(ts, "http://old.example/", "id_"): ("text/html", page, {}),
        archived_url(ts, "http://old.example/pic.jpg", "im_"): ("image/jpeg", make_image(), {}),
    })
    job = CrawlJob(seeds=["https://old.example/"], use_wayback=True,
                   wayback_from="2010-01-01", wayback_to="2012-12-31")
    st = await Crawler(db, thumbs, emb, settings, transport=web.transport).run(job)
    assert st.state == "finished" and st.archived_pages == 1
    rows = list(db.get_images([1]).values())
    assert rows[0].url == "https://web.archive.org/web/20110203040506im_/http://old.example/pic.jpg"
    assert rows[0].page_url == "https://web.archive.org/web/20110203040506/http://old.example/"
    assert (rows[0].published, rows[0].date_source) == ("2011-02-03", "wayback")
    # Links inside archived pages are not followed; the archive listing decides.
    assert not any(u.endswith("/x") for u in web.requests)


async def test_backs_off_when_throttled(env):
    settings, db, thumbs, emb = env
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(429, headers={"retry-after": "120"})
    c = Crawler(db, thumbs, emb, settings, transport=httpx.MockTransport(handler))
    st = await c.run(CrawlJob(seeds=["https://busy.example/"]))
    assert st.throttled == 1
    assert c._host_next["busy.example"] > 0
