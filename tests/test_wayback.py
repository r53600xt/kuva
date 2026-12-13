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


def test_understands_wayback_links():
    from kuva.wayback import Capture, parse_wayback_link, spread, window
    cal = parse_wayback_link("https://web.archive.org/web/*/old.example/gallery")
    assert (cal.calendar, cal.target, cal.match, cal.host) == (True, "old.example/gallery", "exact", "old.example")
    year = parse_wayback_link("https://web.archive.org/web/2009*/http://old.example/")
    assert (year.year, year.target) == ("2009", "http://old.example/")
    assert window("2009", "2008-06-01", None) == ("2009-01-01", "2009-12-31")
    assert window("2009", "2009-03-01", "2009-05-01") == ("2009-03-01", "2009-05-01")
    assert parse_wayback_link("https://web.archive.org/web/*/old.example/*").match == "prefix"
    snap = parse_wayback_link("https://web.archive.org/web/20090314092653/http://old.example/")
    assert (snap.calendar, snap.timestamp) == (False, "20090314092653")
    assert parse_wayback_link("https://old.example/web/2009*/x") is None
    caps = [Capture(str(20000101000000 + i * 1000000), "x") for i in range(100)]
    picked = spread(caps, 5)
    assert len(picked) == 5 and picked[0] == caps[0] and picked[-1] == caps[-1]
    assert spread(caps[:3], 5) == caps[:3]


async def test_calendar_link_spreads_snapshots_and_follows_links_inside_the_archive(env):
    from kuva.wayback import cdx_snapshots_url
    settings, db, thumbs, emb = env
    days = [f"2009{m:02d}15120000" for m in range(1, 13)]
    cdx = json.dumps([["timestamp", "original"]] + [[d, "http://old.example/"] for d in days]).encode()
    home = b'''<html><body><a href="/gallery">gallery</a><a href="http://other.example/x">other</a>
               <a href="/gallery">again</a></body></html>'''
    gallery = b'<html><body><img src="/pics/red.jpg"></body></html>'
    routes = {
        "https://web.archive.org/robots.txt": ("text/plain", b"", {}),
        cdx_snapshots_url("http://old.example/", "2009-01-01", "2009-06-30"): ("application/json", cdx, {}),
        # The archive answers a link with the copy nearest in time.
        "https://web.archive.org/web/20090315120000id_/http://old.example/gallery":
            ("text/html", b"", {}),
        "https://web.archive.org/web/20090520080000id_/http://old.example/gallery": ("text/html", gallery, {}),
        "https://web.archive.org/web/20090520080000im_/http://old.example/pics/red.jpg":
            ("image/jpeg", make_image(), {}),
    }
    for d in days:
        routes[f"https://web.archive.org/web/{d}id_/http://old.example/"] = ("text/html", home, {})

    def handler(request):
        u = str(request.url)
        if u == "https://web.archive.org/web/20090315120000id_/http://old.example/gallery":
            web.requests.append(u)
            return httpx.Response(302, headers={
                "location": "https://web.archive.org/web/20090520080000id_/http://old.example/gallery"})
        return web.handler(request)
    web = FakeWeb(routes)
    # Only the calendar's year, and of that only January to June.
    job = CrawlJob(seeds=["https://web.archive.org/web/2009*/http://old.example/"],
                   wayback_from="2008-01-01", wayback_to="2009-06-30", wayback_snapshots=3, max_depth=2)
    cdx_url = cdx_snapshots_url("http://old.example/", "2009-01-01", "2009-06-30")
    routes[cdx_url] = ("application/json",
                       json.dumps([["timestamp", "original"]] + [[d, "http://old.example/"] for d in days[:6]]).encode(), {})
    st = await Crawler(db, thumbs, emb, settings, transport=httpx.MockTransport(handler)).run(job)
    assert st.state == "finished"
    assert "collapse=timestamp%3A8" in cdx_url and "matchType=exact" in cdx_url
    homes = [u for u in web.requests if u.endswith("id_/http://old.example/")]
    assert sorted(homes) == [f"https://web.archive.org/web/{d}id_/http://old.example/" for d in
                             ("20090115120000", "20090315120000", "20090615120000")]
    # The calendar link itself (a JavaScript page) is never fetched.
    assert not any("2009*" in u for u in web.requests)
    # Links stay in the archive, on the same site, once per page and month.
    assert not any("other.example" in u for u in web.requests)
    assert sum("/gallery" in u and "20090315" in u for u in web.requests) == 1
    rows = list(db.get_images([1]).values())
    assert rows[0].url == "https://web.archive.org/web/20090520080000im_/http://old.example/pics/red.jpg"
    assert rows[0].page_url == "https://web.archive.org/web/20090520080000/http://old.example/gallery"
    assert (rows[0].published, rows[0].date_source) == ("2009-05-20", "wayback")


async def test_snapshot_link_as_start_address(env):
    settings, db, thumbs, emb = env
    ts = "20090314092653"
    page = b'<html><body><img src="/a.jpg"></body></html>'
    web = FakeWeb({
        "https://web.archive.org/robots.txt": ("text/plain", b"", {}),
        f"https://web.archive.org/web/{ts}id_/http://old.example/": ("text/html", page, {}),
        f"https://web.archive.org/web/{ts}im_/http://old.example/a.jpg": ("image/jpeg", make_image(), {}),
    })
    st = await Crawler(db, thumbs, emb, settings, transport=web.transport).run(
        CrawlJob(seeds=[f"https://web.archive.org/web/{ts}/http://old.example/"]))
    assert st.state == "finished" and st.archived_pages == 1
    rows = list(db.get_images([1]).values())
    assert rows[0].published == "2009-03-14"
