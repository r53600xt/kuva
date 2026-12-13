import io

from PIL import Image

from kuva.crawler import Crawler, CrawlJob, Target
from kuva.search import Query, SearchIndex
from kuva.storage import enforce_cap, perceptual_hash

from .conftest import FakeWeb, make_image

RED_CIRCLE = make_image((200, 30, 30), "circle")
BLUE_BAR = make_image((30, 30, 200), "bar")
TINY = make_image(size=40)


def site():
    page1 = b"""<html><head><title>Gallery</title>
      <meta property="article:published_time" content="2015-06-01"></head><body>
      <img src="/red.jpg" alt="red circle"><img src="/blue.jpg" alt="blue bar"><img src="/tiny.jpg">
      <a href="/page2">more</a><a href="https://other.org/x">elsewhere</a><a href="/private/secret">no</a>
    </body></html>"""
    page2 = b"""<html><body><img src="/red2.jpg" alt="another red"></body></html>"""
    return FakeWeb({
        "https://ex.com/robots.txt": ("text/plain", b"User-agent: *\nDisallow: /private/\n", {}),
        "https://ex.com/": ("text/html", page1, {}),
        "https://ex.com/page2": ("text/html", page2, {}),
        "https://ex.com/private/secret": ("text/html", b"<html></html>", {}),
        "https://ex.com/red.jpg": ("image/jpeg", RED_CIRCLE, {}),
        "https://ex.com/blue.jpg": ("image/jpeg", BLUE_BAR, {}),
        "https://ex.com/tiny.jpg": ("image/jpeg", TINY, {}),
        "https://ex.com/red2.jpg": ("image/jpeg", RED_CIRCLE, {"last-modified": "Sat, 01 Jan 2022 00:00:00 GMT"}),
        "https://other.org/x": ("text/html", b"<html></html>", {}),
    })


async def test_crawl_indexes_respects_robots_and_stays_on_site(env):
    settings, db, thumbs, emb = env
    web = site()
    st = await Crawler(db, thumbs, emb, settings, transport=web.transport).run(CrawlJob(seeds=["https://ex.com/"]))
    assert st.state == "finished"
    assert db.count() == 3  # tiny image skipped
    assert "https://ex.com/private/secret" not in web.requests
    assert st.blocked_by_robots == 1
    assert not any("other.org" in u for u in web.requests)


async def test_search_by_image_dates_keyword_and_exact(env):
    settings, db, thumbs, emb = env
    await Crawler(db, thumbs, emb, settings, transport=site().transport).run(CrawlJob(seeds=["https://ex.com/"]))
    im = Image.open(io.BytesIO(RED_CIRCLE))
    idx = SearchIndex(db)
    q = Query(vector=emb.embed_images([im])[0], phash=perceptual_hash(im))
    res = idx.search(q)
    assert [r.exact for r in res[:2]] == [True, True]
    assert res[0].similarity > 0.99
    dated = {r.url: (r.published, r.date_source) for r in res}
    assert dated["https://ex.com/red.jpg"] == ("2015-06-01", "page")
    assert dated["https://ex.com/red2.jpg"] == ("2022-01-01", "last-modified")

    in_range = idx.search(Query(vector=q.vector, date_from="2015-01-01", date_to="2016-12-31"))
    assert {r.url for r in in_range} == {"https://ex.com/red.jpg", "https://ex.com/blue.jpg"}
    assert [r.url for r in idx.search(Query(vector=q.vector, keyword="blue"))] == ["https://ex.com/blue.jpg"]
    assert len(idx.search(Query(vector=q.vector, limit=1))) == 1


async def test_hunt_stops_at_result_limit(env):
    settings, db, thumbs, emb = env
    im = Image.open(io.BytesIO(RED_CIRCLE))
    target = Target(vector=emb.embed_images([im])[0], phash=perceptual_hash(im), threshold=0.95)
    settings.max_concurrency = 1
    st = await Crawler(db, thumbs, emb, settings, transport=site().transport).run(
        CrawlJob(seeds=["https://ex.com/"], target=target, max_results=1))
    assert st.matches == 1 and st.stop_reason == "result limit reached"
    assert st.good_hosts == {"ex.com": 1}


async def test_disk_limit_per_crawl(env):
    settings, db, thumbs, emb = env
    st = await Crawler(db, thumbs, emb, settings, transport=site().transport).run(
        CrawlJob(seeds=["https://ex.com/"], max_disk_mb=0.000001))
    assert st.stop_reason == "disk limit for this search reached"


async def test_shared_cap_evicts_least_recently_used(env):
    settings, db, thumbs, emb = env
    await Crawler(db, thumbs, emb, settings, transport=site().transport).run(CrawlJob(seeds=["https://ex.com/"]))
    total = db.total_bytes()
    removed = enforce_cap(db, thumbs, total - 1)
    assert removed == 1 and db.count() == 2


async def test_follow_other_sites(env):
    settings, db, thumbs, emb = env
    web = site()
    await Crawler(db, thumbs, emb, settings, transport=web.transport).run(
        CrawlJob(seeds=["https://ex.com/"], follow_other_sites=True))
    assert "https://other.org/x" in web.requests


async def test_browse_and_pages(env):
    settings, db, thumbs, emb = env
    await Crawler(db, thumbs, emb, settings, transport=site().transport).run(CrawlJob(seeds=["https://ex.com/"]))
    idx = SearchIndex(db)
    everything, total = idx.search_page(Query(), offset=0, page_size=2)
    assert total == 3 and len(everything) == 2
    assert everything[0].id > everything[1].id  # newest first
    rest, total2 = idx.search_page(Query(), offset=2, page_size=2)
    assert total2 == 3 and len(rest) == 1
    assert {r.id for r in everything + rest} == {1, 2, 3}
    assert everything[0].similarity is None
    capped, t = idx.search_page(Query(limit=2), offset=0, page_size=200)
    assert t == 2 and len(capped) == 2
    undated_hidden, t = idx.search_page(Query(date_from="2015-01-01", include_undated=False))
    assert t == 3  # all three have dates
    none, t = idx.search_page(Query(date_from="2030-01-01", include_undated=False))
    assert t == 0 and none == []


def test_blend_weights_picture_and_words():
    import numpy as np

    from kuva.search import blend
    img, txt = np.array([0.9, 0.5]), np.array([0.1, 0.35])
    assert list(blend(img, None, 0.5)) == [0.9, 0.5]
    only_words = blend(None, txt, 0.5)
    assert only_words[1] > only_words[0]
    assert np.allclose(blend(img, txt, 1.0), img)
    mixed = blend(img, txt, 0.3)  # words weigh more: the second image wins
    assert mixed[1] > mixed[0]
    assert blend(img, txt, 0.9)[0] > blend(img, txt, 0.9)[1]


async def test_search_uses_both_image_and_words(env):
    settings, db, thumbs, emb = env
    await Crawler(db, thumbs, emb, settings, transport=site().transport).run(CrawlJob(seeds=["https://ex.com/"]))
    im = Image.open(io.BytesIO(BLUE_BAR))
    idx = SearchIndex(db)
    img_vec = emb.embed_images([im])[0]
    # A text vector pointing exactly at the red circle's fingerprint stands in for "red circle".
    red_vec = emb.embed_images([Image.open(io.BytesIO(RED_CIRCLE))])[0] / 2.6
    by_image = idx.search(Query(vector=img_vec, text_vector=red_vec, image_weight=1.0))
    by_words = idx.search(Query(vector=img_vec, text_vector=red_vec, image_weight=0.0))
    assert by_image[0].url == "https://ex.com/blue.jpg"
    assert by_words[0].url != "https://ex.com/blue.jpg"


RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Old cars</title>
<item><title>Red one</title><link>https://oldcars.tumblr.com/post/1</link>
<pubDate>Tue, 03 Mar 2015 10:00:00 GMT</pubDate>
<description>&lt;p&gt;&lt;img src="https://64.media.tumblr.com/red.jpg"/&gt;&lt;/p&gt;</description></item>
<item><title>Blue one</title><link>https://oldcars.tumblr.com/post/2</link>
<pubDate>Wed, 04 Mar 2020 10:00:00 GMT</pubDate>
<description>&lt;img src="https://64.media.tumblr.com/blue.jpg"&gt;</description></item>
</channel></rss>"""


async def test_tumblr_blog_is_read_through_its_feed_with_post_dates(env):
    settings, db, thumbs, emb = env
    web = FakeWeb({
        "https://oldcars.tumblr.com/rss": ("application/rss+xml; charset=utf-8", RSS, {}),
        "https://64.media.tumblr.com/red.jpg": ("image/jpeg", RED_CIRCLE, {}),
        "https://64.media.tumblr.com/blue.jpg": ("image/jpeg", BLUE_BAR, {}),
    })
    st = await Crawler(db, thumbs, emb, settings, transport=web.transport).run(
        CrawlJob(seeds=["https://www.tumblr.com/oldcars"], max_depth=0))
    assert st.state == "finished"
    assert "https://oldcars.tumblr.com/rss" in web.requests and "https://oldcars.tumblr.com/" in web.requests
    rows = {r.url: (r.page_url, r.published) for r in SearchIndex(db).search(Query())}
    assert rows["https://64.media.tumblr.com/red.jpg"] == ("https://oldcars.tumblr.com/post/1", "2015-03-03")
    assert rows["https://64.media.tumblr.com/blue.jpg"] == ("https://oldcars.tumblr.com/post/2", "2020-03-04")


async def test_pictures_handed_over_by_a_source_are_matched(env):
    from kuva.seeds import DirectImage
    settings, db, thumbs, emb = env
    web = FakeWeb({"https://live.staticflickr.com/9_l.jpg": ("image/jpeg", RED_CIRCLE, {})})
    im = Image.open(io.BytesIO(RED_CIRCLE))
    target = Target(vector=emb.embed_images([im])[0], phash=perceptual_hash(im), threshold=0.95)
    st = await Crawler(db, thumbs, emb, settings, transport=web.transport).run(CrawlJob(
        seeds=[], target=target,
        direct=[DirectImage("https://live.staticflickr.com/9_l.jpg", "https://www.flickr.com/photos/o/9/",
                            "Red", "2014-05-13")]))
    assert st.matches == 1
    assert not any("www.flickr.com" in u for u in web.requests)
    r = SearchIndex(db).search(Query())[0]
    assert (r.page_url, r.published) == ("https://www.flickr.com/photos/o/9/", "2014-05-13")


NAVER_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Seoul photos</title>
<item><title>Old tram</title><link>https://blog.naver.com/seoulpics/2233?fromRss=true&amp;trackingCode=rss</link>
<pubDate>Mon, 05 Jun 2017 09:00:00 +0900</pubDate>
<description>&lt;img src="https://blogthumb.pstatic.net/red.jpg?type=s3"&gt; text</description></item>
</channel></rss>""".encode()


def test_naver_addresses():
    from kuva.extract import expand_seed, full_size, naver_blog, readable_url
    assert naver_blog("https://blog.naver.com/seoulpics") == ("seoulpics", None)
    assert naver_blog("https://blog.naver.com/PostView.naver?blogId=seoulpics&logNo=22") == ("seoulpics", "22")
    assert naver_blog("https://blog.naver.com/PostList.naver") is None
    assert readable_url("https://blog.naver.com/seoulpics/2233?fromRss=true") == "https://m.blog.naver.com/seoulpics/2233"
    assert full_size("https://postfiles.pstatic.net/a.jpg?type=w80_blur") == "https://postfiles.pstatic.net/a.jpg?type=w966"
    assert expand_seed("https://blog.naver.com/seoulpics") == [
        "https://blog.naver.com/seoulpics", "https://rss.blog.naver.com/seoulpics.xml", "https://m.blog.naver.com/seoulpics"]


async def test_naver_blog_through_rss_and_mobile_post_with_feed_date(env):
    settings, db, thumbs, emb = env
    post = b"""<html><body><div class="se-main-container">
      <img src="https://postfiles.pstatic.net/tiny.jpg?type=w80_blur" data-lazy-src="https://postfiles.pstatic.net/blue.jpg?type=w773">
    </div></body></html>"""
    web = FakeWeb({
        "https://rss.blog.naver.com/seoulpics.xml": ("text/xml;charset=UTF-8", NAVER_RSS, {}),
        "https://m.blog.naver.com/seoulpics/2233": ("text/html", post, {}),
        "https://blogthumb.pstatic.net/red.jpg?type=w966": ("image/jpeg", RED_CIRCLE, {}),
        "https://postfiles.pstatic.net/blue.jpg?type=w966": ("image/jpeg", BLUE_BAR, {}),
    })
    seen_referers = {}
    inner = web.handler

    def handler(request):
        seen_referers[str(request.url)] = request.headers.get("referer")
        return inner(request)
    import httpx
    st = await Crawler(db, thumbs, emb, settings, transport=httpx.MockTransport(handler)).run(
        CrawlJob(seeds=["https://blog.naver.com/seoulpics"], max_depth=1))
    assert st.state == "finished"
    rows = {r.url: (r.page_url, r.published) for r in SearchIndex(db).search(Query())}
    assert rows["https://blogthumb.pstatic.net/red.jpg?type=w966"] == ("https://m.blog.naver.com/seoulpics/2233", "2017-06-05")
    # The post page has no date of its own; the feed's date is used.
    assert rows["https://postfiles.pstatic.net/blue.jpg?type=w966"] == ("https://m.blog.naver.com/seoulpics/2233", "2017-06-05")
    assert seen_referers["https://postfiles.pstatic.net/blue.jpg?type=w966"] == "https://m.blog.naver.com/seoulpics/2233"


async def test_stop_is_quick_even_while_waiting_between_requests(env):
    import asyncio
    import time as _time
    settings, db, thumbs, emb = env
    settings.per_host_delay_s = 30.0  # a slow, polite crawl: 30 s between requests to one site
    links = "".join(f'<a href="/p{i}">p</a>' for i in range(50))
    routes = {"https://ex.com/": ("text/html", f"<html><body>{links}</body></html>".encode(), {})}
    routes |= {f"https://ex.com/p{i}": ("text/html", b"<html></html>", {}) for i in range(50)}
    crawler = Crawler(db, thumbs, emb, settings, transport=FakeWeb(routes).transport)
    task = asyncio.create_task(crawler.run(CrawlJob(seeds=["https://ex.com/"])))
    await asyncio.sleep(0.3)
    started = _time.monotonic()
    crawler.cancel()
    assert crawler.status.state == "stopping"
    st = await asyncio.wait_for(task, 5)
    assert _time.monotonic() - started < 2
    assert st.state == "cancelled" and st.stop_reason == "cancelled"
