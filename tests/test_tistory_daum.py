"""Tistory blogs and Kakao's Daum Search."""
import io

import httpx
from PIL import Image

from kuva.config import Settings
from kuva.crawler import Crawler, CrawlJob
from kuva.dates import parse_date
from kuva.embed import HashEmbedder
from kuva.extract import expand_seed, full_size, parse_page, readable_url, tistory_blog
from kuva.search import Query, SearchIndex
from kuva.seeds import find_start_points

from .conftest import FakeWeb
from .test_crawl_search import BLUE_BAR, RED_CIRCLE


def test_tistory_addresses_and_dates():
    assert tistory_blog("https://oldseoul.tistory.com/12") == "oldseoul"
    assert tistory_blog("https://www.tistory.com/") is None
    assert tistory_blog("https://notice.tistory.com/2600") is None
    assert readable_url("https://oldseoul.tistory.com/m/12") == "https://oldseoul.tistory.com/12"
    assert readable_url("https://oldseoul.tistory.com/m/entry/tram") == "https://oldseoul.tistory.com/entry/tram"
    assert readable_url("https://oldseoul.tistory.com/manage") == "https://oldseoul.tistory.com/manage"
    assert expand_seed("https://oldseoul.tistory.com") == [
        "https://oldseoul.tistory.com", "https://oldseoul.tistory.com/rss", "https://oldseoul.tistory.com/"]
    # Kakao/Daum thumbnails point at the original picture.
    assert full_size("https://img1.daumcdn.net/thumb/R1280x0/?scode=mtistory2&fname=https%3A%2F%2Fblog.kakaocdn.net"
                     "%2Fdn%2FabC%2FbtX%2Fimg.jpg") == "https://blog.kakaocdn.net/dn/abC/btX/img.jpg"
    assert full_size("https://i1.daumcdn.net/thumb/C600x336/?fname=") == "https://i1.daumcdn.net/thumb/C600x336/?fname="
    assert parse_date("20230512143000") == "2023-05-12"
    assert parse_date("2023. 5. 12. 14:30") == "2023-05-12"
    assert parse_date("2017-05-07T18:50:07.000+09:00") == "2017-05-07"


def test_tistory_post_page():
    html = b"""<html><head><meta property="og:regDate" content="20190302101500"></head><body>
      <figure class="imageblock"><span data-url="https://blog.kakaocdn.net/dn/a/b/img.jpg">
        <img src="https://blog.kakaocdn.net/dn/a/b/img.jpg"
             srcset="https://img1.daumcdn.net/thumb/R1280x0/?scode=mtistory2&fname=https%3A%2F%2Fblog.kakaocdn.net%2Fdn%2Fa%2Fb%2Fimg.jpg">
      </span></figure>
      <a href="/m/13">next</a><a href="/13">next</a></body></html>"""
    info = parse_page(html.decode(), "https://oldseoul.tistory.com/12")
    assert info.published == "2019-03-02"
    assert [i.url for i in info.images] == ["https://blog.kakaocdn.net/dn/a/b/img.jpg"]
    assert info.links == ["https://oldseoul.tistory.com/13"]


TISTORY_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Old Seoul</title>
<item><title>Tram</title><link>https://oldseoul.tistory.com/12</link>
<pubDate>Sat, 02 Mar 2019 10:15:00 +0900</pubDate>
<description>&lt;img src="https://img1.daumcdn.net/thumb/R800x0/?fname=https%3A%2F%2Fblog.kakaocdn.net%2Fdn%2Fr%2Fimg.jpg"&gt;</description></item>
</channel></rss>""".encode()


async def test_tistory_blog_crawl(env):
    settings, db, thumbs, emb = env
    post = b"""<html><body><img src="https://blog.kakaocdn.net/dn/b/img.jpg"></body></html>"""
    web = FakeWeb({
        "https://oldseoul.tistory.com/rss": ("application/xml", TISTORY_RSS, {}),
        "https://oldseoul.tistory.com/12": ("text/html", post, {}),
        "https://blog.kakaocdn.net/dn/r/img.jpg": ("image/jpeg", RED_CIRCLE, {}),
        "https://blog.kakaocdn.net/dn/b/img.jpg": ("image/jpeg", BLUE_BAR, {}),
    })
    st = await Crawler(db, thumbs, emb, settings, transport=web.transport).run(
        CrawlJob(seeds=["https://oldseoul.tistory.com"], max_depth=1))
    assert st.state == "finished"
    rows = {r.url: (r.page_url, r.published) for r in SearchIndex(db).search(Query())}
    assert rows["https://blog.kakaocdn.net/dn/r/img.jpg"] == ("https://oldseoul.tistory.com/12", "2019-03-02")
    assert rows["https://blog.kakaocdn.net/dn/b/img.jpg"] == ("https://oldseoul.tistory.com/12", "2019-03-02")


def kakao_api(seen):
    def handler(request: httpx.Request) -> httpx.Response:
        url = request.url
        if url.host != "dapi.kakao.com":
            return httpx.Response(404)
        seen.append((url.path, dict(url.params), request.headers.get("authorization")))
        kind = url.path.rsplit("/", 1)[-1]
        if kind == "image":
            docs = [{"image_url": "https://blog.kakaocdn.net/dn/x/car.jpg", "doc_url": "https://cars.tistory.com/m/5",
                     "display_sitename": "Tistory", "datetime": "2016-04-01T10:00:00.000+09:00"},
                    {"image_url": "https://t1.daumcdn.net/new.jpg", "doc_url": "https://new.example/p",
                     "datetime": "2024-01-01T10:00:00.000+09:00"}]
        elif kind == "blog":
            docs = [{"url": "https://cars.tistory.com/7", "datetime": "2015-02-02T10:00:00.000+09:00"},
                    {"url": "https://blog.naver.com/seoulpics/2233", "datetime": "2017-06-05T10:00:00.000+09:00"}]
        else:
            docs = [{"url": "https://cafe.daum.net/oldcars/abc/1", "datetime": "2012-01-01T10:00:00.000+09:00"}]
        return httpx.Response(200, json={"meta": {"is_end": True}, "documents": docs})
    return httpx.MockTransport(handler)


async def test_daum_search_source():
    seen = []
    sp = await find_start_points(
        embedder=HashEmbedder(), settings=Settings(kakao_key="kk", marginalia_key=""),
        image=None, words=None, keyword="old car", date_from="2010-01-01", date_to="2020-12-31",
        transport=kakao_api(seen))
    assert {p for p, _, _ in seen} == {"/v2/search/image", "/v2/search/blog", "/v2/search/cafe"}
    assert all(a == "KakaoAK kk" for _, _, a in seen)
    assert all(q["query"] == "old car" for _, q, _ in seen)
    pics = {d.image_url: d for d in sp.direct}
    assert pics["https://blog.kakaocdn.net/dn/x/car.jpg"].page_url == "https://cars.tistory.com/5"
    assert pics["https://blog.kakaocdn.net/dn/x/car.jpg"].published == "2016-04-01"
    assert "https://t1.daumcdn.net/new.jpg" not in pics  # 2024 is after the dates
    for u in ("https://cars.tistory.com/7", "https://cars.tistory.com/rss", "https://m.blog.naver.com/seoulpics/2233",
              "https://rss.blog.naver.com/seoulpics.xml", "https://cafe.daum.net/oldcars/abc/1"):
        assert u in sp.urls
    assert sp.dates["https://cars.tistory.com/7"] == "2015-02-02"


async def test_daum_bad_key_is_explained_without_the_key():
    def handler(request):
        if request.url.host == "dapi.kakao.com":
            return httpx.Response(401, json={"errorType": "AccessDeniedError"})
        return httpx.Response(404)
    sp = await find_start_points(
        embedder=HashEmbedder(), settings=Settings(kakao_key="secretkakaokey1234", marginalia_key=""),
        image=None, words=None, keyword="car", date_from=None, date_to=None,
        transport=httpx.MockTransport(handler))
    note = [n for n in sp.notes if n.startswith("Daum")][0]
    assert "REST API key" in note and "secretkakaokey1234" not in note
