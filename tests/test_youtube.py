"""YouTube: thumbnails from the official API, searched past the ~500 cap, channels followed."""
import io
from datetime import date

import httpx
from PIL import Image

from kuva.config import Settings
from kuva.crawler import Crawler, CrawlJob, Target
from kuva.embed import HashEmbedder
from kuva.match import fingerprint
from kuva.search import Query, SearchIndex
from kuva.seeds import DirectImage, find_start_points
from kuva.youtube import Quota, SearchReport, channel_address, date_slices, quota_day, search_videos

from .conftest import make_image

RED = make_image((200, 30, 30), "circle")
BLUE = make_image((30, 30, 200), "bar")


def test_addresses_slices_and_quota(tmp_path):
    assert channel_address("https://www.youtube.com/@oldcars") == ("handle", "@oldcars")
    assert channel_address("youtube.com/channel/UCabc/videos") == ("id", "UCabc")
    assert channel_address("https://www.youtube.com/user/oldcars") == ("user", "oldcars")
    assert channel_address("https://www.youtube.com/feeds/videos.xml?channel_id=UCx") == ("id", "UCx")
    assert channel_address("https://www.youtube.com/watch?v=abc") is None
    assert channel_address("https://example.com/@x") is None
    s = date_slices("2010-01-01", "2010-12-31", 4, today=date(2026, 1, 1))
    assert len(s) == 4 and s[0][0] == "2010-01-01" and s[-1][1] == "2011-01-01"
    assert all(a < b for a, b in s) and all(s[i][1] == s[i + 1][0] for i in range(3))
    assert date_slices("2010-01-01", "2010-01-03", 10, today=date(2026, 1, 1)) == [("2010-01-01", "2010-01-04")]
    assert date_slices(None, None, 2, today=date(2026, 1, 1))[0][0] == "2005-04-23"
    q = Quota(tmp_path / "q.json")
    q.spend(searches=3, units=5)
    again = Quota(tmp_path / "q.json")
    assert (again.searches, again.units, again.searches_left()) == (3, 5, 97)
    (tmp_path / "q.json").write_text('{"day": "2001-01-01", "searches": 99, "units": 9}')
    assert Quota(tmp_path / "q.json").searches == 0  # a new day
    assert len(quota_day()) == 10


def fake_youtube(calls, full_slice="2010-01-01"):
    """One crowded date slice (many pages), the others with a few videos."""
    def handler(request: httpx.Request) -> httpx.Response:
        u = request.url
        if u.host != "www.googleapis.com":
            return httpx.Response(404)
        p = dict(u.params)
        calls.append((u.path, p))
        if u.path.endswith("/search"):
            after = p["publishedAfter"][:10]
            crowded = after == full_slice
            page = int(p.get("pageToken", "p1")[1:])
            tag = f"{after}-{p['order']}-{p.get('relevanceLanguage', '')}-{p.get('regionCode', '')}-{page}"
            n = 50 if crowded else 2
            items = [{"id": {"videoId": f"v{tag}-{i}" if crowded else f"v{after}-{i}"},
                      "snippet": {"title": "Old &amp; red", "channelId": "UCred", "publishedAt": f"{after}T10:00:00Z",
                                  "thumbnails": {"default": {"url": "https://i.ytimg.com/vi/x/default.jpg"},
                                                 "high": {"url": f"https://i.ytimg.com/vi/{tag}-{i}/hqdefault.jpg"}}}}
                     for i in range(n)]
            body = {"items": items}
            if crowded:
                body["nextPageToken"] = f"p{page + 1}"
            return httpx.Response(200, json=body)
        return httpx.Response(404)
    return httpx.MockTransport(handler)


async def test_search_goes_past_the_cap_within_budget():
    calls = []
    quota = Quota()
    report = SearchReport()
    async with httpx.AsyncClient(transport=fake_youtube(calls)) as client:
        vids = await search_videos(client, "k", "red car", "2010-01-01", "2011-12-31", 10, quota,
                                   languages="ko", regions="kr", report=report)
    searches = [p for path, p in calls if path.endswith("/search")]
    assert len(searches) == 10 == report.searches == quota.searches
    # First a look at each of 5 date slices, then deeper into the crowded one.
    assert len({p["publishedAfter"] for p in searches[:5]}) == 5
    deeper = searches[5:]
    assert all(p["publishedAfter"].startswith("2010-01-01") for p in deeper)
    assert {p["order"] for p in deeper} >= {"viewCount", "date", "rating"}
    assert any(p.get("relevanceLanguage") == "ko" for p in deeper)
    assert any(p.get("regionCode") == "KR" for p in deeper)
    assert all(p["type"] == "video" and p["maxResults"] == "50" for p in searches)
    assert report.full_slices == 1 and report.stopped
    assert len({v.page_url for v in vids}) == len(vids) == report.videos
    v = vids[0]
    assert v.page_url.startswith("https://www.youtube.com/watch?v=") and v.image_url.endswith("hqdefault.jpg")
    assert (v.title, v.channel, v.published) == ("Old & red", "UCred", "2010-01-01")


async def test_quota_exceeded_is_explained():
    def handler(request):
        return httpx.Response(403, json={"error": {"errors": [{"reason": "quotaExceeded"}]}})
    sp = await find_start_points(
        embedder=HashEmbedder(), settings=Settings(youtube_key="secretyoutubekey99", marginalia_key=""),
        image=None, words=None, keyword="car", date_from="2010-01-01", date_to="2010-12-31",
        transport=httpx.MockTransport(handler), youtube_quota=Quota())
    note = [n for n in sp.notes if n.startswith("YouTube failed")][0]
    assert "midnight Pacific" in note and "secretyoutubekey99" not in note


async def test_image_only_hunt_searches_youtube_with_kuvas_description():
    calls = []
    im = Image.open(io.BytesIO(RED))
    sp = await find_start_points(
        embedder=HashEmbedder(), settings=Settings(youtube_key="yk", youtube_searches_per_hunt=2, marginalia_key=""),
        image=im, words=None, keyword=None, date_from="2010-01-01", date_to="2010-06-30",
        transport=fake_youtube(calls, full_slice="none"), youtube_quota=Quota())
    q = [p["q"] for path, p in calls if path.endswith("/search")]
    assert q and q[0] == " ".join(sp.description[:2])
    assert sp.counts()["YouTube"] == len([d for d in sp.direct if d.source == "YouTube"]) > 0
    # A short date range with few videos needs only one search of the two allowed.
    assert any(n.startswith("YouTube: 1 search gave 2 videos") for n in sp.notes)


def crawl_web(calls):
    def handler(request: httpx.Request) -> httpx.Response:
        u = request.url
        calls.append(str(u))
        if u.path == "/robots.txt":
            return httpx.Response(404)
        if u.host == "i.ytimg.com":
            body = BLUE if "blue" in u.path else RED
            return httpx.Response(200, content=body, headers={"content-type": "image/jpeg"})
        if u.host == "www.googleapis.com" and u.path.endswith("/channels"):
            assert u.params["forHandle"] == "@oldcars"
            return httpx.Response(200, json={"items": [{"id": "UCold"}]})
        if u.host == "www.googleapis.com" and u.path.endswith("/playlistItems"):
            ch = u.params["playlistId"]
            items = [{"snippet": {"title": f"{ch} video", "resourceId": {"videoId": f"{ch}-1"},
                                  "thumbnails": {"high": {"url": f"https://i.ytimg.com/vi/{ch}-1/hqdefault.jpg"}}},
                      "contentDetails": {"videoId": f"{ch}-1", "videoPublishedAt": "2012-03-04T00:00:00Z"}},
                     {"snippet": {"title": "Private video", "resourceId": {"videoId": "gone"}, "thumbnails": {}}}]
            return httpx.Response(200, json={"items": items})
        return httpx.Response(404)
    return httpx.MockTransport(handler)


async def test_close_videos_lead_to_their_channels(env):
    settings, db, thumbs, emb = env
    settings.youtube_key = "yk"
    calls = []
    target = Target(fp=fingerprint(emb, Image.open(io.BytesIO(RED))), threshold=0.95)
    direct = [DirectImage("https://i.ytimg.com/vi/a/hqdefault.jpg", "https://www.youtube.com/watch?v=a",
                          "Red", "2011-01-01", "YouTube", channel="UCred"),
              DirectImage("https://i.ytimg.com/vi/blue/hqdefault.jpg", "https://www.youtube.com/watch?v=b",
                          "Blue", "2011-01-01", "YouTube", channel="UCblue")]
    st = await Crawler(db, thumbs, emb, settings, transport=crawl_web(calls)).run(
        CrawlJob(seeds=[], direct=direct, target=target))
    assert st.state == "finished"
    lists = [c for c in calls if "playlistItems" in c]
    assert len(lists) == 1 and "playlistId=UUred" in lists[0]  # only the channel that came close
    assert st.youtube_channels == 1
    rows = {r.page_url: r for r in SearchIndex(db).search(Query())}
    assert rows["https://www.youtube.com/watch?v=UUred-1"].published == "2012-03-04"
    assert not any("youtube.com/" in c and "googleapis" not in c for c in calls)  # no YouTube pages


async def test_channel_start_address_needs_key_and_uses_api(env):
    settings, db, thumbs, emb = env
    calls = []
    st = await Crawler(db, thumbs, emb, settings, transport=crawl_web(calls)).run(
        CrawlJob(seeds=["https://www.youtube.com/@oldcars"]))
    assert any("need a YouTube key" in n for n in st.notes) and not calls
    settings.youtube_key = "yk"
    st = await Crawler(db, thumbs, emb, settings, transport=crawl_web(calls)).run(
        CrawlJob(seeds=["https://www.youtube.com/@oldcars"]))
    assert st.youtube_channels == 1
    assert any("playlistId=UUold" in c for c in calls)
    assert not any(c.startswith("https://www.youtube.com/") for c in calls)
    rows = {r.page_url: r for r in SearchIndex(db).search(Query())}
    assert rows["https://www.youtube.com/watch?v=UUold-1"].page_title == "UUold video"
