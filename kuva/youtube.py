"""YouTube through the official YouTube Data API v3: video thumbnails as pictures.

Kuva never crawls YouTube's own pages. YouTube builds them with JavaScript, and its
robots.txt keeps crawlers away from search results and from the channel feeds
(/feeds/videos.xml). So everything comes from the API, with a free key:

* search.list finds videos by words. Google allows 100 searches a day per project, and
  one search stops after about 500 videos however many exist. Kuva splits a search into
  slices by upload date, and when a slice is full it goes deeper, sorts differently and
  tries the extra languages and regions from Settings. Each slice gets its own 500.
* playlistItems.list lists a channel's uploads, 50 videos a call, from the daily 10,000
  units (1 unit a call). Channels that gave close pictures are read this way, as are
  channel addresses given as start addresses.

Each thumbnail is saved with the video's upload date and title, and its page is the video,
so clicking a result opens it.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx

API = "https://www.googleapis.com/youtube/v3/"
SEARCHES_PER_DAY = 100      # search.list has its own daily bucket
UNITS_PER_DAY = 10_000      # everything else
FIRST_VIDEO_DAY = "2005-04-23"
MAX_PAGES_PER_SLICE = 10    # 10 x 50 = the ~500 YouTube returns for one search
ORDERS = ("relevance", "viewCount", "date", "rating")
YOUTUBE_HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com")


def watch_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def best_thumbnail(thumbs: dict | None) -> str | None:
    for size in ("maxres", "standard", "high", "medium", "default"):
        url = ((thumbs or {}).get(size) or {}).get("url")
        if url:
            return url
    return None


def quota_day(now: datetime | None = None) -> str:
    """YouTube's quota day starts at midnight Pacific time (taken here as UTC-8)."""
    now = now or datetime.now(timezone.utc)
    return (now - timedelta(hours=8)).date().isoformat()


class Quota:
    """Today's YouTube use, kept in a small file so it survives restarts."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.day, self.searches, self.units = quota_day(), 0, 0
        if path and path.exists():
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
                if d.get("day") == self.day:
                    self.searches, self.units = int(d.get("searches", 0)), int(d.get("units", 0))
            except (ValueError, OSError):
                pass

    def _roll(self) -> None:
        if quota_day() != self.day:
            self.day, self.searches, self.units = quota_day(), 0, 0

    def spend(self, searches: int = 0, units: int = 0) -> None:
        self._roll()
        self.searches += searches
        self.units += units
        if self.path:
            try:
                self.path.write_text(json.dumps({"day": self.day, "searches": self.searches,
                                                 "units": self.units}), encoding="utf-8")
            except OSError:
                pass

    def searches_left(self) -> int:
        self._roll()
        return max(0, SEARCHES_PER_DAY - self.searches)

    def units_left(self) -> int:
        self._roll()
        return max(0, UNITS_PER_DAY - self.units)

    def to_dict(self) -> dict:
        self._roll()
        return {"day": self.day, "searches": self.searches, "searches_per_day": SEARCHES_PER_DAY,
                "units": self.units, "units_per_day": UNITS_PER_DAY}


class YouTubeError(RuntimeError):
    pass


def _raise_for(r: httpx.Response) -> None:
    if r.status_code < 400:
        return
    reason = ""
    try:
        errs = r.json().get("error", {}).get("errors") or []
        reason = errs[0].get("reason", "") if errs else ""
    except ValueError:
        pass
    if reason in ("quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded"):
        raise YouTubeError("YouTube's daily limit is used up. It resets at midnight Pacific time "
                           "(10:00 in Finland, 11:00 in summer).")
    if reason in ("keyInvalid", "badRequest") and r.status_code == 400 and "key" in r.text.lower():
        raise YouTubeError("YouTube did not accept the key. Check the key in Settings.")
    if reason in ("accessNotConfigured", "SERVICE_DISABLED") or "has not been used in project" in r.text:
        raise YouTubeError("The key's Google Cloud project doesn't have YouTube Data API v3 turned on. "
                           "Enable it in the API Library, then try again.")
    if r.status_code in (401, 403):
        raise YouTubeError("YouTube did not accept the key. Check the key in Settings.")
    r.raise_for_status()


@dataclass
class Slice:
    after: str            # ISO date, inclusive
    before: str           # ISO date, exclusive
    order: str = "relevance"
    language: str | None = None
    region: str | None = None
    token: str | None = None
    page: int = 1


def date_slices(date_from: str | None, date_to: str | None, count: int,
                today: date | None = None) -> list[tuple[str, str]]:
    """Split the date range into `count` equal parts (at least a week each)."""
    today = today or date.today()
    start = date.fromisoformat(date_from or FIRST_VIDEO_DAY)
    end = min(date.fromisoformat(date_to), today) + timedelta(days=1) if date_to else today + timedelta(days=1)
    if end <= start:
        return []
    days = (end - start).days
    count = max(1, min(count, days // 7 or 1))
    step = days / count
    edges = [start + timedelta(days=round(i * step)) for i in range(count)] + [end]
    return [(edges[i].isoformat(), edges[i + 1].isoformat()) for i in range(count) if edges[i] < edges[i + 1]]


def _split(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"[,\s]+", text or "") if x.strip()]


@dataclass
class SearchReport:
    searches: int = 0
    videos: int = 0
    full_slices: int = 0
    stopped: str | None = None
    channels: dict[str, int] = field(default_factory=dict)


async def search_videos(client: httpx.AsyncClient, key: str, query: str, date_from: str | None,
                        date_to: str | None, budget: int, quota: Quota, languages: str = "",
                        regions: str = "", report: SearchReport | None = None):
    """Videos matching the words, as DirectImage thumbnails, using at most `budget` searches.

    First one search per date slice; then, for slices that filled up (so likely held more),
    the next pages, other sort orders, and the extra languages and regions.
    """
    from .seeds import DirectImage

    report = report if report is not None else SearchReport()
    budget = min(budget, quota.searches_left())
    if budget <= 0:
        report.stopped = "no YouTube searches left today"
        return []
    # Half the budget on first looks at slices; the rest goes deeper where it's crowded.
    queue = [Slice(a, b) for a, b in date_slices(date_from, date_to, max(1, budget // 2))]
    extras = [("language", x) for x in _split(languages)] + [("region", x.upper()) for x in _split(regions)]
    out: list = []
    seen: set[str] = set()
    while queue and report.searches < budget:
        s = queue.pop(0)
        params = {"part": "snippet", "type": "video", "q": query, "maxResults": "50", "order": s.order,
                  "publishedAfter": f"{s.after}T00:00:00Z", "publishedBefore": f"{s.before}T00:00:00Z",
                  "key": key}
        if s.language:
            params["relevanceLanguage"] = s.language
        if s.region:
            params["regionCode"] = s.region
        if s.token:
            params["pageToken"] = s.token
        r = await client.get(API + "search", params=params)
        quota.spend(searches=1)
        report.searches += 1
        _raise_for(r)
        data = r.json()
        items = data.get("items", [])
        for it in items:
            vid = (it.get("id") or {}).get("videoId")
            sn = it.get("snippet") or {}
            thumb = best_thumbnail(sn.get("thumbnails"))
            if not vid or not thumb or vid in seen:
                continue
            seen.add(vid)
            out.append(DirectImage(thumb, watch_url(vid), html.unescape(sn.get("title") or "") or None,
                                   (sn.get("publishedAt") or "")[:10] or None, channel=sn.get("channelId")))
        token = data.get("nextPageToken")
        if token and len(items) >= 50:
            if s.page == 1 and s.order == "relevance" and not s.language and not s.region:
                report.full_slices += 1
                # A crowded slice: other views of it find videos the first view didn't reach.
                queue += [Slice(s.after, s.before, order=o) for o in ORDERS[1:]]
                queue += [Slice(s.after, s.before, **{k: v}) for k, v in extras]
            if s.page < MAX_PAGES_PER_SLICE:
                queue.append(Slice(s.after, s.before, s.order, s.language, s.region, token, s.page + 1))
    report.videos = len(out)
    if queue and report.searches >= budget:
        report.stopped = "search budget for this hunt used"
    return out


async def channel_uploads(client: httpx.AsyncClient, key: str, channel_id: str, pages: int, quota: Quota):
    """A channel's uploads, newest first, 50 per call (1 unit each)."""
    from .seeds import DirectImage

    if not channel_id.startswith("UC"):
        return []
    out: list = []
    token = None
    for _ in range(pages):
        if quota.units_left() <= 0:
            break
        params = {"part": "snippet,contentDetails", "playlistId": "UU" + channel_id[2:], "maxResults": "50",
                  "key": key}
        if token:
            params["pageToken"] = token
        r = await client.get(API + "playlistItems", params=params)
        quota.spend(units=1)
        if r.status_code == 404:
            return out
        _raise_for(r)
        data = r.json()
        for it in data.get("items", []):
            sn = it.get("snippet") or {}
            vid = (sn.get("resourceId") or {}).get("videoId") or (it.get("contentDetails") or {}).get("videoId")
            thumb = best_thumbnail(sn.get("thumbnails"))
            if not vid or not thumb:
                continue  # private or deleted videos have no thumbnail
            when = (it.get("contentDetails") or {}).get("videoPublishedAt") or sn.get("publishedAt") or ""
            out.append(DirectImage(thumb, watch_url(vid), html.unescape(sn.get("title") or "") or None, when[:10] or None,
                                   channel=channel_id))
        token = data.get("nextPageToken")
        if not token:
            break
    return out


def channel_address(url: str) -> tuple[str, str] | None:
    """('id' | 'handle' | 'user', value) for a YouTube channel address, else None."""
    p = urlparse(url if "://" in url else "https://" + url)
    if p.netloc.lower() not in YOUTUBE_HOSTS:
        return None
    parts = [x for x in p.path.split("/") if x]
    if not parts:
        return None
    if parts[0] == "channel" and len(parts) > 1 and parts[1].startswith("UC"):
        return "id", parts[1]
    if parts[0].startswith("@") and len(parts[0]) > 1:
        return "handle", parts[0]
    if parts[0] == "user" and len(parts) > 1:
        return "user", parts[1]
    if parts[0] == "feeds" and (cid := (parse_qs(p.query).get("channel_id") or [""])[0]).startswith("UC"):
        return "id", cid
    return None


def is_youtube_page(url: str) -> bool:
    return urlparse(url).netloc.lower() in YOUTUBE_HOSTS


async def resolve_channel(client: httpx.AsyncClient, key: str, url: str, quota: Quota) -> str | None:
    """The channel id (UC...) for a channel address; handles and user names need the API."""
    found = channel_address(url)
    if not found:
        return None
    kind, value = found
    if kind == "id":
        return value
    params = {"part": "id", "key": key, ("forHandle" if kind == "handle" else "forUsername"): value}
    r = await client.get(API + "channels", params=params)
    quota.spend(units=1)
    _raise_for(r)
    items = r.json().get("items") or []
    return items[0].get("id") if items else None
