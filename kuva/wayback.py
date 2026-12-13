"""Internet Archive (Wayback Machine) support: crawl old copies of sites for a date range.

The CDX API lists every archived capture of a site between two dates. Each capture is
fetched in its raw form (`id_`), and its images are fetched from the archive too (`im_`),
so pages and images that have since disappeared from the live web can still be found.
The capture date proves an image was online by that date.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlencode, urlparse

ARCHIVE_HOST = "web.archive.org"
CDX_ENDPOINT = f"https://{ARCHIVE_HOST}/cdx/search/cdx"
# The archive blocks clients that go much above ~15 requests a minute, so stay under it.
ARCHIVE_DELAY_S = 4.5
# After a 429 from the archive, back off for longer than its ~5 minute block.
ARCHIVE_BACKOFF_S = 330.0


@dataclass(frozen=True)
class Capture:
    timestamp: str  # yyyyMMddhhmmss
    original: str   # the page's original address

    @property
    def date(self) -> str:
        t = self.timestamp
        return f"{t[0:4]}-{t[4:6]}-{t[6:8]}"

    @property
    def raw_url(self) -> str:
        return archived_url(self.timestamp, self.original, "id_")


def archived_url(timestamp: str, original: str, flag: str = "") -> str:
    return f"https://{ARCHIVE_HOST}/web/{timestamp}{flag}/{original}"


def is_archive_url(url: str) -> bool:
    return urlparse(url).netloc == ARCHIVE_HOST and "/web/" in urlparse(url).path


def parse_archive_url(url: str) -> tuple[str, str] | None:
    """Return (timestamp, original url) for a /web/<ts><flag>/<original> address."""
    path = url.split(f"{ARCHIVE_HOST}/web/", 1)
    if len(path) != 2 or "/" not in path[1]:
        return None
    ts, original = path[1].split("/", 1)
    ts = "".join(ch for ch in ts if ch.isdigit())
    if len(ts) < 8:
        return None
    if original.startswith(("http:/", "https:/")) and not original.startswith(("http://", "https://")):
        original = original.replace(":/", "://", 1)
    return ts, original


def cdx_query_url(site: str, date_from: str | None, date_to: str | None, limit: int) -> str:
    """CDX query for HTML captures of a whole site (and its subdomains), one per address."""
    host = urlparse(site if "://" in site else "https://" + site).netloc or site
    params = [
        ("url", host),
        ("matchType", "domain"),
        ("output", "json"),
        ("fl", "timestamp,original"),
        ("filter", "statuscode:200"),
        ("filter", "mimetype:text/html"),
        ("collapse", "urlkey"),
        ("limit", str(limit)),
    ]
    if date_from:
        params.append(("from", date_from.replace("-", "")))
    if date_to:
        params.append(("to", date_to.replace("-", "")))
    return f"{CDX_ENDPOINT}?{urlencode(params)}"


def parse_cdx(rows: list) -> list[Capture]:
    """The JSON output is a list of rows, the first being the field names."""
    if not rows:
        return []
    header, *data = rows
    try:
        ti, oi = header.index("timestamp"), header.index("original")
    except ValueError:
        return []
    return [Capture(r[ti], r[oi]) for r in data if len(r) > max(ti, oi)]


# ---- calendar and snapshot links pasted as start addresses ---------------------

@dataclass(frozen=True)
class WaybackLink:
    """A web.archive.org address someone pasted: a calendar or one snapshot."""
    target: str                  # the archived site or page, as written after the timestamp
    calendar: bool               # True: /web/*/..., /web/2015*/... ; False: /web/20150314092653/...
    timestamp: str = ""          # for a snapshot
    year: str | None = None      # a calendar opened at a year
    match: str = "exact"         # exact (one page), prefix (everything under a path) or domain

    @property
    def host(self) -> str:
        t = self.target.lstrip("*.")
        return urlparse(t if "://" in t else "http://" + t).netloc.lower()


def parse_wayback_link(url: str) -> WaybackLink | None:
    """Understand the links the Wayback Machine shows in the address bar.

    web.archive.org/web/*/example.com/page      calendar of one page
    web.archive.org/web/2015*/example.com       calendar opened at 2015
    web.archive.org/web/*/example.com/*         every archived address under example.com
    web.archive.org/web/20150314092653/http://example.com/   one snapshot
    """
    p = urlparse(url)
    if p.netloc.lower() not in (ARCHIVE_HOST, "wayback.archive.org") or not p.path.startswith("/web/"):
        return None
    rest = url.split("/web/", 1)[1]
    if "/" not in rest:
        return None
    stamp, target = rest.split("/", 1)
    if not target:
        return None
    if target.startswith(("http:/", "https:/")) and not target.startswith(("http://", "https://")):
        target = target.replace(":/", "://", 1)
    m = re.fullmatch(r"(\d{0,14})\*", stamp)
    if m:
        digits = m[1]
        match = "exact"
        if target.startswith("*."):
            match, target = "domain", target[2:]
        if target.endswith("*"):
            match, target = (match if match == "domain" else "prefix"), target.rstrip("*")
        return WaybackLink(target, True, year=digits[:4] if len(digits) >= 4 else None, match=match)
    m = re.fullmatch(r"(\d{4,14})(?:[a-z]{2}_)?", stamp)
    if m:
        return WaybackLink(target, False, timestamp=m[1])
    return None


def cdx_snapshots_url(target: str, date_from: str | None, date_to: str | None, match: str = "exact",
                      limit: int = 20000) -> str:
    """CDX query for the captures of a page (or of every address under a path / domain).

    For a single page, at most one capture a day is listed, so that snapshots can be
    spread across the dates; for many addresses, the first capture of each address.
    """
    params = [
        ("url", target),
        ("matchType", match),
        ("output", "json"),
        ("fl", "timestamp,original"),
        ("filter", "statuscode:200"),
        ("filter", "mimetype:text/html"),
        ("collapse", "timestamp:8" if match == "exact" else "urlkey"),
        ("limit", str(limit)),
    ]
    if date_from:
        params.append(("from", date_from.replace("-", "")))
    if date_to:
        params.append(("to", date_to.replace("-", "")))
    return f"{CDX_ENDPOINT}?{urlencode(params)}"


def spread(captures: list[Capture], n: int) -> list[Capture]:
    """n captures spread evenly from the first to the last (all of them if there are fewer)."""
    if n <= 0 or len(captures) <= n:
        return list(captures)
    if n == 1:
        return [captures[len(captures) // 2]]
    step = (len(captures) - 1) / (n - 1)
    return [captures[round(i * step)] for i in range(n)]


def window(year: str | None, date_from: str | None, date_to: str | None) -> tuple[str | None, str | None]:
    """The crawl's dates, narrowed to a calendar's year when the link was opened at one."""
    if not year:
        return date_from, date_to
    lo, hi = f"{year}-01-01", f"{year}-12-31"
    return max(lo, date_from) if date_from else lo, min(hi, date_to) if date_to else hi


def month_key(timestamp: str, original: str) -> tuple[str, str]:
    """Two links to the same page from about the same time lead to the same capture."""
    p = urlparse(original)
    return timestamp[:6], (p.netloc.lower().removeprefix("www.") + p.path.rstrip("/") +
                           ("?" + p.query if p.query else ""))
