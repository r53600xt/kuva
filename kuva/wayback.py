"""Internet Archive (Wayback Machine) support: crawl old copies of sites for a date range.

The CDX API lists every archived capture of a site between two dates. Each capture is
fetched in its raw form (`id_`), and its images are fetched from the archive too (`im_`),
so pages and images that have since disappeared from the live web can still be found.
The capture date proves an image was online by that date.
"""

from __future__ import annotations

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
