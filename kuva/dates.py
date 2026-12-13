"""Work out when a page (and so its images) was posted online."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from email.utils import parsedate_to_datetime

from bs4 import BeautifulSoup

META_KEYS = [
    ("property", "article:published_time"),
    ("property", "og:published_time"),
    ("name", "pubdate"),
    ("name", "publishdate"),
    ("name", "publish-date"),
    ("name", "date"),
    ("name", "dc.date"),
    ("name", "dc.date.issued"),
    ("name", "dcterms.created"),
    ("itemprop", "datePublished"),
    ("property", "og:regDate"),  # Tistory: 20230512143000
]

_ISO = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_STAMP = re.compile(r"^(\d{4})(\d{2})(\d{2})\d{6}$")  # 20230512143000
_DOTTED = re.compile(r"^(\d{4})\.\s*(\d{1,2})\.\s*(\d{1,2})\.?(\s|$)")  # 2023. 5. 12. 14:30 (Korean)


def parse_date(value: str | None) -> str | None:
    """Return an ISO date (YYYY-MM-DD) from a loose date string, or None."""
    if not value:
        return None
    value = value.strip()
    m = _ISO.search(value) or _STAMP.match(value) or _DOTTED.match(value)
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3])).isoformat()
        except ValueError:
            return None
    try:
        return parsedate_to_datetime(value).date().isoformat()
    except (TypeError, ValueError, IndexError):
        pass
    for fmt in ("%Y%m%d", "%d.%m.%Y", "%B %d, %Y", "%d %B %Y"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _jsonld_dates(soup: BeautifulSoup) -> list[str]:
    found = []
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        stack = [data]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                if "datePublished" in item:
                    found.append(str(item["datePublished"]))
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
    return found


def page_published_date(soup: BeautifulSoup) -> str | None:
    """The date a page says it was published, from metadata. None if it doesn't say."""
    for attr, key in META_KEYS:
        tag = soup.find("meta", attrs={attr: re.compile(f"^{re.escape(key)}$", re.I)})
        if tag and (d := parse_date(tag.get("content"))):
            return d
    for raw in _jsonld_dates(soup):
        if d := parse_date(raw):
            return d
    t = soup.find("time", attrs={"datetime": True})
    if t and (d := parse_date(t["datetime"])):
        return d
    return None


def wayback_timestamp_date(ts: str) -> str | None:
    """Wayback Machine timestamps look like 20150314092653."""
    return parse_date(ts[:8]) if ts and len(ts) >= 8 else None
