"""Pull images, links and metadata out of an HTML page."""

from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

from .dates import page_published_date

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".avif")
SKIP_EXTS = (".pdf", ".zip", ".mp4", ".mp3", ".exe", ".dmg", ".iso", ".svg", ".css", ".js", ".woff", ".woff2")


@dataclass
class FoundImage:
    url: str
    alt: str | None


@dataclass
class PageInfo:
    url: str
    title: str | None
    published: str | None
    date_source: str | None = None
    images: list[FoundImage] = field(default_factory=list)
    links: list[str] = field(default_factory=list)


def _best_from_srcset(srcset: str) -> str | None:
    best, best_w = None, -1.0
    for part in srcset.split(","):
        bits = part.strip().split()
        if not bits:
            continue
        w = 0.0
        if len(bits) > 1:
            d = bits[1].rstrip("wx")
            try:
                w = float(d)
            except ValueError:
                w = 0.0
        if w > best_w:
            best, best_w = bits[0], w
    return best


def _clean(url: str) -> str | None:
    url, _ = urldefrag(url)
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.netloc:
        return None
    return url


def parse_page(html: str, base_url: str) -> PageInfo:
    soup = BeautifulSoup(html, "lxml")
    base_tag = soup.find("base", href=True)
    base = urljoin(base_url, base_tag["href"]) if base_tag else base_url

    title = soup.title.get_text(strip=True) if soup.title else None
    info = PageInfo(url=base_url, title=title or None, published=page_published_date(soup))

    seen_imgs: set[str] = set()

    def add_img(src: str | None, alt: str | None) -> None:
        if not src or src.startswith("data:"):
            return
        u = _clean(urljoin(base, src.strip()))
        if u and u not in seen_imgs:
            seen_imgs.add(u)
            info.images.append(FoundImage(u, (alt or "").strip() or None))

    for img in soup.find_all("img"):
        alt = img.get("alt")
        src = None
        if img.get("srcset"):
            src = _best_from_srcset(img["srcset"])
        src = src or img.get("data-src") or img.get("data-original") or img.get("src")
        add_img(src, alt)
    for source in soup.select("picture source[srcset]"):
        add_img(_best_from_srcset(source["srcset"]), None)
    og = soup.find("meta", attrs={"property": "og:image"})
    if og and og.get("content"):
        add_img(og["content"], title)

    seen_links: set[str] = set()
    for a in soup.find_all("a", href=True):
        u = _clean(urljoin(base, a["href"].strip()))
        if not u or u in seen_links:
            continue
        path = urlparse(u).path.lower()
        if path.endswith(IMAGE_EXTS):
            add_img(u, a.get_text(strip=True) or None)
            continue
        if path.endswith(SKIP_EXTS):
            continue
        seen_links.add(u)
        info.links.append(u)
    return info
