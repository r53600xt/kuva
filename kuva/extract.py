"""Pull images, links and metadata out of an HTML page."""

from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import parse_qs, urldefrag, urlencode, urljoin, urlparse, urlunparse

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
        u = full_size(u) if u else u
        if u and u not in seen_imgs:
            seen_imgs.add(u)
            info.images.append(FoundImage(u, (alt or "").strip() or None))

    for img in soup.find_all("img"):
        alt = img.get("alt")
        src = None
        if img.get("srcset"):
            src = _best_from_srcset(img["srcset"])
        src = src or img.get("data-lazy-src") or img.get("data-src") or img.get("data-original") or img.get("src")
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
        u = readable_url(u)
        if u in seen_links:
            continue
        seen_links.add(u)
        info.links.append(u)
    return info


FEED_TYPES = ("application/rss+xml", "application/atom+xml", "application/xml", "text/xml",
              "application/rdf+xml")


def looks_like_feed(content_type: str, text: str) -> bool:
    ct = content_type.split(";")[0].strip().lower()
    if ct in FEED_TYPES:
        return True
    head = text[:500].lstrip().lower()
    return head.startswith("<?xml") and ("<rss" in head or "<feed" in head)


def parse_feed(xml: str, base_url: str) -> list[PageInfo]:
    """An RSS or Atom feed (such as a Tumblr blog's /rss) as one page per post.

    Each post keeps its own link and date, so pictures get the date they were posted.
    """
    from .dates import parse_date

    soup = BeautifulSoup(xml, "xml")
    out: list[PageInfo] = []
    for item in soup.find_all(["item", "entry"]):
        link_tag = item.find("link")
        link = None
        if link_tag is not None:
            link = link_tag.get("href") or link_tag.get_text(strip=True)
        link = _clean(urljoin(base_url, link)) if link else None
        if not link:
            continue
        link = readable_url(link)
        when = None
        for name in ("pubDate", "published", "updated", "date"):
            t = item.find(name)
            if t is not None and (when := parse_date(t.get_text(strip=True))):
                break
        title_tag = item.find("title")
        title = title_tag.get_text(strip=True) if title_tag is not None else None
        page = PageInfo(url=link, title=title or None, published=when, date_source="page" if when else None)
        seen: set[str] = set()
        for name in ("description", "encoded", "content", "summary"):
            for t in item.find_all(name):
                body = t.get_text()
                if "<" in body:
                    for img in parse_page(body, link).images:
                        if img.url not in seen:
                            seen.add(img.url)
                            page.images.append(img)
        for t in item.find_all(["enclosure", "content", "thumbnail"]):
            u = t.get("url")
            if u and (t.get("type", "image").startswith("image") or t.name == "thumbnail"):
                u = _clean(urljoin(link, u))
                u = full_size(u) if u else u
                if u and u not in seen:
                    seen.add(u)
                    page.images.append(FoundImage(u, title))
        page.links = [link]
        out.append(page)
    return out


def tumblr_blog(url: str) -> str | None:
    """The blog name in a Tumblr address (name.tumblr.com or tumblr.com/name), else None."""
    p = urlparse(url)
    host = p.netloc.lower().split(":")[0]
    if host.endswith(".tumblr.com") and host not in ("www.tumblr.com", "api.tumblr.com") \
            and not host.endswith(".media.tumblr.com"):
        return host[: -len(".tumblr.com")]
    if host in ("tumblr.com", "www.tumblr.com"):
        first = p.path.strip("/").split("/")[0]
        if first and first not in ("tagged", "search", "explore", "dashboard", "blog", "login", "register",
                                   "settings", "docs", "policy", "about", "help", "privacy"):
            return first
    return None


NAVER_BLOG_HOSTS = ("blog.naver.com", "m.blog.naver.com")
NAVER_NOT_IDS = {"postview.naver", "postlist.naver", "prologue", "market", "section", "blogpc", "neighborlog"}


def naver_blog(url: str) -> tuple[str, str | None] | None:
    """(blog id, post number or None) for a Naver Blog address, else None."""
    p = urlparse(url)
    host = p.netloc.lower().split(":")[0]
    if host == "rss.blog.naver.com":
        name = p.path.strip("/").removesuffix(".xml")
        return (name, None) if name else None
    if host not in NAVER_BLOG_HOSTS:
        return None
    q = parse_qs(p.query)
    if "blogId" in q:
        return q["blogId"][0], (q.get("logNo") or [None])[0]
    parts = [x for x in p.path.strip("/").split("/") if x]
    if not parts or parts[0].lower() in NAVER_NOT_IDS or "." in parts[0]:
        return None
    post = parts[1] if len(parts) > 1 and parts[1].isdigit() else None
    return parts[0], post


TISTORY_NOT_BLOGS = {"www", "m", "notice", "cs", "api", "accounts", "event", "tistory", "storage"}


def tistory_blog(url: str) -> str | None:
    """The blog name in a Tistory address (name.tistory.com), else None."""
    host = urlparse(url).netloc.lower().split(":")[0]
    if host.endswith(".tistory.com"):
        name = host[: -len(".tistory.com")]
        if name and "." not in name and name not in TISTORY_NOT_BLOGS:
            return name
    return None


def readable_url(url: str) -> str:
    """The address of a page that holds its content in plain HTML.

    Naver Blog's desktop pages wrap each post in a frame; the mobile pages
    (m.blog.naver.com) carry the post and its pictures directly. Tistory's desktop
    and mobile pages (/m/123) show the same post, so only the desktop one is kept.
    """
    nb = naver_blog(url)
    if nb and nb[1] and urlparse(url).netloc.lower() != "rss.blog.naver.com":
        return f"https://m.blog.naver.com/{nb[0]}/{nb[1]}"
    if tistory_blog(url):
        p = urlparse(url)
        if p.path == "/m" or p.path.startswith("/m/"):
            return urlunparse(p._replace(path=p.path[2:] or "/"))
    return url


def full_size(url: str) -> str:
    """Ask image servers for the large version instead of a thumbnail.

    Naver: set type=w966. Kakao/Daum (Tistory): thumbnails look like
    img1.daumcdn.net/thumb/R800x0/?fname=<original>, so take the original.
    """
    p = urlparse(url)
    if p.netloc.endswith("daumcdn.net") and p.path.startswith("/thumb/"):
        fname = (parse_qs(p.query).get("fname") or [""])[0]
        if fname.startswith("//"):
            fname = "https:" + fname
        if fname.startswith(("http://", "https://")):
            return fname
    if p.netloc.endswith("pstatic.net") and "type=" in p.query:
        q = parse_qs(p.query)
        q["type"] = ["w966"]
        return urlunparse(p._replace(query=urlencode(q, doseq=True)))
    return url


def expand_seed(url: str) -> list[str]:
    """Extra start addresses for sites that need them.

    Tumblr's own pages (tumblr.com/name) are built by JavaScript, so Kuva also starts from
    the blog's classic address and its RSS feed, which list posts with pictures and dates.
    Naver Blog works the same way: its RSS feed and its mobile pages. Tistory blogs are
    plain HTML already; their RSS feed (name.tistory.com/rss) adds the posts with dates.
    """
    if name := tumblr_blog(url):
        out = [url, f"https://{name}.tumblr.com/", f"https://{name}.tumblr.com/rss"]
    elif nb := naver_blog(url):
        out = [readable_url(url), f"https://rss.blog.naver.com/{nb[0]}.xml", f"https://m.blog.naver.com/{nb[0]}"]
    elif name := tistory_blog(url):
        out = [readable_url(url), f"https://{name}.tistory.com/rss", f"https://{name}.tistory.com/"]
    else:
        out = [url]
    return list(dict.fromkeys(out))
