"""Automatic start points: work out where on the web to start hunting for an image.

1. Describe the image with CLIP by scoring it against a list of everyday concepts.
2. Ask outside sources for pages likely to hold similar pictures:
   - Google Lens through SerpApi (needs a key): pages that already show similar images.
   - Google Images through SerpApi (needs a key): pages matching the description and your
     keyword, limited to your posted-online date range.
   - Wikimedia Commons search (free, no key): freely licensed photos matching the words.
3. The crawler then samples these and steers towards the sites that produce matches.
"""

from __future__ import annotations

import asyncio
import io
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from urllib.parse import quote, urlparse

import httpx
import numpy as np
from PIL import Image

from .config import SECRET_KEYS
from .dates import parse_date

SERPAPI_SEARCH = "https://serpapi.com/search"
SERPAPI_UPLOAD = "https://serpapi.com/image"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
ARCHIVE_SEARCH = "https://archive.org/advancedsearch.php"
MARGINALIA_API = "https://api2.marginalia-search.com/search"
BRAVE_IMAGES = "https://api.search.brave.com/res/v1/images/search"
BRAVE_WEB = "https://api.search.brave.com/res/v1/web/search"
MOJEEK_API = "https://api.mojeek.com/search"
FLICKR_API = "https://www.flickr.com/services/rest/"
FLICKR_FEED = "https://www.flickr.com/services/feeds/photos_public.gne"
TUMBLR_TAGGED = "https://api.tumblr.com/v2/tagged"
NAVER_BLOG_SEARCH = "https://naverapihub.apigw.ntruss.com/search/v1/blog"
DAUM_SEARCH = "https://dapi.kakao.com/v2/search/"  # + image, blog or cafe
UPLOAD_LIMIT = 500_000  # SerpApi's image upload limit in bytes

CONCEPTS = """
person, man, woman, child, baby, crowd, face, portrait, soldier, athlete, musician, dancer,
dog, cat, horse, bird, fish, cow, sheep, insect, butterfly, wild animal, bear, deer,
car, vintage car, truck, motorcycle, bicycle, bus, train, tram, airplane, helicopter, ship,
sailing boat, rowing boat, tractor, tank, rocket,
house, wooden house, castle, church, cathedral, temple, skyscraper, bridge, tower, lighthouse,
factory, farm, barn, ruins, street, city skyline, village, harbour, railway station, interior room,
kitchen, shop, market, stadium, school, hospital, office,
mountain, forest, lake, river, waterfall, sea, beach, island, desert, field, garden, park,
snow, winter, autumn, sunset, night sky, clouds, storm, flowers, tree,
food, drink, fruit, cake, bread,
painting, drawing, illustration, cartoon, comic, poster, advertisement, map, diagram, logo,
text document, newspaper, book cover, album cover, screenshot, meme, sculpture, statue,
furniture, chair, clothing, dress, shoes, hat, jewellery, watch, toy, doll, weapon, gun, sword,
computer, phone, camera, guitar, piano, machine, engine, tool,
wedding, concert, protest, war, sports game, football, ice hockey, party, festival, parade,
black and white photo, old photograph, sepia photo, colour photo, aerial photo, close-up photo
""".replace("\n", " ")


def concept_list() -> list[str]:
    return [c.strip() for c in CONCEPTS.split(",") if c.strip()]


def describe(embedder, image: Image.Image, top: int = 4) -> list[str]:
    """The concepts CLIP thinks best describe the image, best first."""
    concepts = concept_list()
    vec = embedder.embed_images([image])[0]
    texts = getattr(embedder, "_concept_vectors", None)
    if texts is None:
        texts = np.stack([embedder.embed_text(f"a photo of {c}") for c in concepts])
        try:
            embedder._concept_vectors = texts  # computed once per run of the app
        except AttributeError:
            pass
    order = np.argsort(-(texts @ vec))[:top]
    return [concepts[i] for i in order]


@dataclass
class DirectImage:
    """An image a source handed over directly, with the page it belongs to.

    Used for sites such as Flickr whose robots.txt keeps crawlers off their pages: the
    official API or feed gives the picture and its upload date, and Kuva links the page.
    """
    image_url: str
    page_url: str
    title: str | None = None
    published: str | None = None  # ISO date the picture was posted
    source: str = ""
    channel: str | None = None    # YouTube channel id, so close matches can lead to the channel


@dataclass
class StartPoints:
    description: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)  # url -> why it was chosen
    notes: list[str] = field(default_factory=list)          # problems worth telling the user
    direct: list[DirectImage] = field(default_factory=list)  # images handed over by a source
    dates: dict[str, str] = field(default_factory=dict)      # page url -> posting date a source gave

    def add_direct(self, item: DirectImage, reason: str) -> None:
        if item.image_url.startswith(("http://", "https://")) and item.image_url not in self._direct_seen:
            self._direct_seen.add(item.image_url)
            item.source = reason
            self.direct.append(item)

    def add(self, url: str | None, reason: str) -> None:
        if not url or not url.startswith(("http://", "https://")) or url in self.reasons:
            return
        self.urls.append(url)
        self.reasons[url] = reason

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in list(self.reasons.values()) + [d.source for d in self.direct]:
            out[r] = out.get(r, 0) + 1
        return out

    def __post_init__(self) -> None:
        self._direct_seen: set[str] = set()


def _jpeg_under_limit(image: Image.Image, limit: int = UPLOAD_LIMIT) -> bytes:
    im = image.convert("RGB")
    side = 1600
    while True:
        im.thumbnail((side, side))
        for q in (88, 75, 60):
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=q)
            if buf.tell() <= limit:
                return buf.getvalue()
        side = int(side * 0.7)


async def lens_pages(client: httpx.AsyncClient, key: str, image: Image.Image,
                     keyword: str | None) -> tuple[list[DirectImage], list[str]]:
    """Google Lens through SerpApi: the pictures Google finds similar or identical.

    Uses two searches of the monthly allowance: exact matches (pages that show this very
    picture) and visual matches. Each found picture is handed over directly, so Kuva
    fingerprints it even when its page can't be crawled, and its page is crawled too.
    """
    up = await client.post(SERPAPI_UPLOAD, data={"api_key": key},
                           files={"image": ("query.jpg", _jpeg_under_limit(image), "image/jpeg")})
    up.raise_for_status()
    image_id = up.json().get("image_id")
    if not image_id:
        raise RuntimeError(up.json().get("error", "upload failed"))
    pictures: list[DirectImage] = []
    pages: list[str] = []
    for kind, key_name in (("exact_matches", "exact_matches"), ("all", "visual_matches")):
        params = {"engine": "google_lens", "image_id": image_id, "api_key": key, "type": kind}
        if keyword and kind == "all":
            params["q"] = keyword
        r = await client.get(SERPAPI_SEARCH, params=params)
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            if pages or pictures:
                break  # e.g. no exact matches: keep what we have
            if kind == "exact_matches":
                continue
            raise RuntimeError(data["error"])
        for item in data.get(key_name, []):
            link = item.get("link")
            if not link:
                continue
            pages.append(link)
            img = item.get("image") or item.get("thumbnail")
            if img and img.startswith(("http://", "https://")):
                pictures.append(DirectImage(img, link, item.get("title") or None))
    return pictures, pages


async def google_images_pages(client: httpx.AsyncClient, key: str, query: str,
                              date_from: str | None, date_to: str | None, pages: int = 2) -> list[str]:
    out: list[str] = []
    for ijn in range(pages):
        params = {"engine": "google_images", "q": query, "api_key": key, "ijn": str(ijn)}
        if date_from:
            params["start_date"] = date_from.replace("-", "")
        if date_to:
            params["end_date"] = date_to.replace("-", "")
        r = await client.get(SERPAPI_SEARCH, params=params)
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            if out:
                break
            raise RuntimeError(data["error"])
        out.extend(i["link"] for i in data.get("images_results", []) if i.get("link"))
    return out


async def commons_pages(client: httpx.AsyncClient, query: str, limit: int = 50) -> list[str]:
    r = await client.get(COMMONS_API, params={
        "action": "query", "list": "search", "srsearch": query, "srnamespace": "6",
        "srlimit": str(limit), "format": "json",
    })
    r.raise_for_status()
    hits = r.json().get("query", {}).get("search", [])
    return [f"https://commons.wikimedia.org/wiki/{quote(h['title'].replace(' ', '_'))}" for h in hits]


def _is_flickr(url: str | None) -> bool:
    host = urlparse(url or "").netloc.lower()
    return host == "flickr.com" or host.endswith(".flickr.com")


async def openverse_pages(client: httpx.AsyncClient, query: str, pages: int = 3) -> list:
    """Openverse: openly licensed images from Flickr, Wikimedia, museums and more. No key.

    Flickr's robots.txt keeps crawlers off its pages, so Flickr results come back as the
    picture itself (a DirectImage) instead of a page to crawl.
    """
    out: list = []
    for page in range(1, pages + 1):
        r = await client.get(OPENVERSE_API, params={"q": query, "page_size": "20", "page": str(page)})
        if r.status_code in (400, 401, 403, 429) and out:
            break
        r.raise_for_status()
        results = r.json().get("results", [])
        for i in results:
            landing = i.get("foreign_landing_url")
            if _is_flickr(landing) and i.get("url"):
                out.append(DirectImage(i["url"], landing, i.get("title")))
            elif landing:
                out.append(landing)
        if len(results) < 20:
            break
    return out


async def archive_items(client: httpx.AsyncClient, query: str, date_from: str | None,
                        date_to: str | None, rows: int = 100) -> list[str]:
    """Internet Archive search: image items, optionally limited to when they were added."""
    q = f"({query}) AND mediatype:image"
    if date_from or date_to:
        q += f" AND publicdate:[{date_from or '1990-01-01'} TO {date_to or '2100-01-01'}]"
    r = await client.get(ARCHIVE_SEARCH, params={"q": q, "fl[]": "identifier", "rows": str(rows),
                                                 "output": "json"})
    r.raise_for_status()
    docs = r.json().get("response", {}).get("docs", [])
    return [f"https://archive.org/details/{d['identifier']}" for d in docs if d.get("identifier")]


async def marginalia_pages(client: httpx.AsyncClient, key: str, query: str) -> list[str]:
    """Marginalia: an independent search engine for small, non-commercial websites."""
    r = await client.get(MARGINALIA_API, params={"query": query, "count": "100"},
                         headers={"API-Key": key or "public"})
    if r.status_code == 429:
        return []  # the shared public key is busy; skip quietly this time
    r.raise_for_status()
    return [i["url"] for i in r.json().get("results", []) if i.get("url")]


async def brave_pages(client: httpx.AsyncClient, key: str, query: str,
                      date_from: str | None, date_to: str | None) -> list[str]:
    """Brave Search: its own web index. Image search, plus web search for the date range."""
    headers = {"X-Subscription-Token": key, "Accept": "application/json"}
    r = await client.get(BRAVE_IMAGES, params={"q": query, "count": "200", "safesearch": "off"}, headers=headers)
    r.raise_for_status()
    out = [i["url"] for i in r.json().get("results", []) if i.get("url")]
    if date_from or date_to:
        fresh = f"{date_from or '1990-01-01'}to{date_to or date.today().isoformat()}"
        r = await client.get(BRAVE_WEB, params={"q": query, "count": "20", "freshness": fresh}, headers=headers)
        if r.status_code == 200:
            out.extend(i["url"] for i in r.json().get("web", {}).get("results", []) if i.get("url"))
    return out


async def mojeek_pages(client: httpx.AsyncClient, key: str, query: str,
                       date_from: str | None, date_to: str | None) -> list[str]:
    """Mojeek: an independent search engine with its own crawler."""
    params = {"q": query, "api_key": key, "fmt": "json", "t": "100"}
    if date_from:
        params["since"] = date_from.replace("-", "")
    if date_to:
        params["before"] = date_to.replace("-", "")
    r = await client.get(MOJEEK_API, params=params)
    r.raise_for_status()
    return _urls_in(r.json().get("response", {}).get("results", []))


def _unix_date(value) -> str | None:
    try:
        return date.fromtimestamp(int(value)).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


async def flickr_pages(client: httpx.AsyncClient, key: str, query: str,
                       date_from: str | None, date_to: str | None) -> list[DirectImage]:
    """Flickr photo search (needs a key), limited to when photos were uploaded."""
    params = {"method": "flickr.photos.search", "api_key": key, "text": query, "sort": "relevance",
              "per_page": "250", "format": "json", "nojsoncallback": "1", "content_types": "0",
              "extras": "url_l,url_c,url_z,date_upload"}
    if date_from:
        params["min_upload_date"] = date_from
    if date_to:
        params["max_upload_date"] = date_to
    r = await client.get(FLICKR_API, params=params)
    r.raise_for_status()
    data = r.json()
    if data.get("stat") != "ok":
        raise RuntimeError(data.get("message", "Flickr refused the request"))
    out = []
    for p in data.get("photos", {}).get("photo", []):
        img = p.get("url_l") or p.get("url_c") or p.get("url_z")
        if img and p.get("owner") and p.get("id"):
            out.append(DirectImage(img, f"https://www.flickr.com/photos/{p['owner']}/{p['id']}/",
                                   p.get("title") or None, _unix_date(p.get("dateupload"))))
    return out


def _tags(terms: list[str]) -> list[str]:
    return [t.strip().replace(" ", "") for t in terms if t and t.strip()]


async def flickr_feed(client: httpx.AsyncClient, terms: list[str],
                      date_from: str | None, date_to: str | None) -> list[DirectImage]:
    """Flickr's public photo feed by tag: free, no key, the 20 newest photos per tag."""
    out = []
    for tag in _tags(terms)[:3]:
        r = await client.get(FLICKR_FEED, params={"tags": tag, "format": "json", "nojsoncallback": "1"})
        r.raise_for_status()
        for item in r.json().get("items", []):
            small = (item.get("media") or {}).get("m")
            if not small or not item.get("link"):
                continue
            posted = parse_date(item.get("published"))
            if (date_from and posted and posted < date_from) or (date_to and posted and posted > date_to):
                continue
            # The feed links the 240px version; _b is the 1024px one.
            out.append(DirectImage(small.replace("_m.", "_b."), item["link"], item.get("title") or None, posted))
    return out


def _tumblr_images(post: dict) -> list[str]:
    urls = []
    for ph in post.get("photos") or []:
        u = (ph.get("original_size") or {}).get("url")
        if u:
            urls.append(u)
    for block in post.get("content") or []:  # newer post format
        if block.get("type") == "image" and block.get("media"):
            best = max(block["media"], key=lambda m: m.get("width") or 0)
            if best.get("url"):
                urls.append(best["url"])
    for field_name in ("body", "caption"):
        urls += re.findall(r'<img[^>]+src="([^"]+)"', post.get(field_name) or "")
    return list(dict.fromkeys(urls))


async def tumblr_posts(client: httpx.AsyncClient, key: str, terms: list[str],
                       date_from: str | None, date_to: str | None,
                       pages: int = 3) -> tuple[list[DirectImage], list[str]]:
    """Tumblr posts by tag through the official API (free key).

    Returns the pictures in matching posts, and the RSS feeds of the blogs that posted
    them, so the crawler can look through more of those blogs.
    """
    images: list[DirectImage] = []
    blogs: list[str] = []
    before = None
    if date_to:
        before = int(datetime.fromisoformat(date_to).timestamp()) + 86400
    for tag in [t for t in terms if t][:3]:
        cursor = before
        for _ in range(pages):
            params = {"tag": tag, "api_key": key, "filter": "text"}
            if cursor:
                params["before"] = str(cursor)
            r = await client.get(TUMBLR_TAGGED, params=params)
            if r.status_code == 401:
                raise RuntimeError("Tumblr did not accept the key")
            r.raise_for_status()
            posts = r.json().get("response") or []
            if not posts:
                break
            for post in posts:
                posted = _unix_date(post.get("timestamp"))
                if date_from and posted and posted < date_from:
                    continue
                for u in _tumblr_images(post):
                    images.append(DirectImage(u, post.get("post_url") or u, post.get("summary") or None, posted))
                if post.get("blog_name"):
                    feed = f"https://{post['blog_name']}.tumblr.com/rss"
                    if feed not in blogs:
                        blogs.append(feed)
            cursor = min(int(p.get("timestamp") or 0) for p in posts)
            if not cursor or (date_from and (_unix_date(cursor) or "") < date_from):
                break
    return images, blogs


async def naver_blog_posts(client: httpx.AsyncClient, key_id: str, key: str, terms: list[str],
                           date_from: str | None, date_to: str | None,
                           pages: int = 3) -> tuple[list[str], list[str], dict[str, str]]:
    """Naver Blog search through NAVER API HUB (keys from Naver Cloud Platform).

    Returns matching posts (as their mobile pages, which hold the pictures directly), the
    RSS feeds of the blogs that wrote them, and each post's date.
    """
    from .extract import naver_blog, readable_url

    posts: list[str] = []
    feeds: list[str] = []
    dates: dict[str, str] = {}
    headers = {"X-NCP-APIGW-API-KEY-ID": key_id, "X-NCP-APIGW-API-KEY": key}
    query = " ".join(t for t in terms if t)
    for page in range(pages):
        r = await client.get(NAVER_BLOG_SEARCH, headers=headers,
                             params={"query": query, "display": "100", "start": str(1 + page * 100), "sort": "sim"})
        if r.status_code in (401, 403):
            raise RuntimeError("Naver did not accept the keys")
        r.raise_for_status()
        items = r.json().get("items", [])
        for it in items:
            link = it.get("link")
            if not link:
                continue
            posted = parse_date(it.get("postdate"))
            if posted and ((date_from and posted < date_from) or (date_to and posted > date_to)):
                continue
            url = readable_url(link)
            posts.append(url)
            if posted:
                dates[url] = posted
            nb = naver_blog(link)
            if nb:
                feed = f"https://rss.blog.naver.com/{nb[0]}.xml"
                if feed not in feeds:
                    feeds.append(feed)
        if len(items) < 100:
            break
    return posts, feeds, dates


async def daum_search(client: httpx.AsyncClient, key: str, terms: list[str],
                      date_from: str | None, date_to: str | None,
                      image_pages: int = 3, text_pages: int = 2) -> tuple[list, list[str], dict[str, str]]:
    """Kakao's Daum Search (a free REST API key from developers.kakao.com).

    Image search hands over pictures with the page that shows them; blog and café search
    give posts (mostly Tistory, Naver and Daum café) to crawl, plus each Tistory blog's RSS
    feed. Daum has no date filter, so results are dropped here by their date.
    """
    from .extract import naver_blog, readable_url, tistory_blog

    headers = {"Authorization": f"KakaoAK {key}"}
    query = " ".join(t for t in terms if t)
    pictures: list = []
    pages: list[str] = []
    dates: dict[str, str] = {}

    def in_window(d: str | None) -> bool:
        return not d or not ((date_from and d < date_from) or (date_to and d > date_to))

    async def get(kind: str, page: int, size: int) -> dict:
        r = await client.get(DAUM_SEARCH + kind, headers=headers,
                             params={"query": query, "sort": "accuracy", "page": str(page), "size": str(size)})
        if r.status_code in (401, 403):
            raise RuntimeError("Kakao did not accept the key (use the app's REST API key)")
        r.raise_for_status()
        return r.json()

    for page in range(1, image_pages + 1):
        data = await get("image", page, 80)
        for d in data.get("documents", []):
            img, doc = d.get("image_url"), d.get("doc_url")
            when = parse_date(d.get("datetime"))
            if img and doc and in_window(when):
                pictures.append(DirectImage(img, readable_url(doc), d.get("display_sitename") or None, when))
        if data.get("meta", {}).get("is_end", True):
            break
    for kind in ("blog", "cafe"):
        for page in range(1, text_pages + 1):
            data = await get(kind, page, 50)
            for d in data.get("documents", []):
                url, when = d.get("url"), parse_date(d.get("datetime"))
                if not url or not in_window(when):
                    continue
                url = readable_url(url)
                pages.append(url)
                if when:
                    dates[url] = when
                if name := tistory_blog(url):
                    pages.append(f"https://{name}.tistory.com/rss")
                elif nb := naver_blog(url):
                    pages.append(f"https://rss.blog.naver.com/{nb[0]}.xml")
            if data.get("meta", {}).get("is_end", True):
                break
    return pictures, list(dict.fromkeys(pages)), dates


def explain(e: Exception, settings) -> str:
    """A short, plain error message with every key removed from it."""
    if isinstance(e, httpx.HTTPStatusError):
        code = e.response.status_code
        if code in (401, 403):
            text = "the service did not accept the key. Check the key in Settings."
        elif code == 429:
            text = "too many requests for now; try again later."
        else:
            text = f"the service answered with error {code}."
    else:
        text = str(e).split("\n")[0]
    text = re.sub(r"(api_key|key|token)=[^&\s']+", r"\1=***", text)
    for k in SECRET_KEYS:
        v = getattr(settings, k, "")
        if v and len(v) > 3 and v != "public":
            text = text.replace(v, "***")
    return text


def _urls_in(items) -> list[str]:
    return [i["url"] for i in items if isinstance(i, dict) and isinstance(i.get("url"), str)]


async def find_start_points(
    *, embedder, settings, image: Image.Image | None, words: str | None, keyword: str | None,
    date_from: str | None, date_to: str | None, transport: httpx.AsyncBaseTransport | None = None,
    youtube_quota=None,
) -> StartPoints:
    sp = StartPoints()
    if image is not None:
        sp.description = await asyncio.to_thread(describe, embedder, image)
    # Your own words lead; with an image, its top description is added for context.
    terms = [t for t in [keyword, words] if t]
    if image is not None:
        terms += [d for d in sp.description[: (1 if terms else 2)] if d not in terms]
    query = " ".join(terms)
    key = settings.serpapi_key

    async with httpx.AsyncClient(headers={"User-Agent": settings.user_agent}, timeout=60.0,
                                 transport=transport) as client:
        async def run(name: str, coro) -> tuple[str, list]:
            try:
                got = await coro
                if isinstance(got, tuple):  # (pictures or pages, more pages[, dates])
                    if len(got) > 2:
                        sp.dates.update(got[2])
                    return name, list(got[0]) + list(got[1])
                return name, list(got)
            except (httpx.HTTPError, RuntimeError, ValueError, KeyError) as e:
                sp.notes.append(f"{name} failed: {explain(e, settings)}")
                return name, []

        def take(found: tuple[str, list]) -> None:
            for u in found[1]:
                if isinstance(u, DirectImage):
                    sp.add_direct(u, found[0])
                else:
                    sp.add(u, found[0])

        # Sources that look at the picture itself come first, then text searches.
        if key and image is not None:
            take(await run("Google Lens", lens_pages(client, key, image, keyword)))
        elif image is not None:
            sp.notes.append("Without a SerpApi key nothing searches by the picture itself, so start points "
                            "come from words only and close copies are found mostly by luck. A free SerpApi "
                            "account (250 searches a month) is enough for about 125 hunts.")
        if query:
            jobs = []
            if key:
                jobs.append(run("Google Images", google_images_pages(client, key, query, date_from, date_to)))
            if settings.brave_key:
                jobs.append(run("Brave Search", brave_pages(client, settings.brave_key, query, date_from, date_to)))
            if settings.mojeek_key:
                jobs.append(run("Mojeek", mojeek_pages(client, settings.mojeek_key, query, date_from, date_to)))
            if settings.flickr_key:
                jobs.append(run("Flickr", flickr_pages(client, settings.flickr_key, query, date_from, date_to)))
            else:
                jobs.append(run("Flickr feed", flickr_feed(client, terms, date_from, date_to)))
            if settings.naver_client_id and settings.naver_client_secret:
                jobs.append(run("Naver Blog", naver_blog_posts(client, settings.naver_client_id,
                                                               settings.naver_client_secret, terms,
                                                               date_from, date_to)))
            if settings.kakao_key:
                jobs.append(run("Daum (Kakao)", daum_search(client, settings.kakao_key, terms,
                                                            date_from, date_to)))
            if settings.youtube_key:
                from .youtube import Quota, SearchReport, search_videos
                yt_quota = youtube_quota if youtube_quota is not None else Quota()
                yt = SearchReport()
                jobs.append(run("YouTube", search_videos(
                    client, settings.youtube_key, query, date_from, date_to, settings.youtube_searches_per_hunt,
                    yt_quota, settings.youtube_languages, settings.youtube_regions, yt)))
            if settings.tumblr_key:
                jobs.append(run("Tumblr", tumblr_posts(client, settings.tumblr_key, terms, date_from, date_to)))
            jobs += [
                run("Openverse", openverse_pages(client, query)),
                run("Wikimedia Commons", commons_pages(client, query)),
                run("Internet Archive", archive_items(client, query, date_from, date_to)),
                run("Marginalia", marginalia_pages(client, settings.marginalia_key, query)),
            ]
            for found in await asyncio.gather(*jobs):  # in parallel, added in a fixed order
                take(found)
            if settings.youtube_key and yt.searches:
                left = yt_quota.searches_left()
                sp.notes.append(f"YouTube: {yt.searches} search{'es' if yt.searches != 1 else ''} gave {yt.videos} videos"
                                + (f" ({yt.full_slices} crowded date slices searched deeper)" if yt.full_slices else "")
                                + f"; {left} of {yt_quota.to_dict()['searches_per_day']} searches left today.")
            elif settings.youtube_key and yt.stopped:
                sp.notes.append(f"YouTube skipped: {yt.stopped}. It resets at midnight Pacific time.")
        missing = [n for n, k in (("SerpApi", key), ("Brave", settings.brave_key),
                                  ("Tumblr", settings.tumblr_key)) if not k]
        if missing:
            sp.notes.append("No key for " + " or ".join(missing) + " in Settings, so those were skipped.")
    return sp


def hosts_of(urls: list[str]) -> list[str]:
    seen: list[str] = []
    for u in urls:
        h = urlparse(u).netloc
        if h and h not in seen:
            seen.append(h)
    return seen
