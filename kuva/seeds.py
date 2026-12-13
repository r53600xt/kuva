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

import io
from dataclasses import dataclass, field
from urllib.parse import quote, urlparse

import httpx
import numpy as np
from PIL import Image

SERPAPI_SEARCH = "https://serpapi.com/search"
SERPAPI_UPLOAD = "https://serpapi.com/image"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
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
class StartPoints:
    description: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)  # url -> why it was chosen
    notes: list[str] = field(default_factory=list)          # problems worth telling the user

    def add(self, url: str | None, reason: str) -> None:
        if not url or not url.startswith(("http://", "https://")) or url in self.reasons:
            return
        self.urls.append(url)
        self.reasons[url] = reason

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.reasons.values():
            out[r] = out.get(r, 0) + 1
        return out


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


async def lens_pages(client: httpx.AsyncClient, key: str, image: Image.Image, keyword: str | None) -> list[str]:
    up = await client.post(SERPAPI_UPLOAD, data={"api_key": key},
                           files={"image": ("query.jpg", _jpeg_under_limit(image), "image/jpeg")})
    up.raise_for_status()
    image_id = up.json().get("image_id")
    if not image_id:
        raise RuntimeError(up.json().get("error", "upload failed"))
    params = {"engine": "google_lens", "image_id": image_id, "api_key": key}
    if keyword:
        params["q"] = keyword
    r = await client.get(SERPAPI_SEARCH, params=params)
    r.raise_for_status()
    data = r.json()
    if "error" in data:
        raise RuntimeError(data["error"])
    items = data.get("exact_matches", []) + data.get("visual_matches", [])
    return [i["link"] for i in items if i.get("link")]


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


async def find_start_points(
    *, embedder, settings, image: Image.Image | None, words: str | None, keyword: str | None,
    date_from: str | None, date_to: str | None, transport: httpx.AsyncBaseTransport | None = None,
) -> StartPoints:
    sp = StartPoints()
    if image is not None:
        import asyncio
        sp.description = await asyncio.to_thread(describe, embedder, image)
    terms = [t for t in [keyword, words] if t] or sp.description[:2]
    query = " ".join(terms)
    key = settings.serpapi_key

    async with httpx.AsyncClient(headers={"User-Agent": settings.user_agent}, timeout=60.0,
                                 transport=transport) as client:
        if key and image is not None:
            try:
                for u in await lens_pages(client, key, image, keyword):
                    sp.add(u, "Google Lens")
            except (httpx.HTTPError, RuntimeError, ValueError) as e:
                sp.notes.append(f"Google Lens failed: {e}")
        if key and query:
            try:
                for u in await google_images_pages(client, key, query, date_from, date_to):
                    sp.add(u, "Google Images")
            except (httpx.HTTPError, RuntimeError, ValueError) as e:
                sp.notes.append(f"Google Images failed: {e}")
        if not key:
            sp.notes.append("No SerpApi key in Settings, so Google Lens and Google Images were skipped.")
        if query:
            try:
                for u in await commons_pages(client, query):
                    sp.add(u, "Wikimedia Commons")
            except (httpx.HTTPError, ValueError) as e:
                sp.notes.append(f"Wikimedia Commons failed: {e}")
    return sp


def hosts_of(urls: list[str]) -> list[str]:
    seen: list[str] = []
    for u in urls:
        h = urlparse(u).netloc
        if h and h not in seen:
            seen.append(h)
    return seen
