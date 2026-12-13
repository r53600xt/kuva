"""A polite, focused crawler.

It fetches pages, pulls out their images, fingerprints them into the shared index and,
when a hunt has a target (an image or words), keeps the matches and steers towards the
sites that produce them. It obeys robots.txt and waits between requests to each host.
"""

from __future__ import annotations

import asyncio
import heapq
import io
import itertools
import time
from collections import defaultdict
from dataclasses import dataclass, field
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx
import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import Settings
from .db import Database
from .dates import parse_date
from .embed import Embedder
from .match import (FINGERPRINT_VERSION, Fingerprint, dhash_hex, hashes_to_arrays, hex_to_int, near_copies,
                    picture_score)
from .extract import FoundImage, PageInfo, expand_seed, looks_like_feed, parse_feed, parse_page
from .search import TEXT_SCALE, blend
from .storage import ThumbStore, enforce_cap, perceptual_hash
from .youtube import channel_address, channel_uploads, resolve_channel
from .wayback import (ARCHIVE_BACKOFF_S, ARCHIVE_DELAY_S, ARCHIVE_HOST, archived_url, cdx_query_url,
                      cdx_snapshots_url, is_archive_url, month_key, parse_archive_url, parse_cdx,
                      parse_wayback_link, spread, window)

MAX_PAGE_BYTES = 5_000_000
MAX_IMAGE_BYTES = 15_000_000
Image.MAX_IMAGE_PIXELS = 80_000_000


def _decode(data: bytes) -> Image.Image | None:
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        return im
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        return None


@dataclass
class Target:
    vector: np.ndarray | None = None        # the picture (CLIP)
    phash: str | None = None
    threshold: float = 0.8
    text_vector: np.ndarray | None = None   # the words, if any
    image_weight: float = 0.5
    exact_distance: int = 8
    fp: Fingerprint | None = None           # the picture's full fingerprint (CLIP, DINOv2, hashes)
    gate: object | None = None              # words.WordGate: found pictures must show the words

    def fingerprint(self) -> Fingerprint | None:
        if self.fp is not None:
            return self.fp
        if self.vector is None and not self.phash:
            return None
        return Fingerprint(clip=self.vector, phash=self.phash,
                           phashes=[hex_to_int(self.phash)] if self.phash else [])


# Best-first crawling: after this many pages on one site without a single close match,
# and nothing even nearly close, Kuva stops following that site's links.
PRUNE_AFTER_PAGES = 40
PRUNE_MARGIN = 0.12
# A site with this many dated pages, all newer than the window and none inside it,
# is treated as too new and skipped.
TOO_NEW_AFTER_PAGES = 8
RDAP_URL = "https://rdap.org/domain/"
SECOND_LEVELS = {"co", "com", "net", "org", "ac", "gov", "edu", "ne", "or", "go", "gv", "nom"}


def registered_domain(host: str) -> str:
    """example.co.uk from www.example.co.uk; a rough rule, good enough for age checks."""
    labels = host.lower().split(":")[0].strip(".").split(".")
    if len(labels) >= 3 and labels[-2] in SECOND_LEVELS and len(labels[-1]) == 2:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


# How many of the closest pictures a hunt remembers for its report.
CLOSEST_KEPT = 60
# How strongly a page's best score moves its links forward (in link-depth units).
LINK_SCORE_WEIGHT = 5.0
NEUTRAL_SCORE = 0.65


@dataclass
class CrawlJob:
    seeds: list[str]
    max_pages: int = 5_000
    max_hours: float | None = None
    max_depth: int = 3
    follow_other_sites: bool = False
    # Per-hunt limits: stop when this many matches are found, or this much disk is used.
    max_results: int | None = None
    max_disk_mb: float | None = None
    target: Target | None = None
    # Internet Archive: also crawl archived copies of the start sites from this date range.
    use_wayback: bool = False
    wayback_from: str | None = None   # ISO date
    wayback_to: str | None = None     # ISO date
    wayback_pages_per_site: int = 2000
    # Archived copies of each start page (or pasted calendar link), spread across the dates.
    wayback_snapshots: int = 12
    # Shown in the status: how the start points were chosen (automatic start points).
    start_info: dict | None = None
    # Pictures a source handed over directly (seeds.DirectImage), e.g. from Flickr or Tumblr.
    direct: list = field(default_factory=list)
    # Posting dates a source already told us for page addresses (e.g. from a blog search API).
    known_dates: dict = field(default_factory=dict)
    # Which source chose each start address (e.g. "Google Lens"), for the hunt report.
    seed_sources: dict = field(default_factory=dict)
    # Posted-online window for the crawl itself. Pictures on pages dated outside it are
    # skipped, and so are sites whose domain was registered after it ends. Pages with no
    # date are kept unless keep_undated is off (most pages carry no date).
    date_from: str | None = None   # ISO date
    date_to: str | None = None     # ISO date
    keep_undated: bool = True
    check_domain_age: bool = True

    def date_filter(self) -> bool:
        return bool(self.date_from or self.date_to)

    def in_range(self, d: str | None) -> bool:
        if not d:
            return self.keep_undated
        return (not self.date_from or d >= self.date_from) and (not self.date_to or d <= self.date_to)


@dataclass
class CrawlStatus:
    state: str = "idle"              # idle, running, finished, cancelled, failed
    stop_reason: str | None = None
    started_at: float | None = None
    pages: int = 0
    images: int = 0
    matches: int = 0
    disk_bytes: int = 0
    errors: int = 0
    blocked_by_robots: int = 0
    archived_pages: int = 0
    throttled: int = 0
    current: str | None = None
    start_info: dict | None = None
    pruned_sites: int = 0            # sites dropped as dead ends during a hunt
    skipped_by_date: int = 0         # pages whose pictures were skipped: dated outside the window
    sites_too_new: int = 0           # sites skipped: registered, or all pages dated, after the window
    # Hunt report: the closest pictures seen (even below the match level), how scores
    # were spread, and how close each start source got.
    closest: list = field(default_factory=list)          # [score, image id], best first
    score_buckets: dict = field(default_factory=dict)    # "0.6–0.7" -> count
    sources: dict = field(default_factory=dict)          # source -> {pages, images, best, matches}
    notes: list = field(default_factory=list)            # things worth telling, e.g. YouTube use
    youtube_channels: int = 0                            # channels whose uploads were read
    match_ids: list[int] = field(default_factory=list)
    good_hosts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["match_ids"] = list(self.match_ids)
        d["closest"] = [list(x) for x in self.closest]
        d["elapsed_s"] = round(time.time() - self.started_at, 1) if self.started_at else 0
        return d


class Crawler:
    def __init__(self, db: Database, thumbs: ThumbStore, embedder: Embedder, settings: Settings,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.db = db
        self.thumbs = thumbs
        self.embedder = embedder
        self.settings = settings
        self.transport = transport
        self.status = CrawlStatus()
        from .youtube import Quota
        self.youtube_quota = Quota()  # the app swaps in one kept in the data folder
        self._cancel = asyncio.Event()
        self._robots: dict[str, RobotFileParser | None] = {}
        self._host_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._host_next: dict[str, float] = defaultdict(float)
        self._host_delay: dict[str, float] = {}
        self._embed_lock = asyncio.Lock()
        self._domain_dates: dict[str, str | None] = {}
        self._domain_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    def cancel(self) -> None:
        self._cancel.set()
        if self.status.state == "running":
            self.status.state = "stopping"

    # ---- politeness -------------------------------------------------------

    async def _wait_turn(self, host: str) -> None:
        lock = self._host_locks[host]
        async with lock:
            default = self.settings.per_host_delay_s
            if host == ARCHIVE_HOST:
                default = max(default, ARCHIVE_DELAY_S)
            delay = self._host_delay.get(host, default)
            now = time.monotonic()
            wait = self._host_next[host] - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._host_next[host] = time.monotonic() + delay

    async def _allowed(self, client: httpx.AsyncClient, url: str) -> bool:
        p = urlparse(url)
        origin = f"{p.scheme}://{p.netloc}"
        if origin not in self._robots:
            rp: RobotFileParser | None = RobotFileParser()
            try:
                await self._wait_turn(p.netloc)
                r = await client.get(origin + "/robots.txt")
                if r.status_code in (401, 403):
                    rp.disallow_all = True
                elif r.status_code >= 400:
                    rp.allow_all = True
                else:
                    rp.parse(r.text.splitlines())
                    cd = rp.crawl_delay(self.settings.user_agent)
                    if cd:
                        self._host_delay[p.netloc] = max(float(cd), self.settings.per_host_delay_s)
            except httpx.HTTPError:
                rp = None  # unreachable robots.txt: treat as allowed, like most crawlers
            self._robots[origin] = rp
        rp = self._robots[origin]
        return True if rp is None else rp.can_fetch(self.settings.user_agent, url)

    async def _get(self, client: httpx.AsyncClient, url: str, limit: int,
                   referer: str | None = None) -> httpx.Response | None:
        if not await self._allowed(client, url):
            self.status.blocked_by_robots += 1
            return None
        host = urlparse(url).netloc
        await self._wait_turn(host)
        try:
            # Like a browser, say which page an image is shown on; some image servers
            # (Naver's, for one) only serve pictures to their own pages.
            headers = {"Referer": referer} if referer else None
            async with client.stream("GET", url, headers=headers) as r:
                if r.status_code in (429, 503):
                    self._back_off(host, r.headers.get("retry-after"))
                    return None
                if r.status_code != 200:
                    return None
                chunks, size = [], 0
                async for chunk in r.aiter_bytes():
                    size += len(chunk)
                    if size > limit:
                        return None
                    chunks.append(chunk)
                r._content = b"".join(chunks)
                return r
        except (httpx.HTTPError, UnicodeError):
            self.status.errors += 1
            return None

    def _back_off(self, host: str, retry_after: str | None) -> None:
        """The site asked us to slow down: pause all requests to it for a while."""
        self.status.throttled += 1
        try:
            wait = float(retry_after) if retry_after else 0.0
        except ValueError:
            wait = 0.0
        wait = max(wait, ARCHIVE_BACKOFF_S if host == ARCHIVE_HOST else 60.0)
        self._host_next[host] = max(self._host_next[host], time.monotonic() + wait)

    async def _cdx(self, client: httpx.AsyncClient, query: str) -> list:
        r = await self._get(client, query, MAX_PAGE_BYTES * 4)
        if r is None:
            return []
        try:
            return parse_cdx(r.json())
        except ValueError:
            self.status.errors += 1
            return []

    async def _wayback_captures(self, client: httpx.AsyncClient, job: CrawlJob) -> list[tuple[str, bool]]:
        """Archived copies to crawl, each with whether its links should be followed.

        Pasted calendar links give copies of that page spread across the dates (or, for
        example.com/*, the first copy of every address). With "also crawl archive copies",
        each start page gets the same spread, plus the first copy of every address of
        the first 10 sites.
        """
        out: list[tuple[str, bool]] = []
        n = job.wayback_snapshots
        normal: list[str] = []
        for seed in job.seeds:
            link = parse_wayback_link(seed)
            if link is None:
                normal.append(seed)
            elif link.calendar:
                lo, hi = window(link.year, job.wayback_from, job.wayback_to)
                caps = await self._cdx(client, cdx_snapshots_url(link.target, lo, hi, link.match,
                                                                  job.wayback_pages_per_site if link.match != "exact" else 20000))
                if link.match == "exact":
                    caps = spread(caps, n)
                out.extend((c.raw_url, True) for c in caps)
        if job.use_wayback:
            for seed in normal[:10]:
                caps = await self._cdx(client, cdx_snapshots_url(seed, job.wayback_from, job.wayback_to))
                out.extend((c.raw_url, True) for c in spread(caps, n))
            hosts: list[str] = []
            for seed in normal:
                h = urlparse(seed).netloc
                if h and h not in hosts:
                    hosts.append(h)
            for host in hosts[:10]:  # the archive is slow; only the first sites' history
                caps = await self._cdx(client, cdx_query_url(host, job.wayback_from, job.wayback_to,
                                                             job.wayback_pages_per_site))
                out.extend((c.raw_url, False) for c in caps)
        return list(dict.fromkeys(out))

    # ---- images -----------------------------------------------------------

    async def _domain_registered(self, client: httpx.AsyncClient, host: str) -> str | None:
        """When the site's domain was registered (ISO date), from RDAP. None if unknown."""
        domain = registered_domain(host)
        if domain in self._domain_dates:
            return self._domain_dates[domain]
        lock = self._domain_locks[domain]
        async with lock:
            if domain in self._domain_dates:
                return self._domain_dates[domain]
            found = None
            try:
                r = await client.get(RDAP_URL + domain, headers={"Accept": "application/rdap+json"}, timeout=15.0)
                if r.status_code == 200:
                    for ev in r.json().get("events", []):
                        if ev.get("eventAction") == "registration":
                            found = parse_date(ev.get("eventDate"))
                            break
            except (httpx.HTTPError, ValueError):
                pass
            self._domain_dates[domain] = found
            return found

    def _source(self, origin: str) -> dict:
        return self.status.sources.setdefault(origin, {"pages": 0, "images": 0, "best": 0.0, "matches": 0})

    def _record(self, origin: str, img_id: int, score: float, matched: bool) -> None:
        st = self.status
        src = self._source(origin)
        src["images"] += 1
        src["best"] = round(max(src["best"], score), 3)
        src["matches"] += int(matched)
        lo = min(0.9, max(0.0, int(score * 10) / 10))
        key = "below 0.5" if lo < 0.5 else f"{lo:.1f}–{lo + 0.1:.1f}"
        st.score_buckets[key] = st.score_buckets.get(key, 0) + 1
        if img_id:
            heapq.heappush(st.closest, (round(score, 4), img_id))
            if len(st.closest) > CLOSEST_KEPT:
                heapq.heappop(st.closest)

    async def _process_images(self, client, page, job: CrawlJob,
                              budget_bytes: float | None, origin: str = "your start addresses") -> tuple[int, float | None]:
        """Fetch, fingerprint and store a page's pictures.

        Returns (new matches, best score on the page, or None if it had no new pictures);
        the score steers the crawl.
        """
        loaded = []
        for found in page.images:
            if self._cancel.is_set() or self.db.has_image(found.url):
                continue
            r = await self._get(client, found.url, MAX_IMAGE_BYTES, referer=page.url)
            if r is None or not r.headers.get("content-type", "").startswith("image/"):
                continue
            im = await asyncio.to_thread(_decode, r.content)
            if im is None or min(im.size) < self.settings.min_image_side:
                continue
            published, source = page.published, getattr(page, "date_source", None) or ("page" if page.published else None)
            if not published and (lm := parse_date(r.headers.get("last-modified"))):
                published, source = lm, "last-modified"
            loaded.append((found, im, published, source))
        if not loaded:
            return 0, None

        ims = [x[1] for x in loaded]
        async with self._embed_lock:
            vecs = await asyncio.to_thread(self.embedder.embed_images, ims)
            visual = None
            if hasattr(self.embedder, "embed_visual"):
                visual = await asyncio.to_thread(self.embedder.embed_visual, ims)

        t = job.target
        fp = t.fingerprint() if t else None
        scores = np.zeros(len(loaded), dtype=np.float32)
        near = np.zeros(len(loaded), dtype=bool)
        words_only = None  # with words required and no picture: passing the words is the match
        words_ok = np.ones(len(loaded), dtype=bool)  # with words required: does it show them?
        # Hashing, thumbnails and database writes run off the event loop, so the page,
        # the Stop button and the status stay responsive during a busy crawl.
        phashes, dhashes = await asyncio.to_thread(
            lambda: ([perceptual_hash(im) for im in ims], [dhash_hex(im) for im in ims]))
        if t:
            vis_sims = None
            if fp is not None and fp.visual is not None and visual is not None and visual.shape[1] == len(fp.visual):
                vis_sims = visual @ fp.visual
            pic = picture_score(vecs @ fp.clip, vis_sims) if fp is not None and fp.clip is not None else None
            shows_words = None
            if t.gate is not None:
                shows_words, word_scores = t.gate.check(vecs)
                sim = pic if pic is not None else np.minimum(1.0, word_scores * TEXT_SCALE)
            else:
                sim = blend(pic, vecs @ t.text_vector if t.text_vector is not None else None, t.image_weight)
            if sim is not None:
                scores = np.asarray(sim, dtype=np.float32)
            if shows_words is not None:
                words_ok = shows_words
            if shows_words is not None and pic is None:
                words_only = shows_words
            if shows_words is not None:
                # A picture without the words can't match, and counts for little when
                # steering the crawl.
                scores = np.where(shows_words, scores, scores * 0.5).astype(np.float32)
            if fp is not None:
                near = near_copies(fp, *hashes_to_arrays(phashes), *hashes_to_arrays(dhashes),
                                   t.exact_distance, vis_sims)

        def store() -> list[tuple[int, int]]:
            out = []
            for i, ((found, im, published, source), vec) in enumerate(zip(loaded, vecs)):
                rel, nbytes = self.thumbs.save(found.url, im)
                img_id = self.db.add_image(
                    url=found.url, page_url=page.url, page_title=page.title, alt=found.alt,
                    width=im.width, height=im.height, phash=phashes[i], embedding=vec,
                    published=published, date_source=source, thumb_path=rel, nbytes=nbytes,
                    visual=visual[i] if visual is not None else None, dhash=dhashes[i],
                    fp_version=FINGERPRINT_VERSION if visual is not None else 0,
                )
                out.append((img_id, nbytes))
            return out

        stored = await asyncio.to_thread(store)
        new_matches = 0
        host = urlparse(page.url).netloc
        for i, ((img_id, nbytes), vec) in enumerate(zip(stored, vecs)):
            self.status.images += 1
            self.status.disk_bytes += nbytes + len(vec) * 2 + (visual.shape[1] * 2 if visual is not None else 0)
            if words_only is not None:
                good = bool(words_only[i])
            else:
                good = bool(t) and bool(words_ok[i]) and scores[i] >= t.threshold
            matched = bool(t and img_id and (near[i] or good))
            if t:
                self._record(origin, img_id, 1.0 if near[i] else float(scores[i]), matched)
            if matched:
                self.status.matches += 1
                self.status.match_ids.append(img_id)
                self.status.good_hosts[host] = self.status.good_hosts.get(host, 0) + 1
                new_matches += 1
        best = 1.0 if near.any() else float(scores.max())
        return new_matches, best

    # ---- main loop --------------------------------------------------------

    def _stop_reason(self, job: CrawlJob, deadline: float | None) -> str | None:
        if self._cancel.is_set():
            return "cancelled"
        if self.status.pages >= job.max_pages:
            return "page limit reached"
        if deadline and time.monotonic() >= deadline:
            return "time limit reached"
        if job.max_results and self.status.matches >= job.max_results:
            return "result limit reached"
        if job.max_disk_mb and self.status.disk_bytes >= job.max_disk_mb * 1_000_000:
            return "disk limit for this search reached"
        return None

    async def run(self, job: CrawlJob) -> CrawlStatus:
        self.status = CrawlStatus(state="running", started_at=time.time(), start_info=job.start_info)
        self._cancel.clear()
        deadline = time.monotonic() + job.max_hours * 3600 if job.max_hours else None
        # Wayback links: a calendar is a list of captures (asked from the archive below),
        # a snapshot is crawled in its raw form.
        # YouTube channels: read through the API, never crawled as pages.
        yt_channels = [s for s in job.seeds if channel_address(s)]
        job_seeds = [s for s in job.seeds if s not in yt_channels]
        archive_links = {s: parse_wayback_link(s) for s in job_seeds}
        archive_links = {s: w for s, w in archive_links.items() if w}
        plain = [s if s not in archive_links else archived_url(archive_links[s].timestamp,
                                                                archive_links[s].target, "id_")
                 for s in job_seeds if s not in archive_links or not archive_links[s].calendar]
        seeds = list(dict.fromkeys(u for s in plain for u in expand_seed(s)))
        known_dates: dict[str, str] = dict(job.known_dates)
        seed_hosts = {urlparse(s).netloc for s in seeds if not is_archive_url(s)}
        # Sites whose archived copies may be followed from link to link inside the archive.
        archive_hosts = {w.host for w in archive_links.values()}
        if job.use_wayback:
            archive_hosts |= {h.lower() for h in seed_hosts}
        archive_bare = {h.removeprefix("www.") for h in archive_hosts}
        archive_seen: set[tuple[str, str]] = set()
        counter = itertools.count()
        frontier: list[tuple[float, int, str, int]] = []
        queued: set[str] = set()
        origin_of: dict[str, str] = {}
        for s0, s1 in zip([s for s in job_seeds if s not in archive_links or not archive_links[s].calendar], plain):
            for u in expand_seed(s1):
                origin_of.setdefault(u, job.seed_sources.get(s0, "your start addresses"))
        for s in seeds:
            heapq.heappush(frontier, (0.0, next(counter), s, 0))
            queued.add(s)
        in_flight = 0
        cond = asyncio.Condition()
        wayback_pending = job.use_wayback or any(w.calendar for w in archive_links.values())

        headers = {"User-Agent": self.settings.user_agent}
        n = max(1, self.settings.max_concurrency)
        limits = httpx.Limits(max_connections=n + 10, max_keepalive_connections=min(n, 200))
        async with httpx.AsyncClient(headers=headers, follow_redirects=True, timeout=20.0,
                                     limits=limits, transport=self.transport) as client:

            async def handle(url: str, depth: int) -> None:
                self.status.current = url
                host = urlparse(url).netloc
                if site_of(url) in pruned:
                    return
                if job.date_to and job.check_domain_age and host != ARCHIVE_HOST:
                    registered = await self._domain_registered(client, host)
                    if registered and registered > job.date_to:
                        if host not in pruned:
                            pruned.add(host)
                            self.status.sites_too_new += 1
                        return
                r = await self._get(client, url, MAX_PAGE_BYTES)
                self.db.mark_page(url)
                self.status.pages += 1
                if r is None:
                    return
                ctype = r.headers.get("content-type", "")
                if "html" not in ctype:
                    if ("xml" in ctype or "rss" in ctype or "atom" in ctype) and looks_like_feed(ctype, r.text):
                        await handle_feed(r, depth, url)
                    return
                # The archive sends a link to the copy nearest in time; that copy's date counts.
                final = str(r.url)
                archived = parse_archive_url(final) if is_archive_url(final) else (
                    parse_archive_url(url) if is_archive_url(url) else None)
                if archived and final != url:
                    self.db.mark_page(final)
                try:
                    page = await asyncio.to_thread(parse_page, r.text, archived[1] if archived else str(r.url))
                except Exception:  # malformed HTML should never stop a night's crawl
                    self.status.errors += 1
                    return
                if not page.published and (d := known_dates.get(url) or known_dates.get(page.url)):
                    page.published, page.date_source = d, "page"
                if archived:
                    ts, original = archived
                    self.status.archived_pages += 1
                    capture_date = f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}"
                    # The capture proves the page was online by then; the page's own
                    # date is better when it is earlier.
                    if page.published and page.published <= capture_date:
                        page.date_source = "page"
                    else:
                        page.published, page.date_source = capture_date, "wayback"
                    page.url = archived_url(ts, original)
                    for img in page.images:
                        img.url = archived_url(ts, img.url, "im_")
                    page.links = archive_links_of(page.links, ts, capture_date)
                origin = origin_of.get(url, "your start addresses")
                if job.target is not None:
                    self._source(origin)["pages"] += 1
                if job.date_filter():
                    note_page_date(host, page.published)
                    if not job.in_range(page.published):
                        # Dated outside the window: don't download its pictures, but its
                        # links may still lead to pages from the right time.
                        self.status.skipped_by_date += 1
                        page.images = []
                _, best = await self._process_images(client, page, job, job.max_disk_mb, origin)
                note_host(final if archived else url, best)
                if depth < job.max_depth:
                    await queue_links(page.links, depth, best, origin)

            # ---- best-first: which links to follow first, and which sites to give up on
            host_pages: dict[str, int] = defaultdict(int)
            host_best: dict[str, float] = defaultdict(float)
            pruned: set[str] = set()

            dated_in: dict[str, int] = defaultdict(int)
            dated_after: dict[str, int] = defaultdict(int)

            def note_page_date(h: str, d: str | None) -> None:
                """A site whose dated pages are all newer than the window is too new."""
                if not d or not job.date_to or h == ARCHIVE_HOST:
                    return
                if d > job.date_to:
                    dated_after[h] += 1
                else:
                    dated_in[h] += 1
                if dated_after[h] >= TOO_NEW_AFTER_PAGES and not dated_in[h] and h not in pruned:
                    pruned.add(h)
                    self.status.sites_too_new += 1

            def site_of(url: str) -> str:
                """The site a page belongs to; for an archived copy, the original site."""
                if is_archive_url(url) and (a := parse_archive_url(url)):
                    return urlparse(a[1]).netloc.lower()
                return urlparse(url).netloc

            def archive_links_of(links: list[str], ts: str, capture_date: str) -> list[str]:
                """Links inside an archived copy, as archive addresses from about the same time.

                Only the sites being crawled in the archive (or any site, with "follow links to
                other websites"), and not from copies outside the dates, so the crawl doesn't
                drift into other years.
                """
                if (job.wayback_from and capture_date < job.wayback_from) or \
                        (job.wayback_to and capture_date > job.wayback_to):
                    return []
                out = []
                for link in links:
                    lhost = urlparse(link).netloc.lower()
                    if not lhost or is_archive_url(link):
                        continue
                    if not job.follow_other_sites and lhost.removeprefix("www.") not in archive_bare:
                        continue
                    key = month_key(ts, link)
                    if key in archive_seen:
                        continue
                    archive_seen.add(key)
                    out.append(archived_url(ts, link, "id_"))
                return out

            def note_host(url: str, best: float | None) -> None:
                if job.target is None or best is None:
                    return
                h = site_of(url)
                host_pages[h] += 1
                host_best[h] = max(host_best[h], best)
                if (h not in pruned and host_pages[h] >= PRUNE_AFTER_PAGES and not self.status.good_hosts.get(h)
                        and host_best[h] < job.target.threshold - PRUNE_MARGIN):
                    pruned.add(h)
                    self.status.pruned_sites += 1

            def priority(depth: int, best: float | None, lhost: str) -> float:
                # Lower is sooner. Links from pages whose pictures came close go first;
                # sites that produced matches go first; deeper links go later.
                bonus = min(self.status.good_hosts.get(lhost, 0), 20) * 0.5
                if job.target is None:
                    closeness = 0.0
                else:  # a page without new pictures counts as middling
                    closeness = LINK_SCORE_WEIGHT * (1.0 - (NEUTRAL_SCORE if best is None else best))
                return depth + 1 + closeness - bonus

            async def queue_links(links: list[str], depth: int, best: float | None = None,
                                  origin: str = "your start addresses") -> None:
                for link in links:
                    if link in queued:
                        continue
                    origin_of.setdefault(link, origin)
                    lhost = urlparse(link).netloc
                    if not job.follow_other_sites and lhost not in seed_hosts and lhost != ARCHIVE_HOST:
                        continue
                    if site_of(link) in pruned:
                        continue
                    queued.add(link)
                    async with cond:
                        heapq.heappush(frontier, (priority(depth, best, lhost), next(counter), link, depth + 1))
                        cond.notify()

            async def handle_feed(r: httpx.Response, depth: int, feed_url: str) -> None:
                try:
                    posts = await asyncio.to_thread(parse_feed, r.text, str(r.url))
                except Exception:
                    self.status.errors += 1
                    return
                best_any = None
                feed_origin = origin_of.get(str(r.url)) or origin_of.get(feed_url, "your start addresses")
                for post in posts:
                    if post.published:
                        known_dates.setdefault(post.url, post.published)
                    if self._stop_reason(job, deadline):
                        return
                    if job.date_filter():
                        note_page_date(urlparse(post.url).netloc, post.published)
                        if not job.in_range(post.published):
                            self.status.skipped_by_date += 1
                            continue
                    _, best = await self._process_images(client, post, job, job.max_disk_mb, feed_origin)
                    if best is not None:
                        best_any = best if best_any is None else max(best_any, best)
                    if depth < job.max_depth:
                        await queue_links([post.url], depth, best, feed_origin)
                note_host(str(r.url), best_any)

            direct_sem = asyncio.Semaphore(8)
            direct_seen: set[str] = set()
            yt_followed: set[str] = set()
            yt_queue: list[str] = []  # channels to read next
            yt_key = self.settings.youtube_key

            async def take_direct(item) -> None:
                """A picture handed over by a source: fetch, fingerprint and match it."""
                if item.page_url in direct_seen and item.channel:
                    return  # the same video from another search or list
                direct_seen.add(item.page_url)
                async with direct_sem:
                    if self._stop_reason(job, deadline):
                        return
                    if job.date_filter() and not job.in_range(item.published):
                        self.status.skipped_by_date += 1
                        return
                    page = PageInfo(url=item.page_url, title=item.title, published=item.published,
                                    date_source="page" if item.published else None,
                                    images=[FoundImage(item.image_url, item.title)])
                    new, best = await self._process_images(client, page, job, job.max_disk_mb,
                                                            getattr(item, "source", "") or "pictures from sources")
                # A video that came close: the rest of its channel is worth a look.
                if (item.channel and yt_key and job.target is not None and item.channel not in yt_followed
                        and len(yt_followed) < self.settings.youtube_channels_per_hunt
                        and (new or (best is not None and best >= job.target.threshold - PRUNE_MARGIN))):
                    yt_followed.add(item.channel)
                    yt_queue.append(item.channel)

            async def read_channel(channel_id: str, pages: int, source: str) -> None:
                try:
                    videos = await channel_uploads(client, yt_key, channel_id, pages, self.youtube_quota)
                except (httpx.HTTPError, RuntimeError, ValueError) as e:
                    note = f"YouTube channel list failed: {str(e).split(chr(10))[0]}"
                    if note not in self.status.notes:
                        self.status.notes.append(note)
                    return
                self.status.youtube_channels += 1
                for v in videos:
                    v.source = source
                await asyncio.gather(*(take_direct(v) for v in videos))

            async def follow_channels() -> None:
                """Channels of videos that came close, and the channels those lead to."""
                while yt_queue and not self._stop_reason(job, deadline):
                    await read_channel(yt_queue.pop(0), 4, "YouTube channels that came close")

            async def add_direct() -> None:
                await asyncio.gather(*(take_direct(i) for i in job.direct))
                await follow_channels()

            async def add_channels() -> None:
                if not yt_key:
                    self.status.notes.append("YouTube channel addresses need a YouTube key in Settings; "
                                             "Kuva doesn't crawl YouTube's pages or its channel feeds, "
                                             "which YouTube's robots.txt forbids.")
                    return
                for url in yt_channels:
                    try:
                        cid = await resolve_channel(client, yt_key, url, self.youtube_quota)
                    except (httpx.HTTPError, RuntimeError, ValueError) as e:
                        self.status.notes.append(f"YouTube: {str(e).split(chr(10))[0]}")
                        return
                    if not cid:
                        self.status.notes.append(f"YouTube couldn't find the channel {url}.")
                        continue
                    yt_followed.add(cid)
                    await read_channel(cid, self.settings.youtube_channel_pages, "your YouTube channels")
                await follow_channels()

            async def add_wayback() -> None:
                nonlocal wayback_pending
                try:
                    for u, follow in await self._wayback_captures(client, job):
                        if u not in queued:
                            queued.add(u)
                            if a := parse_archive_url(u):
                                archive_seen.add(month_key(a[0], a[1]))
                            origin_of.setdefault(u, "Internet Archive copies")
                            async with cond:
                                heapq.heappush(frontier, (0.5, next(counter), u, 0 if follow else job.max_depth))
                                cond.notify()
                finally:
                    async with cond:
                        wayback_pending = False
                        cond.notify_all()

            async def worker() -> None:
                nonlocal in_flight
                while True:
                    async with cond:
                        while (not frontier and (in_flight > 0 or wayback_pending)
                               and not self._stop_reason(job, deadline)):
                            await cond.wait()
                        if self._stop_reason(job, deadline) or (not frontier and in_flight == 0
                                                                 and not wayback_pending):
                            cond.notify_all()
                            return
                        _, _, url, depth = heapq.heappop(frontier)
                        in_flight += 1
                    try:
                        if not self.db.page_seen(url) or depth == 0:
                            await handle(url, depth)
                    finally:
                        async with cond:
                            in_flight -= 1
                            cond.notify_all()

            try:
                coros = [worker() for _ in range(max(1, self.settings.max_concurrency))]
                if wayback_pending:
                    coros.append(add_wayback())
                if job.direct:
                    coros.append(add_direct())
                if yt_channels:
                    coros.append(add_channels())
                tasks = [asyncio.create_task(c) for c in coros]

                async def stop_now() -> None:
                    # Stop means stop: abandon downloads in progress and waits between
                    # requests, instead of letting every worker finish its current page.
                    # Everything already saved stays in the index.
                    await self._cancel.wait()
                    for t in tasks:
                        t.cancel()

                stopper = asyncio.create_task(stop_now())
                try:
                    results = await asyncio.gather(*tasks, return_exceptions=True)
                finally:
                    stopper.cancel()
                failures = [r for r in results if isinstance(r, Exception)]
                if failures:
                    raise failures[0]
                reason = self._stop_reason(job, deadline) or "nothing left to crawl"
                self.status.state = "cancelled" if reason == "cancelled" else "finished"
                self.status.stop_reason = reason
            except Exception as e:  # report, don't crash the app
                self.status.state = "failed"
                self.status.stop_reason = f"{type(e).__name__}: {e}"
            finally:
                self.status.current = None
                self.status.closest.sort(reverse=True)
                # The size cap can delete many thumbnails; do it off the event loop. The
                # page already shows the crawl as stopped or finished meanwhile.
                await asyncio.to_thread(enforce_cap, self.db, self.thumbs, self.settings.shared_cap_mb * 1_000_000,
                                        set(self.status.match_ids))
        return self.status
