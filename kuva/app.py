"""The local web app: search page, crawl control and settings."""

from __future__ import annotations

import asyncio
import io
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from .config import SECRET_KEYS, Settings
from .crawler import Crawler, CrawlJob, Target
from .db import Database
from .embed import Embedder, load_embedder
from .search import Query, SearchIndex
from .seeds import find_start_points
from .match import FINGERPRINT_VERSION, dhash_hex, fingerprint
from .storage import ThumbStore

STATIC = Path(__file__).parent / "static"


class Kuva:
    """Everything the app needs, wired together for one data folder."""

    def __init__(self, data_dir: Path, embedder: Embedder | None = None):
        self.data_dir = data_dir
        self.settings = Settings.load(data_dir)
        self.db = Database(data_dir / "index.sqlite")
        self.thumbs = ThumbStore(data_dir / "thumbs")
        self.embedder = embedder or load_embedder(self.settings)
        self.index = SearchIndex(self.db, self.settings.exact_hash_distance)
        self.crawler = Crawler(self.db, self.thumbs, self.embedder, self.settings)
        from .youtube import Quota
        self.youtube_quota = Quota(data_dir / "youtube_quota.json")
        self.crawler.youtube_quota = self.youtube_quota
        self.crawl_task: asyncio.Task | None = None

        self.reindex = {"left": 0, "done": 0, "running": False}

    def query_from(self, image_bytes: bytes | None, words: str | None, crop: str | None = None):
        """Fingerprint the search image (cropped to the chosen box, if any) and the words."""
        fp, text_vector, im = None, None, None
        if image_bytes:
            try:
                im = Image.open(io.BytesIO(image_bytes))
                im.load()
            except (UnidentifiedImageError, OSError):
                raise HTTPException(400, "That file isn't an image Kuva can read.")
            im = ImageOps.exif_transpose(im).convert("RGB")
            im = crop_to(im, crop)
            fp = fingerprint(self.embedder, im)
        if words:
            text_vector = self.embedder.embed_text(words)
        return fp, text_vector, im

    async def update_old_fingerprints(self, batch: int = 64) -> None:
        """Give images indexed before 0.5 the visual fingerprint and second hash.

        Works from the stored thumbnails, so nothing is downloaded again. Runs in the
        background; search works meanwhile and uses CLIP alone for images not done yet.
        """
        if not hasattr(self.embedder, "embed_visual"):
            return
        probe = self.embedder.embed_visual([Image.new("RGB", (32, 32))])
        if probe is None:
            return
        st = self.reindex
        st.update(left=self.db.count_outdated(FINGERPRINT_VERSION), done=0, running=True)
        try:
            while True:
                rows = self.db.outdated(FINGERPRINT_VERSION, batch)
                if not rows:
                    break
                def load(rows=rows):
                    ims, keep, updates = [], [], []
                    for img_id, rel in rows:
                        try:
                            im = Image.open(self.thumbs.root / rel)
                            im.load()
                            ims.append(im.convert("RGB"))
                            keep.append(img_id)
                        except (OSError, UnidentifiedImageError):
                            updates.append((img_id, None, None))  # no thumbnail: leave it on CLIP alone
                    return ims, keep, updates

                ims, keep, updates = await asyncio.to_thread(load)
                if ims:
                    async with self.crawler._embed_lock:
                        vis = await asyncio.to_thread(self.embedder.embed_visual, ims)
                    dh = await asyncio.to_thread(lambda: [dhash_hex(im) for im in ims])
                    updates += [(i, v, d) for i, v, d in zip(keep, vis, dh)]
                await asyncio.to_thread(self.db.update_fingerprints, updates, FINGERPRINT_VERSION)
                st["done"] += len(rows)
                st["left"] = max(0, st["left"] - len(rows))
        finally:
            st["running"] = False


def crop_to(im: Image.Image, crop: str | None) -> Image.Image:
    """Crop to a box given as fractions "left,top,right,bottom" (0–1). Ignores bad input."""
    if not crop:
        return im
    try:
        x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in crop.split(","))
    except ValueError:
        return im
    if x1 - x0 < 0.02 or y1 - y0 < 0.02:
        return im
    w, h = im.size
    box = (int(x0 * w), int(y0 * h), max(int(x1 * w), int(x0 * w) + 1), max(int(y1 * h), int(y0 * h) + 1))
    return im.crop(box)


class CrawlRequest(BaseModel):
    seeds: list[str]
    max_pages: int = 5000
    max_hours: float | None = None
    max_depth: int = 3
    follow_other_sites: bool = False
    max_results: int | None = None
    max_disk_mb: float | None = None
    use_wayback: bool = False
    wayback_from: str | None = None
    wayback_to: str | None = None
    wayback_pages_per_site: int = 2000
    wayback_snapshots: int = 12
    date_from: str | None = None
    date_to: str | None = None
    keep_undated: bool = True


def create_app(kuva: Kuva) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app):
        task = asyncio.create_task(kuva.update_old_fingerprints())
        yield
        task.cancel()

    app = FastAPI(title="Kuva", lifespan=lifespan)
    app.mount("/thumbs", StaticFiles(directory=kuva.thumbs.root), name="thumbs")
    pending_target: dict = {}

    @app.get("/", response_class=HTMLResponse)
    def home():
        # Never cache the page, so an update shows up on the next reload.
        from . import __version__
        html = (STATIC / "index.html").read_text(encoding="utf-8").replace("{{version}}", __version__)
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.post("/api/search")
    async def search(
        image: UploadFile | None = File(None),
        words: str = Form(""),
        keyword: str = Form(""),
        date_from: str = Form(""),
        date_to: str = Form(""),
        include_undated: bool = Form(True),
        limit: str = Form(""),
        similar_only: bool = Form(True),
        offset: int = Form(0),
        image_weight: float = Form(80),
        words_required: bool = Form(True),
        page_size: int = Form(200),
        crop: str = Form(""),
    ):
        data = await image.read() if image and image.filename else None
        fp, text_vector, im = await asyncio.to_thread(kuva.query_from, data, words.strip() or None, crop or None)
        weight = min(100.0, max(0.0, image_weight)) / 100
        gate = None
        if words.strip() and words_required:
            from .words import WordGate
            gate = await asyncio.to_thread(WordGate, kuva.embedder, words.strip())
        q = Query(
            fp=fp, text_vector=text_vector, image_weight=weight, gate=gate,
            keyword=keyword.strip() or None,
            date_from=date_from or None, date_to=date_to or None,
            include_undated=include_undated, limit=int(limit) if limit.strip().isdigit() and int(limit) > 0 else None,
            min_similarity=kuva.settings.similarity_threshold if similar_only else 0.0,
        )
        page_size = max(1, min(page_size, 200))
        results, total = await asyncio.to_thread(kuva.index.search_page, q, max(0, offset), page_size)
        out = {"count": len(results), "total": total, "offset": offset, "page_size": page_size,
               "indexed": kuva.db.count(), "results": [r.to_dict() for r in results]}
        if fp is None and text_vector is None:
            return out  # browsing or filtering only: keep the last hunt target
        # Remember the query so "hunt for more" can use it as the crawl target.
        pending_target.clear()
        pending_target.update(fp=fp, text_vector=text_vector, image_weight=weight, gate=gate, image=im, words=words.strip() or None,
                              keyword=keyword.strip() or None, date_from=date_from or None,
                              date_to=date_to or None)
        return out

    @app.post("/api/crawl")
    async def start_crawl(req: CrawlRequest, use_last_search: bool = False):
        if kuva.crawl_task and not kuva.crawl_task.done():
            raise HTTPException(409, "A crawl is already running.")
        seeds = [s.strip() for s in req.seeds if s.strip()]
        seeds = [s if s.startswith(("http://", "https://")) else "https://" + s for s in seeds]
        auto = not seeds
        has_target = pending_target.get("fp") is not None or pending_target.get("text_vector") is not None
        if auto and not (use_last_search and has_target):
            raise HTTPException(400, "Give start addresses, or run a search first and tick "
                                     "'Hunt for my last search image' so Kuva can pick start points itself.")
        target = None
        if use_last_search and has_target:
            fp = pending_target.get("fp")
            target = Target(fp=fp, vector=fp.clip if fp else None, phash=fp.phash if fp else None,
                            text_vector=pending_target.get("text_vector"),
                            image_weight=pending_target.get("image_weight", 0.5),
                            gate=pending_target.get("gate"),
                            threshold=kuva.settings.similarity_threshold,
                            exact_distance=kuva.settings.exact_hash_distance)
        job = CrawlJob(seeds=seeds, max_pages=req.max_pages, max_hours=req.max_hours,
                       max_depth=req.max_depth, follow_other_sites=req.follow_other_sites,
                       max_results=req.max_results, max_disk_mb=req.max_disk_mb, target=target,
                       use_wayback=req.use_wayback, wayback_from=req.wayback_from or req.date_from or None,
                       wayback_to=req.wayback_to or req.date_to or None, wayback_pages_per_site=req.wayback_pages_per_site,
                       wayback_snapshots=max(1, min(req.wayback_snapshots, 500)),
                       date_from=req.date_from or None, date_to=req.date_to or None, keep_undated=req.keep_undated)
        if not auto:
            kuva.crawl_task = asyncio.create_task(kuva.crawler.run(job))
            return {"started": True, "seeds": seeds, "hunting": target is not None, "auto": False}

        last = dict(pending_target)

        async def auto_hunt():
            from .crawler import CrawlStatus
            kuva.crawler.status = CrawlStatus(state="finding start points")
            try:
                sp = await find_start_points(
                    embedder=kuva.embedder, settings=kuva.settings, image=last.get("image"),
                    words=last.get("words"), keyword=last.get("keyword"),
                    date_from=last.get("date_from"), date_to=last.get("date_to"),
                    youtube_quota=kuva.youtube_quota)
            except Exception as e:  # report on the page instead of hanging
                kuva.crawler.status = CrawlStatus(state="failed", stop_reason=f"Finding start points failed: {e}")
                return
            info = {"description": sp.description, "counts": sp.counts(), "notes": sp.notes}
            if not sp.urls and not sp.direct:
                kuva.crawler.status = CrawlStatus(state="failed", stop_reason="No start points found.",
                                                  start_info=info)
                return
            job.seeds = sp.urls
            job.direct = sp.direct
            job.known_dates = sp.dates
            job.seed_sources = dict(sp.reasons)
            job.start_info = info
            await kuva.crawler.run(job)

        kuva.crawl_task = asyncio.create_task(auto_hunt())
        return {"started": True, "seeds": [], "hunting": True, "auto": True}

    @app.get("/api/crawl")
    def crawl_status():
        return kuva.crawler.status.to_dict()

    @app.delete("/api/crawl")
    def stop_crawl():
        from .crawler import CrawlStatus
        if kuva.crawler.status.state == "finding start points" and kuva.crawl_task:
            kuva.crawl_task.cancel()
            kuva.crawler.status = CrawlStatus(state="cancelled", stop_reason="cancelled")
            return {"stopping": True}
        kuva.crawler.cancel()
        return {"stopping": True}

    @app.get("/api/crawl/matches")
    def crawl_matches():
        rows = kuva.db.get_images(kuva.crawler.status.match_ids)
        return {"results": [
            {"id": r.id, "url": r.url, "page_url": r.page_url, "page_title": r.page_title, "alt": r.alt,
             "thumb": r.thumb_path, "published": r.published, "date_source": r.date_source,
             "width": r.width, "height": r.height, "similarity": None, "exact": None}
            for r in rows.values()
        ]}

    @app.get("/api/crawl/closest")
    def crawl_closest():
        """The closest pictures the last hunt saw, matched or not, with their scores."""
        st = kuva.crawler.status
        best = sorted(st.closest, reverse=True)
        rows = kuva.db.get_images([i for _, i in best])
        return {"threshold": kuva.settings.similarity_threshold, "sources": st.sources,
                "score_buckets": st.score_buckets, "results": [
            {"id": r.id, "url": r.url, "page_url": r.page_url, "page_title": r.page_title, "alt": r.alt,
             "thumb": r.thumb_path, "published": r.published, "date_source": r.date_source,
             "width": r.width, "height": r.height, "similarity": score, "exact": score >= 1.0}
            for score, i in best if (r := rows.get(i))]}

    @app.post("/api/diagnose")
    async def run_diagnosis(image: UploadFile = File(...), crop: str = Form("")):
        """Test whether matching recognises edited copies of a picture (see diagnose.py)."""
        from .diagnose import diagnose
        data = await image.read()
        fp, _, im = await asyncio.to_thread(kuva.query_from, data, None, crop or None)
        async with kuva.crawler._embed_lock:
            report = await asyncio.to_thread(diagnose, kuva.embedder, kuva.index, im, fp,
                                             kuva.settings.similarity_threshold, kuva.settings.exact_hash_distance)
        if report["copies_found"] >= 8 and report["index"]["close"] == 0 and not kuva.settings.serpapi_key:
            report["verdict"] += (" Without a SerpApi key, hunts choose start pages from words only, so they "
                                  "rarely land where your picture is. Adding the free SerpApi key lets Google "
                                  "Lens point the hunt at pages that show this picture.")
        report["reindex"] = dict(kuva.reindex)
        return report

    @app.post("/api/images/delete")
    def delete_images(body: dict):
        ids = [int(i) for i in body.get("ids", [])]
        rows = kuva.db.get_images(ids)
        for r in rows.values():
            kuva.thumbs.delete(r.thumb_path)
        kuva.db.delete(list(rows))
        st = kuva.crawler.status
        gone = set(rows)
        st.match_ids = [i for i in st.match_ids if i not in gone]
        return {"deleted": len(rows), "indexed": kuva.db.count()}

    @app.get("/api/settings")
    def get_settings():
        return {"settings": kuva.settings.public_dict(), "index_mb": round(kuva.db.total_bytes() / 1e6, 1),
                "indexed": kuva.db.count(), "reindex": dict(kuva.reindex),
                "secret_keys": list(SECRET_KEYS), "key_hints": kuva.settings.key_hints(),
                "youtube_quota": kuva.youtube_quota.to_dict()}

    @app.post("/api/settings")
    def set_settings(values: dict):
        for k in SECRET_KEYS:
            if isinstance(values.get(k), str):
                values[k] = values[k].strip()  # pasted keys often carry a space or line break
            if values.get(k) == "set":
                values.pop(k)  # older pages sent "set" instead of the real key; keep the real one
        if values.get("marginalia_key") == "":
            values["marginalia_key"] = "public"
        try:
            kuva.settings.update(values)
        except (TypeError, ValueError) as e:
            raise HTTPException(400, f"Invalid setting: {e}")
        kuva.settings.save(kuva.data_dir)
        kuva.index.exact_distance = kuva.settings.exact_hash_distance
        return get_settings()

    return app
