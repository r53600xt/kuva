"""The local web app: search page, crawl control and settings."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from .config import Settings
from .crawler import Crawler, CrawlJob, Target
from .db import Database
from .embed import Embedder, load_embedder
from .search import Query, SearchIndex
from .seeds import find_start_points
from .storage import ThumbStore, perceptual_hash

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
        self.crawl_task: asyncio.Task | None = None

    def query_from(self, image_bytes: bytes | None, words: str | None):
        vector, text_vector, phash, im = None, None, None, None
        if image_bytes:
            try:
                im = Image.open(io.BytesIO(image_bytes))
                im.load()
            except (UnidentifiedImageError, OSError):
                raise HTTPException(400, "That file isn't an image Kuva can read.")
            vector = self.embedder.embed_images([im])[0]
            phash = perceptual_hash(im)
        if words:
            text_vector = self.embedder.embed_text(words)
        return vector, text_vector, phash, im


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


def create_app(kuva: Kuva) -> FastAPI:
    app = FastAPI(title="Kuva")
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
        similar_only: bool = Form(False),
        offset: int = Form(0),
        image_weight: float = Form(50),
        page_size: int = Form(200),
    ):
        data = await image.read() if image and image.filename else None
        vector, text_vector, phash, im = await asyncio.to_thread(kuva.query_from, data, words.strip() or None)
        weight = min(100.0, max(0.0, image_weight)) / 100
        q = Query(
            vector=vector, text_vector=text_vector, image_weight=weight, phash=phash,
            keyword=keyword.strip() or None,
            date_from=date_from or None, date_to=date_to or None,
            include_undated=include_undated, limit=int(limit) if limit.strip().isdigit() and int(limit) > 0 else None,
            min_similarity=kuva.settings.similarity_threshold if similar_only else 0.0,
        )
        page_size = max(1, min(page_size, 200))
        results, total = await asyncio.to_thread(kuva.index.search_page, q, max(0, offset), page_size)
        out = {"count": len(results), "total": total, "offset": offset, "page_size": page_size,
               "indexed": kuva.db.count(), "results": [r.to_dict() for r in results]}
        if vector is None and text_vector is None:
            return out  # browsing or filtering only: keep the last hunt target
        # Remember the query so "hunt for more" can use it as the crawl target.
        pending_target.clear()
        pending_target.update(vector=vector, text_vector=text_vector, image_weight=weight, phash=phash, image=im, words=words.strip() or None,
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
        has_target = pending_target.get("vector") is not None or pending_target.get("text_vector") is not None
        if auto and not (use_last_search and has_target):
            raise HTTPException(400, "Give start addresses, or run a search first and tick "
                                     "'Hunt for my last search image' so Kuva can pick start points itself.")
        target = None
        if use_last_search and has_target:
            target = Target(vector=pending_target.get("vector"), phash=pending_target.get("phash"),
                            text_vector=pending_target.get("text_vector"),
                            image_weight=pending_target.get("image_weight", 0.5),
                            threshold=kuva.settings.similarity_threshold,
                            exact_distance=kuva.settings.exact_hash_distance)
        job = CrawlJob(seeds=seeds, max_pages=req.max_pages, max_hours=req.max_hours,
                       max_depth=req.max_depth, follow_other_sites=req.follow_other_sites,
                       max_results=req.max_results, max_disk_mb=req.max_disk_mb, target=target,
                       use_wayback=req.use_wayback, wayback_from=req.wayback_from or None,
                       wayback_to=req.wayback_to or None, wayback_pages_per_site=req.wayback_pages_per_site)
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
                    date_from=last.get("date_from"), date_to=last.get("date_to"))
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
            job.start_info = info
            await kuva.crawler.run(job)

        kuva.crawl_task = asyncio.create_task(auto_hunt())
        return {"started": True, "seeds": [], "hunting": True, "auto": True}

    @app.get("/api/crawl")
    def crawl_status():
        return kuva.crawler.status.to_dict()

    @app.delete("/api/crawl")
    def stop_crawl():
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
                "indexed": kuva.db.count()}

    @app.post("/api/settings")
    def set_settings(values: dict):
        from .config import SECRET_KEYS
        for k in SECRET_KEYS:
            if values.get(k) == "set":
                values.pop(k)  # the page shows "set" instead of the real key; keep the real one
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
