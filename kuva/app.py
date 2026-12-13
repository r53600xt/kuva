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
        vector, phash = None, None
        if image_bytes:
            try:
                im = Image.open(io.BytesIO(image_bytes))
                im.load()
            except (UnidentifiedImageError, OSError):
                raise HTTPException(400, "That file isn't an image Kuva can read.")
            vector = self.embedder.embed_images([im])[0]
            phash = perceptual_hash(im)
        elif words:
            vector = self.embedder.embed_text(words)
        return vector, phash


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
        return FileResponse(STATIC / "index.html")

    @app.post("/api/search")
    async def search(
        image: UploadFile | None = File(None),
        words: str = Form(""),
        keyword: str = Form(""),
        date_from: str = Form(""),
        date_to: str = Form(""),
        include_undated: bool = Form(True),
        limit: int = Form(300),
        similar_only: bool = Form(True),
    ):
        data = await image.read() if image and image.filename else None
        vector, phash = await asyncio.to_thread(kuva.query_from, data, words.strip() or None)
        q = Query(
            vector=vector, phash=phash, keyword=keyword.strip() or None,
            date_from=date_from or None, date_to=date_to or None,
            include_undated=include_undated, limit=max(1, min(limit, 5000)),
            min_similarity=kuva.settings.similarity_threshold if (similar_only and data) else 0.0,
        )
        results = await asyncio.to_thread(kuva.index.search, q)
        # Remember the query so "hunt for more" can use it as the crawl target.
        pending_target.clear()
        pending_target.update(vector=vector, phash=phash)
        return {"count": len(results), "indexed": kuva.db.count(), "results": [r.to_dict() for r in results]}

    @app.post("/api/crawl")
    async def start_crawl(req: CrawlRequest, use_last_search: bool = False):
        if kuva.crawl_task and not kuva.crawl_task.done():
            raise HTTPException(409, "A crawl is already running.")
        seeds = [s.strip() for s in req.seeds if s.strip()]
        seeds = [s if s.startswith(("http://", "https://")) else "https://" + s for s in seeds]
        if not seeds:
            raise HTTPException(400, "Give at least one start address. Automatic start points arrive in stage 3.")
        target = None
        if use_last_search and pending_target.get("vector") is not None:
            target = Target(vector=pending_target["vector"], phash=pending_target.get("phash"),
                            threshold=kuva.settings.similarity_threshold,
                            exact_distance=kuva.settings.exact_hash_distance)
        job = CrawlJob(seeds=seeds, max_pages=req.max_pages, max_hours=req.max_hours,
                       max_depth=req.max_depth, follow_other_sites=req.follow_other_sites,
                       max_results=req.max_results, max_disk_mb=req.max_disk_mb, target=target,
                       use_wayback=req.use_wayback, wayback_from=req.wayback_from or None,
                       wayback_to=req.wayback_to or None, wayback_pages_per_site=req.wayback_pages_per_site)
        kuva.crawl_task = asyncio.create_task(kuva.crawler.run(job))
        return {"started": True, "seeds": seeds, "hunting": target is not None}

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

    @app.get("/api/settings")
    def get_settings():
        return {"settings": kuva.settings.public_dict(), "index_mb": round(kuva.db.total_bytes() / 1e6, 1),
                "indexed": kuva.db.count()}

    @app.post("/api/settings")
    def set_settings(values: dict):
        if values.get("serpapi_key") == "set":
            values.pop("serpapi_key")
        try:
            kuva.settings.update(values)
        except (TypeError, ValueError) as e:
            raise HTTPException(400, f"Invalid setting: {e}")
        kuva.settings.save(kuva.data_dir)
        kuva.index.exact_distance = kuva.settings.exact_hash_distance
        return get_settings()

    return app
