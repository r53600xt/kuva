"""Search the local index by image and/or words, with date and keyword filters."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass

import numpy as np

from .db import Database
from .storage import hash_distance


@dataclass
class Query:
    vector: np.ndarray | None = None     # CLIP fingerprint of the query image or words
    phash: str | None = None             # perceptual hash of the query image
    keyword: str | None = None           # matched against alt text and page title
    date_from: str | None = None         # ISO date, inclusive
    date_to: str | None = None           # ISO date, inclusive
    include_undated: bool = True
    limit: int = 300
    min_similarity: float = 0.0


@dataclass
class Result:
    id: int
    url: str
    page_url: str
    page_title: str | None
    alt: str | None
    thumb: str
    similarity: float
    exact: bool
    published: str | None
    date_source: str | None
    width: int
    height: int

    def to_dict(self) -> dict:
        return asdict(self)


class SearchIndex:
    """Holds all fingerprints in memory as one matrix; reloads when the database changes."""

    def __init__(self, db: Database, exact_distance: int = 8):
        self.db = db
        self.exact_distance = exact_distance
        self._lock = threading.Lock()
        self._version = -1
        self._ids = np.zeros(0, dtype=np.int64)
        self._mat = np.zeros((0, 0), dtype=np.float32)
        self._hashes: list[str] = []

    def _refresh(self) -> None:
        with self._lock:
            if self._version != self.db.version:
                self._ids, self._mat, self._hashes = self.db.all_embeddings()
                self._version = self.db.version

    def search(self, q: Query) -> list[Result]:
        self._refresh()
        ids, mat, hashes = self._ids, self._mat, self._hashes
        if len(ids) == 0:
            return []

        if q.vector is not None:
            sims = mat @ q.vector.astype(np.float32)
        else:
            sims = np.zeros(len(ids), dtype=np.float32)

        exact = np.zeros(len(ids), dtype=bool)
        if q.phash:
            exact = np.array([hash_distance(q.phash, h) <= self.exact_distance for h in hashes])

        # Exact copies first, then by similarity.
        score = sims + exact.astype(np.float32) * 10.0
        order = np.argsort(-score)
        if q.vector is not None:
            order = [i for i in order if exact[i] or sims[i] >= q.min_similarity]

        # Fetch rows in chunks and filter until we have enough.
        out: list[Result] = []
        kw = (q.keyword or "").lower().split()
        step = max(q.limit * 2, 200)
        for start in range(0, len(order), step):
            chunk = [int(ids[i]) for i in order[start:start + step]]
            rows = self.db.get_images(chunk)
            for i in order[start:start + step]:
                row = rows.get(int(ids[i]))
                if row is None:
                    continue
                if kw:
                    text = f"{row.alt or ''} {row.page_title or ''} {row.page_url}".lower()
                    if not all(w in text for w in kw):
                        continue
                if row.published:
                    if q.date_from and row.published < q.date_from:
                        continue
                    if q.date_to and row.published > q.date_to:
                        continue
                elif (q.date_from or q.date_to) and not q.include_undated:
                    continue
                out.append(Result(
                    id=row.id, url=row.url, page_url=row.page_url, page_title=row.page_title,
                    alt=row.alt, thumb=row.thumb_path, similarity=round(float(sims[i]), 4),
                    exact=bool(exact[i]), published=row.published, date_source=row.date_source,
                    width=row.width, height=row.height,
                ))
                if len(out) >= q.limit:
                    break
            if len(out) >= q.limit:
                break
        self.db.touch([r.id for r in out])
        return out
