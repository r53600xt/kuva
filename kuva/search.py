"""Search the local index by image and/or words, with date and keyword filters."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass

import numpy as np

from .db import Database
from .storage import hash_distance


# CLIP scores words against pictures on a lower scale than pictures against pictures
# (a good word match is about 0.3, a similar picture about 0.8). Scaling word scores up
# lets the two be blended fairly.
TEXT_SCALE = 2.6


def blend(image_sims, text_sims, image_weight: float):
    """Combine picture and word similarity. Either may be None."""
    if text_sims is not None:
        text_sims = np.minimum(1.0, np.asarray(text_sims) * TEXT_SCALE)
    if image_sims is None:
        return text_sims
    if text_sims is None:
        return image_sims
    w = min(1.0, max(0.0, image_weight))
    return w * np.asarray(image_sims) + (1 - w) * text_sims


@dataclass
class Query:
    vector: np.ndarray | None = None     # CLIP fingerprint of the query image
    text_vector: np.ndarray | None = None  # CLIP fingerprint of the query words
    image_weight: float = 0.5            # 1 = only the picture counts, 0 = only the words
    phash: str | None = None             # perceptual hash of the query image
    keyword: str | None = None           # matched against alt text and page title
    date_from: str | None = None         # ISO date, inclusive
    date_to: str | None = None           # ISO date, inclusive
    include_undated: bool = True
    limit: int | None = None              # cap on the total number of results
    min_similarity: float = 0.0


@dataclass
class Result:
    id: int
    url: str
    page_url: str
    page_title: str | None
    alt: str | None
    thumb: str
    similarity: float | None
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
        """First page of results, as many as `q.limit` (all when it is None)."""
        return self.search_page(q, offset=0, page_size=q.limit or 10**9)[0]

    def search_page(self, q: Query, offset: int = 0, page_size: int = 200) -> tuple[list[Result], int]:
        """One page of results plus the total number of results.

        With neither an image nor words, every indexed image matches, newest first.
        `q.limit` caps the total number of results (None means no cap).
        """
        self._refresh()
        ids, mat, hashes = self._ids, self._mat, self._hashes
        if len(ids) == 0:
            return [], 0

        mask = np.ones(len(ids), dtype=bool)
        words = (q.keyword or "").lower().split()
        if words or q.date_from or q.date_to:
            allowed = self.db.filter_ids(words, q.date_from, q.date_to, q.include_undated)
            mask &= np.isin(ids, allowed)

        ranked = q.vector is not None or q.text_vector is not None
        sims = blend(mat @ q.vector.astype(np.float32) if q.vector is not None else None,
                     mat @ q.text_vector.astype(np.float32) if q.text_vector is not None else None,
                     q.image_weight)
        if sims is None:
            sims = np.zeros(len(ids), np.float32)
        exact = np.zeros(len(ids), dtype=bool)
        if q.phash:
            exact = np.array([hash_distance(q.phash, h) <= self.exact_distance for h in hashes])
        if ranked and q.min_similarity > 0:
            mask &= exact | (sims >= q.min_similarity)

        if ranked or q.phash:
            # Exact copies first, then by similarity.
            order = np.argsort(-(sims + exact.astype(np.float32) * 10.0), kind="stable")
        else:
            order = np.argsort(-ids, kind="stable")  # newest first
        order = order[mask[order]]
        if q.limit:
            order = order[:q.limit]
        total = int(len(order))

        page = order[offset:offset + page_size]
        rows = self.db.get_images([int(ids[i]) for i in page])
        out: list[Result] = []
        for i in page:
            row = rows.get(int(ids[i]))
            if row is None:
                continue
            out.append(Result(
                id=row.id, url=row.url, page_url=row.page_url, page_title=row.page_title,
                alt=row.alt, thumb=row.thumb_path,
                similarity=round(float(sims[i]), 4) if ranked else None,
                exact=bool(exact[i]), published=row.published, date_source=row.date_source,
                width=row.width, height=row.height,
            ))
        self.db.touch([r.id for r in out])
        return out, total
