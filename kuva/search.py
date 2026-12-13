"""Search the local index by image and/or words, with date and keyword filters."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass

import numpy as np

from .db import Database, Matrix
from .match import Fingerprint, hashes_to_arrays, hex_to_int, near_copies, picture_score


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


def similarities(mat: np.ndarray, q: np.ndarray, chunk: int = 50_000) -> np.ndarray:
    """mat @ q for a float16 matrix, in float32 chunks to keep memory low."""
    q = q.astype(np.float32)
    out = np.empty(len(mat), dtype=np.float32)
    for i in range(0, len(mat), chunk):
        out[i:i + chunk] = mat[i:i + chunk].astype(np.float32) @ q
    return out


@dataclass
class Query:
    fp: Fingerprint | None = None        # the query image (CLIP, DINOv2, hashes)
    vector: np.ndarray | None = None     # CLIP fingerprint of the query image (when fp is not given)
    text_vector: np.ndarray | None = None  # CLIP fingerprint of the query words
    gate: object | None = None           # words.WordGate: pictures must show the words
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
        self._m = Matrix.empty()
        self._hash_arrays = None

    def _refresh(self) -> None:
        with self._lock:
            if self._version != self.db.version:
                self._m = self.db.all_embeddings()
                self._hash_arrays = (*hashes_to_arrays(self._m.phashes), *hashes_to_arrays(self._m.dhashes))
                self._version = self.db.version

    def picture_scores(self, fp: Fingerprint) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(ids, picture score, near copy) of every indexed image against one picture."""
        self._refresh()
        m = self._m
        if len(m.ids) == 0:
            return m.ids, np.zeros(0, np.float32), np.zeros(0, bool)
        vis = None
        if fp.visual is not None and m.visual is not None and m.visual.shape[1] == len(fp.visual):
            vis = similarities(m.visual, fp.visual)
        scores = np.asarray(picture_score(similarities(m.clip, fp.clip), vis), dtype=np.float32)
        near = near_copies(fp, *self._hash_arrays, self.exact_distance, vis)
        return m.ids, scores, near

    def search(self, q: Query) -> list[Result]:
        """First page of results, as many as `q.limit` (all when it is None)."""
        return self.search_page(q, offset=0, page_size=q.limit or 10**9)[0]

    def search_page(self, q: Query, offset: int = 0, page_size: int = 200) -> tuple[list[Result], int]:
        """One page of results plus the total number of results.

        With neither an image nor words, every indexed image matches, newest first.
        `q.limit` caps the total number of results (None means no cap).
        """
        self._refresh()
        m = self._m
        ids = m.ids
        if len(ids) == 0:
            return [], 0
        fp = q.fp
        if fp is None and (q.vector is not None or q.phash):
            fp = Fingerprint(clip=q.vector, phash=q.phash, phashes=[hex_to_int(q.phash)] if q.phash else [])

        mask = np.ones(len(ids), dtype=bool)
        words = (q.keyword or "").lower().split()
        if words or q.date_from or q.date_to:
            allowed = self.db.filter_ids(words, q.date_from, q.date_to, q.include_undated)
            mask &= np.isin(ids, allowed)

        has_picture = fp is not None and fp.clip is not None
        ranked = has_picture or q.text_vector is not None
        visual_sims = None
        if has_picture and fp.visual is not None and m.visual is not None and m.visual.shape[1] == len(fp.visual):
            visual_sims = similarities(m.visual, fp.visual)  # NaN for images not re-indexed yet
        picture = picture_score(similarities(m.clip, fp.clip), visual_sims) if has_picture else None
        if q.gate is not None:
            # Words decide which pictures count; the picture (if any) ranks them at full strength.
            shows_words, word_scores = q.gate.check(m.clip)
            mask &= shows_words
            sims = picture if picture is not None else word_scores
        else:
            sims = blend(picture, similarities(m.clip, q.text_vector) if q.text_vector is not None else None,
                         q.image_weight)
        if sims is None:
            sims = np.zeros(len(ids), np.float32)
        sims = np.asarray(sims, dtype=np.float32)
        exact = np.zeros(len(ids), dtype=bool)
        if fp is not None and (fp.phashes or fp.dhashes or visual_sims is not None):
            exact = near_copies(fp, *self._hash_arrays, self.exact_distance, visual_sims)
        if ranked and q.min_similarity > 0 and (q.gate is None or has_picture):
            mask &= exact | (sims >= q.min_similarity)

        if ranked or exact.any():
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
