"""SQLite storage for crawled pages, images and their fingerprints."""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY,
    url TEXT NOT NULL UNIQUE,
    page_url TEXT NOT NULL,
    page_title TEXT,
    alt TEXT,
    width INTEGER,
    height INTEGER,
    phash TEXT NOT NULL,
    embedding BLOB NOT NULL,
    published TEXT,          -- ISO date when the image was posted online, if known
    date_source TEXT,        -- where the date came from: page, wayback, last-modified
    thumb_path TEXT NOT NULL,
    bytes INTEGER NOT NULL,  -- disk used by this entry (thumbnail + fingerprint)
    added_at REAL NOT NULL,
    last_used REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS images_published ON images(published);
CREATE INDEX IF NOT EXISTS images_last_used ON images(last_used);

CREATE TABLE IF NOT EXISTS pages (
    url TEXT PRIMARY KEY,
    fetched_at REAL NOT NULL
);
"""


@dataclass
class Matrix:
    ids: np.ndarray
    clip: np.ndarray             # float16, one row per image
    visual: np.ndarray | None    # float16, NaN rows for images without one yet
    phashes: list[str]
    dhashes: list[str | None]

    @classmethod
    def empty(cls) -> "Matrix":
        return cls(np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float16), None, [], [])


@dataclass
class ImageRow:
    id: int
    url: str
    page_url: str
    page_title: str | None
    alt: str | None
    width: int
    height: int
    phash: str
    published: str | None
    date_source: str | None
    thumb_path: str


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.executescript(SCHEMA)
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(images)")}
        # Added in 0.5: the visual fingerprint (DINOv2), a second hash, and which
        # fingerprint version an image has, so older images can be brought up to date.
        for name, kind in (("visual", "BLOB"), ("dhash", "TEXT"), ("fp_version", "INTEGER NOT NULL DEFAULT 0")):
            if name not in cols:
                self.conn.execute(f"ALTER TABLE images ADD COLUMN {name} {kind}")
        self.conn.execute("CREATE INDEX IF NOT EXISTS images_fp_version ON images(fp_version)")
        self.conn.commit()
        self.lock = threading.Lock()
        # Bumped on every write so the search index knows to reload.
        self.version = 0

    def close(self) -> None:
        self.conn.close()

    def has_image(self, url: str) -> bool:
        with self.lock:
            return self.conn.execute("SELECT 1 FROM images WHERE url=?", (url,)).fetchone() is not None

    def page_seen(self, url: str) -> bool:
        with self.lock:
            return self.conn.execute("SELECT 1 FROM pages WHERE url=?", (url,)).fetchone() is not None

    def mark_page(self, url: str) -> None:
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO pages(url, fetched_at) VALUES (?, ?)", (url, time.time()))
            self.conn.commit()

    def add_image(
        self,
        *,
        url: str,
        page_url: str,
        page_title: str | None,
        alt: str | None,
        width: int,
        height: int,
        phash: str,
        embedding: np.ndarray,
        published: str | None,
        date_source: str | None,
        thumb_path: str,
        nbytes: int,
        visual: np.ndarray | None = None,
        dhash: str | None = None,
        fp_version: int = 0,
    ) -> int:
        emb = np.asarray(embedding, dtype=np.float16).tobytes()
        vis = np.asarray(visual, dtype=np.float16).tobytes() if visual is not None else None
        now = time.time()
        with self.lock:
            cur = self.conn.execute(
                """INSERT OR IGNORE INTO images(url, page_url, page_title, alt, width, height, phash,
                       embedding, published, date_source, thumb_path, bytes, added_at, last_used,
                       visual, dhash, fp_version)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (url, page_url, page_title, alt, width, height, phash, emb, published, date_source,
                 thumb_path, nbytes + len(emb) + len(vis or b""), now, now, vis, dhash, fp_version),
            )
            self.conn.commit()
            self.version += 1
            return cur.lastrowid or 0

    def all_embeddings(self) -> "Matrix":
        """Every fingerprint, for the in-memory search index."""
        with self.lock:
            rows = self.conn.execute("SELECT id, embedding, phash, visual, dhash FROM images ORDER BY id").fetchall()
        if not rows:
            return Matrix.empty()
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        clip = np.stack([np.frombuffer(r[1], dtype=np.float16) for r in rows])
        vis_rows = [r[3] for r in rows]
        visual = None
        known = [v for v in vis_rows if v]
        if known:
            dim = len(known[0]) // 2
            visual = np.full((len(rows), dim), np.nan, dtype=np.float16)
            for i, v in enumerate(vis_rows):
                if v and len(v) == dim * 2:
                    visual[i] = np.frombuffer(v, dtype=np.float16)
        return Matrix(ids, clip, visual, [r[2] for r in rows], [r[4] for r in rows])

    def outdated(self, version: int, limit: int) -> list[tuple[int, str]]:
        with self.lock:
            return self.conn.execute(
                "SELECT id, thumb_path FROM images WHERE fp_version < ? LIMIT ?", (version, limit)).fetchall()

    def count_outdated(self, version: int) -> int:
        with self.lock:
            return int(self.conn.execute("SELECT COUNT(*) FROM images WHERE fp_version < ?", (version,)).fetchone()[0])

    def update_fingerprints(self, rows: list[tuple[int, np.ndarray | None, str | None]], version: int) -> None:
        """Store the visual fingerprint and dhash worked out later for older images."""
        with self.lock:
            for img_id, vis, dhash in rows:
                blob = np.asarray(vis, dtype=np.float16).tobytes() if vis is not None else None
                self.conn.execute(
                    """UPDATE images SET visual=COALESCE(?, visual), dhash=COALESCE(?, dhash), fp_version=?,
                           bytes=bytes + ? WHERE id=?""",
                    (blob, dhash, version, len(blob or b""), img_id))
            self.conn.commit()
            self.version += 1

    def get_images(self, ids: list[int]) -> dict[int, ImageRow]:
        if not ids:
            return {}
        out: dict[int, ImageRow] = {}
        with self.lock:
            for chunk_start in range(0, len(ids), 500):
                chunk = ids[chunk_start:chunk_start + 500]
                q = ",".join("?" * len(chunk))
                for r in self.conn.execute(
                    f"""SELECT id, url, page_url, page_title, alt, width, height, phash, published,
                               date_source, thumb_path FROM images WHERE id IN ({q})""",
                    chunk,
                ):
                    out[r[0]] = ImageRow(*r)
        return out

    def filter_ids(self, keyword_words: list[str], date_from: str | None, date_to: str | None,
                   include_undated: bool) -> np.ndarray:
        """Ids of images that pass the keyword and posted-online date filters."""
        where, args = [], []
        for w in keyword_words:
            where.append("(COALESCE(alt,'') || ' ' || COALESCE(page_title,'') || ' ' || page_url) LIKE ?")
            args.append(f"%{w}%")
        if date_from or date_to:
            cond, cargs = [], []
            if date_from:
                cond.append("published >= ?")
                cargs.append(date_from)
            if date_to:
                cond.append("published <= ?")
                cargs.append(date_to)
            dated = "(published IS NOT NULL AND " + " AND ".join(cond) + ")"
            where.append(f"({dated} OR published IS NULL)" if include_undated else dated)
            args.extend(cargs)
        sql = "SELECT id FROM images" + (" WHERE " + " AND ".join(where) if where else "")
        with self.lock:
            return np.array([r[0] for r in self.conn.execute(sql, args)], dtype=np.int64)

    def touch(self, ids: list[int]) -> None:
        if not ids:
            return
        now = time.time()
        with self.lock:
            self.conn.executemany("UPDATE images SET last_used=? WHERE id=?", [(now, i) for i in ids])
            self.conn.commit()

    def total_bytes(self) -> int:
        with self.lock:
            return int(self.conn.execute("SELECT COALESCE(SUM(bytes), 0) FROM images").fetchone()[0])

    def count(self) -> int:
        with self.lock:
            return int(self.conn.execute("SELECT COUNT(*) FROM images").fetchone()[0])

    def least_recently_used(self, limit: int) -> list[tuple[int, str, int]]:
        with self.lock:
            return self.conn.execute(
                "SELECT id, thumb_path, bytes FROM images ORDER BY last_used ASC LIMIT ?", (limit,)
            ).fetchall()

    def delete(self, ids: list[int]) -> None:
        with self.lock:
            self.conn.executemany("DELETE FROM images WHERE id=?", [(i,) for i in ids])
            self.conn.commit()
            self.version += 1
