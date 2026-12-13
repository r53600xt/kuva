"""Thumbnails on disk, and keeping the shared index under its size cap."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import imagehash
from PIL import Image

from .db import Database

THUMB_SIDE = 256


class ThumbStore:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def save(self, image_url: str, image: Image.Image) -> tuple[str, int]:
        """Save a JPEG thumbnail; return (relative path, bytes written)."""
        h = hashlib.sha1(image_url.encode()).hexdigest()
        rel = f"{h[:2]}/{h}.jpg"
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        thumb = image.convert("RGB")
        thumb.thumbnail((THUMB_SIDE, THUMB_SIDE))
        buf = io.BytesIO()
        thumb.save(buf, "JPEG", quality=82)
        path.write_bytes(buf.getvalue())
        return rel, len(buf.getvalue())

    def delete(self, rel: str) -> None:
        try:
            (self.root / rel).unlink()
        except FileNotFoundError:
            pass


def perceptual_hash(image: Image.Image) -> str:
    return str(imagehash.phash(image.convert("RGB")))


def hash_distance(a: str, b: str) -> int:
    return imagehash.hex_to_hash(a) - imagehash.hex_to_hash(b)


def enforce_cap(db: Database, thumbs: ThumbStore, cap_bytes: int, protect: set[int] | None = None) -> int:
    """Delete least recently used images until the index fits. Returns how many were removed."""
    protect = protect or set()
    removed = 0
    total = db.total_bytes()
    while total > cap_bytes:
        batch = [r for r in db.least_recently_used(500) if r[0] not in protect]
        if not batch:
            break
        drop = []
        for img_id, rel, nbytes in batch:
            drop.append(img_id)
            thumbs.delete(rel)
            total -= nbytes
            if total <= cap_bytes:
                break
        db.delete(drop)
        removed += len(drop)
    return removed
