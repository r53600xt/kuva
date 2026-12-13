"""Deciding how close a found picture is to the reference.

Three signals, from loose to strict:
- CLIP: what the picture shows (a tram, a wedding). Also compares pictures with words.
- DINOv2: how the picture looks (composition, shapes, colours). Much better at "this is
  a photo of the same scene" than CLIP, and robust to crops and edits.
- Perceptual hashes (phash and dhash): the same picture, resized, recompressed, recoloured
  or lightly cropped. The reference is hashed in several crops and mirrored, so a copy
  cut down from it still matches.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import imagehash
import numpy as np
from PIL import Image, ImageOps

# Images stored with this version have every fingerprint; older ones get updated in the
# background from their thumbnails.
FINGERPRINT_VERSION = 2

# How the picture score mixes the two models when both are available.
VISUAL_WEIGHT = 0.6
# DINOv2 scores run lower than CLIP's (unrelated pictures score about 0.2 instead of 0.5);
# this maps them onto CLIP's scale so one similarity setting works for both.
VISUAL_FLOOR, VISUAL_SPAN = 0.35, 0.65
# DINOv2 similarity at or above which two pictures count as the same picture.
NEAR_VISUAL = 0.90
# Crops of the reference tried for near-copy detection (share of width and height kept).
CROPS = (1.0, 0.9, 0.8, 0.7)


def phash_hex(im: Image.Image) -> str:
    return str(imagehash.phash(im.convert("RGB")))


def dhash_hex(im: Image.Image) -> str:
    return str(imagehash.dhash(im.convert("RGB")))


def hex_to_int(h: str | None) -> int:
    try:
        return int(h, 16) if h else -1
    except ValueError:
        return -1


@dataclass
class Fingerprint:
    """Everything Kuva compares a found picture with."""
    clip: np.ndarray | None = None
    visual: np.ndarray | None = None
    phash: str | None = None
    phashes: list[int] = field(default_factory=list)  # variants: crops and mirror
    dhashes: list[int] = field(default_factory=list)


def hash_variants(im: Image.Image) -> tuple[list[int], list[int]]:
    im = im.convert("RGB")
    ps, ds = [], []
    for keep in CROPS:
        w, h = im.size
        dx, dy = int(w * (1 - keep) / 2), int(h * (1 - keep) / 2)
        c = im.crop((dx, dy, w - dx, h - dy)) if keep < 1 else im
        for v in (c, ImageOps.mirror(c)):
            ps.append(hex_to_int(phash_hex(v)))
            ds.append(hex_to_int(dhash_hex(v)))
    return ps, ds


def fingerprint(embedder, im: Image.Image) -> Fingerprint:
    ps, ds = hash_variants(im)
    vis = embedder.embed_visual([im]) if hasattr(embedder, "embed_visual") else None
    return Fingerprint(clip=embedder.embed_images([im])[0], visual=None if vis is None else vis[0],
                       phash=phash_hex(im), phashes=ps, dhashes=ds)


def picture_score(clip_sims, visual_sims):
    """One score for 'how much does it look like the reference', on CLIP's scale.

    `visual_sims` may be None (no DINOv2) or hold NaN for images not yet re-indexed.
    """
    if visual_sims is None:
        return clip_sims
    clip_sims = np.asarray(clip_sims, dtype=np.float32)
    vis = np.asarray(visual_sims, dtype=np.float32)
    cal = VISUAL_FLOOR + VISUAL_SPAN * vis
    mixed = (1 - VISUAL_WEIGHT) * clip_sims + VISUAL_WEIGHT * cal
    return np.where(np.isnan(vis), clip_sims, mixed)


def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)


def min_hash_distance(variants: list[int], hashes: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Smallest bit distance from any variant to each stored hash (64 where unknown)."""
    best = np.full(len(hashes), 64, dtype=np.int64)
    for v in variants:
        if v < 0:
            continue
        d = _popcount(np.bitwise_xor(hashes, np.uint64(v))).astype(np.int64)
        best = np.minimum(best, d)
    best[~present] = 64
    return best


def near_copies(fp: Fingerprint, phashes: np.ndarray, phash_ok: np.ndarray, dhashes: np.ndarray,
                dhash_ok: np.ndarray, max_distance: int, visual_sims=None) -> np.ndarray:
    """True where a stored picture is the reference itself, edited, resized or cropped."""
    near = min_hash_distance(fp.phashes, phashes, phash_ok) <= max_distance
    near |= min_hash_distance(fp.dhashes, dhashes, dhash_ok) <= max_distance
    if visual_sims is not None:
        vis = np.nan_to_num(np.asarray(visual_sims, dtype=np.float32), nan=0.0)
        near |= vis >= NEAR_VISUAL
    return near


def hashes_to_arrays(hexes: list[str | None]) -> tuple[np.ndarray, np.ndarray]:
    ints = [hex_to_int(h) for h in hexes]
    ok = np.array([i >= 0 for i in ints], dtype=bool)
    arr = np.array([i if i >= 0 else 0 for i in ints], dtype=np.uint64)
    return arr, ok
