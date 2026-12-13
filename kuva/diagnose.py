"""Check whether Kuva's matching recognises a picture after the edits copies go through.

The test makes edited copies of your picture (smaller, cropped, recompressed, mirrored,
black and white, captioned, inside a screenshot...), fingerprints them the same way the
crawler fingerprints found images, and reports which ones still count as a match. It
also scores everything already in the index, which shows whether close pictures were
ever crawled at all.

If the copies match but the index holds nothing close, matching works and the hunts are
not reaching pages with the picture: the fix is better start points, not a new matcher.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from .match import Fingerprint, dhash_hex, hashes_to_arrays, near_copies, phash_hex, picture_score
from .search import SearchIndex


def _jpeg(im: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _crop(im: Image.Image, x0: float, y0: float, x1: float, y1: float) -> Image.Image:
    w, h = im.size
    return im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))


def _caption(im: Image.Image) -> Image.Image:
    w, h = im.size
    out = Image.new("RGB", (w, int(h * 1.18)), (255, 255, 255))
    out.paste(im, (0, 0))
    ImageDraw.Draw(out).rectangle((int(w * .05), int(h * 1.05), int(w * .7), int(h * 1.12)), fill=(30, 30, 30))
    return out


def _screenshot(im: Image.Image) -> Image.Image:
    w, h = im.size
    out = Image.new("RGB", (int(w * 1.8), int(h * 1.5)), (242, 242, 242))
    d = ImageDraw.Draw(out)
    for i in range(6):
        d.rectangle((int(w * .05), int(h * (.05 + .2 * i)), int(w * .3), int(h * (.12 + .2 * i))), fill=(200, 200, 200))
    out.paste(im, (int(w * .7), int(h * .25)))
    return out


EDITS = [
    ("Smaller (30% size)", lambda im: im.resize((max(32, im.width * 3 // 10), max(32, im.height * 3 // 10)))),
    ("Heavily compressed", lambda im: _jpeg(im, 15)),
    ("Cropped to the middle", lambda im: _crop(im, .2, .2, .8, .8)),
    ("Cropped off-centre", lambda im: _crop(im, 0, .15, .7, 1)),
    ("Mirrored", ImageOps.mirror),
    ("Black and white", lambda im: ImageOps.grayscale(im).convert("RGB")),
    ("Brighter, faded colours", lambda im: ImageEnhance.Color(ImageEnhance.Brightness(im).enhance(1.3)).enhance(.5)),
    ("Slightly rotated", lambda im: im.rotate(6, expand=True, fillcolor=(255, 255, 255))),
    ("With a caption bar", _caption),
    ("Inside a screenshot", _screenshot),
]


def diagnose(embedder, index: SearchIndex, reference: Image.Image, fp: Fingerprint,
             threshold: float, exact_distance: int) -> dict:
    reference = reference.convert("RGB")
    copies = [(name, edit(reference)) for name, edit in EDITS]
    ims = [c[1] for c in copies]
    clip = embedder.embed_images(ims)
    visual = embedder.embed_visual(ims) if hasattr(embedder, "embed_visual") else None
    vis_sims = None
    if visual is not None and fp.visual is not None and visual.shape[1] == len(fp.visual):
        vis_sims = visual @ fp.visual
    scores = np.asarray(picture_score(clip @ fp.clip, vis_sims), dtype=np.float32)
    near = near_copies(fp, *hashes_to_arrays([phash_hex(i) for i in ims]),
                       *hashes_to_arrays([dhash_hex(i) for i in ims]), exact_distance, vis_sims)

    ids, idx_scores, idx_near = index.picture_scores(fp)
    rows = []
    for (name, _), score, is_near in zip(copies, scores, near):
        matched = bool(is_near or score >= threshold)
        beaten_by = int(np.sum(idx_scores > score)) if len(idx_scores) else 0
        rows.append({"edit": name, "score": round(float(score), 3), "same_picture": bool(is_near),
                     "matched": matched, "indexed_images_scoring_higher": beaten_by})

    copies_found = sum(r["matched"] for r in rows)
    index_close = int(np.sum(idx_near | (idx_scores >= threshold))) if len(idx_scores) else 0
    top = np.sort(idx_scores)[::-1][:5] if len(idx_scores) else np.zeros(0)
    pct = (lambda q: round(float(np.percentile(idx_scores, q)), 3)) if len(idx_scores) else (lambda q: None)
    visual_on = visual is not None
    if copies_found >= 8 and index_close == 0:
        verdict = ("Matching works: Kuva recognised {n} of 10 edited copies. But nothing in the index comes "
                   "close to your picture, so the hunts never reached pages that have it. The weak part is "
                   "finding, not matching.")
    elif copies_found >= 8:
        verdict = ("Matching works: Kuva recognised {n} of 10 edited copies, and the index already holds "
                   f"{index_close} close pictures. If those aren't what you expect, lower or raise the "
                   "similarity setting.")
    else:
        verdict = ("Matching is weak: Kuva recognised only {n} of 10 edited copies of your own picture. "
                   "Lowering the similarity setting would let more through.")
    if not visual_on:
        verdict += (" Note: the visual model (DINOv2) isn't running, so only CLIP is matching; "
                    "matching is much better with it.")
    return {
        "verdict": verdict.format(n=copies_found),
        "copies_found": copies_found, "copies_tested": len(rows), "threshold": threshold,
        "visual_model_on": visual_on, "copies": rows,
        "index": {"images": int(len(idx_scores)), "close": index_close,
                  "best_scores": [round(float(x), 3) for x in top],
                  "typical_score": pct(50), "top_1_percent_score": pct(99)},
    }
