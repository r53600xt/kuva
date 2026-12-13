"""Image and text fingerprints.

`ClipEmbedder` uses OpenCLIP and runs on the GPU when one is available. Images and
words land in the same space, so a text query can be compared with image fingerprints.
`HashEmbedder` is a tiny stand-in used by tests and when CLIP isn't installed.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np
from PIL import Image


class Embedder(Protocol):
    dim: int

    def embed_images(self, images: list[Image.Image]) -> np.ndarray: ...

    def embed_text(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class ClipEmbedder:
    def __init__(self, model_name: str, pretrained: str, device: str | None = None):
        import open_clip
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = model.to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        with torch.no_grad():
            probe = self.embed_text("probe")
        self.dim = int(probe.shape[-1])

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        torch = self.torch
        batch = torch.stack([self.preprocess(im.convert("RGB")) for im in images]).to(self.device)
        if self.device == "cuda":
            batch = batch.half()
        with torch.no_grad():
            feats = self.model.encode_image(batch).float().cpu().numpy()
        return _normalize(feats)

    def embed_text(self, text: str) -> np.ndarray:
        torch = self.torch
        tokens = self.tokenizer([text]).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens).float().cpu().numpy()
        return _normalize(feats)[0]


class HashEmbedder:
    """Deterministic, dependency-free fingerprint: a downscaled colour layout.

    Only good enough for tests and a quick try without a GPU; use CLIP for real searches.
    Text queries map to a hash-derived vector, so text search is meaningless with it.
    """

    dim = 192

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        rows = []
        for im in images:
            small = im.convert("RGB").resize((8, 8))
            arr = np.asarray(small, dtype=np.float32).reshape(-1) / 255.0
            rows.append(arr - arr.mean())
        return _normalize(np.stack(rows))

    def embed_text(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
        return _normalize(np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32))


def load_embedder(settings) -> Embedder:
    try:
        return ClipEmbedder(settings.clip_model, settings.clip_pretrained)
    except ImportError:
        print("CLIP isn't installed (pip install -e .[clip]); using the basic fallback fingerprint.")
        return HashEmbedder()
