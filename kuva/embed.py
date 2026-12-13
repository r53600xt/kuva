"""Image and text fingerprints.

`ClipEmbedder` uses OpenCLIP and runs on the GPU when one is available. Images and
words land in the same space, so a text query can be compared with image fingerprints.
CLIP knows what a picture shows ("a red tram"), not so much how it looks.

`DinoEmbedder` (DINOv2) adds a second, purely visual fingerprint: composition, shapes,
textures and colours. It finds pictures that look like the reference, including crops
and edits, and is used next to CLIP whenever a search or hunt has an image.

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

    # Optional: the visual fingerprint (DINOv2). None when it isn't available.
    def embed_visual(self, images: list[Image.Image]) -> np.ndarray | None: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class DinoEmbedder:
    """DINOv2 through timm. 224 px input keeps it quick: about 1 ms an image on an RTX 3080."""

    def __init__(self, model_name: str, device: str | None = None):
        import timm
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = timm.create_model(model_name, pretrained=True, num_classes=0, img_size=224)
        self.model = model.to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()
        cfg = timm.data.resolve_model_data_config(model)
        cfg.update(input_size=(3, 224, 224), crop_pct=1.0)
        self.transform = timm.data.create_transform(**cfg)
        self.dim = int(model.num_features)

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        torch = self.torch
        batch = torch.stack([self.transform(im.convert("RGB")) for im in images]).to(self.device)
        if self.device == "cuda":
            batch = batch.half()
        with torch.no_grad():
            feats = self.model(batch).float().cpu().numpy()
        return _normalize(feats)


class ClipEmbedder:
    visual: DinoEmbedder | None = None

    def embed_visual(self, images: list[Image.Image]) -> np.ndarray | None:
        return self.visual.embed_images(images) if self.visual is not None else None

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

    def embed_visual(self, images: list[Image.Image]) -> np.ndarray:
        """A layout-of-edges stand-in for DINOv2: 16x16 grey levels, centred."""
        rows = []
        for im in images:
            small = im.convert("L").resize((16, 16))
            arr = np.asarray(small, dtype=np.float32).reshape(-1) / 255.0
            rows.append(arr - arr.mean())
        return _normalize(np.stack(rows))

    def embed_text(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
        return _normalize(np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32))


def load_embedder(settings) -> Embedder:
    try:
        emb = ClipEmbedder(settings.clip_model, settings.clip_pretrained)
    except ImportError:
        print("CLIP isn't installed (pip install -e .[clip]); using the basic fallback fingerprint.")
        return HashEmbedder()
    if getattr(settings, "use_visual", True):
        try:
            emb.visual = DinoEmbedder(settings.visual_model, emb.device)
        except Exception as e:  # missing package, no download: still work with CLIP alone
            print(f"The visual fingerprint (DINOv2) could not be loaded, so Kuva uses CLIP alone: {e}")
    return emb
