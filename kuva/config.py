"""User settings, stored as JSON in the data folder.

The settings page in the app edits these; the CLI reads them too.
"""

from __future__ import annotations

import json
import re
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path


def default_data_dir() -> Path:
    env = os.environ.get("KUVA_DATA")
    if env:
        return Path(env)
    return Path.home() / "kuva-data"


SECRET_KEYS = ("serpapi_key", "brave_key", "mojeek_key", "flickr_key", "tumblr_key", "naver_client_id", "naver_client_secret",
               "kakao_key", "youtube_key", "marginalia_key")


@dataclass
class Settings:
    # Upper limit for the shared index of everything ever crawled (thumbnails +
    # fingerprints). When it is exceeded, the least recently used images go first.
    shared_cap_mb: int = 20_000
    # Politeness: seconds between two requests to the same host.
    per_host_delay_s: float = 1.0
    # How many hosts are crawled at the same time.
    max_concurrency: int = 32
    # Images smaller than this (either side, in pixels) are skipped: icons, spacers.
    min_image_side: int = 120
    # Similarity (0..1, cosine) above which an image counts as a result.
    similarity_threshold: float = 0.80
    # Perceptual-hash distance at or below which an image is an exact or edited copy.
    exact_hash_distance: int = 8
    # CLIP model. ViT-L-14 fits comfortably on a 10 GB RTX 3080.
    clip_model: str = "ViT-L-14"
    clip_pretrained: str = "laion2b_s32b_b82k"
    # Visual fingerprint (DINOv2) used next to CLIP when matching pictures.
    use_visual: bool = True
    visual_model: str = "vit_base_patch14_dinov2.lvd142m"
    # Optional SerpApi key, used only for choosing start points (stage 3).
    serpapi_key: str = ""
    # Optional keys for more start-point sources. Free sources need none.
    brave_key: str = ""        # Brave Search API: $5 free credit a month (about 1,000 searches)
    mojeek_key: str = ""       # Mojeek Search API: free credit, then about £2 per 1,000 searches
    flickr_key: str = ""       # Flickr API: needs a Flickr Pro account (without it, the free public feed is used)
    tumblr_key: str = ""       # Tumblr API "OAuth consumer key": free at tumblr.com/oauth/apps
    naver_client_id: str = ""      # NAVER API HUB (Naver Cloud Platform) Client ID, for Naver Blog search
    naver_client_secret: str = ""  # NAVER API HUB Client Secret
    youtube_key: str = ""      # YouTube Data API v3 key from Google Cloud (free; 100 searches a day)
    youtube_searches_per_hunt: int = 20   # of the 100 a day
    youtube_languages: str = ""  # extra languages to search crowded date slices in, e.g. "en, ko, ja"
    youtube_regions: str = ""    # extra countries, e.g. "US, KR, JP"
    youtube_channels_per_hunt: int = 10   # channels of close videos whose uploads are read
    youtube_channel_pages: int = 20       # for channel start addresses: 50 videos a page, 1 unit each
    kakao_key: str = ""        # Kakao Developers app's REST API key, for Daum image/blog/café search
    marginalia_key: str = "public"  # Marginalia: shared "public" key, or a free personal key by email
    user_agent: str = "kuva/0.1 (personal image search crawler; respects robots.txt)"

    @classmethod
    def load(cls, data_dir: Path) -> "Settings":
        path = data_dir / "settings.json"
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        settings = cls(**{k: v for k, v in raw.items() if k in known})
        settings.repair_keys()
        return settings

    def repair_keys(self) -> None:
        """Undo a bug in versions before 0.5.2: the key field showed the word "set", and
        a key pasted after it was saved as "set" + key. Only SerpApi keys have a fixed
        format (64 hex characters), so only they can be repaired safely."""
        if re.fullmatch(r"set[0-9a-f]{64}", self.serpapi_key or ""):
            self.serpapi_key = self.serpapi_key[3:]

    def save(self, data_dir: Path) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "settings.json").write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def update(self, values: dict) -> None:
        for f in fields(self):
            if f.name in values and values[f.name] is not None:
                setattr(self, f.name, type(getattr(self, f.name))(values[f.name]))
        self.repair_keys()

    def public_dict(self) -> dict:
        d = asdict(self)
        for k in SECRET_KEYS:
            d[k] = "set" if getattr(self, k) and getattr(self, k) != "public" else ""
        return d

    def key_hints(self) -> dict:
        """The last 4 characters of each saved key, so the page can show which key is saved."""
        out = {}
        for k in SECRET_KEYS:
            v = getattr(self, k)
            if v and v != "public":
                out[k] = {"length": len(v), "ends": v[-4:]}
        return out
