"""Words as a requirement: keep only pictures that show what you typed.

CLIP scores a picture against "a photo of <your words>" and against about 170 everyday
concepts (person, dog, car, house, beach, painting...). A picture passes when your words
are among its few best descriptions. So "car" keeps pictures where a car is one of the
main things in view, whatever page they were on: it looks at the picture, not the text.

The picture you search with then ranks the pictures that pass, at full strength.
"""

from __future__ import annotations

import numpy as np

from .seeds import concept_list

TEMPLATE = "a photo of {}"
# Your words must be among this many best descriptions of a picture. Lower is stricter.
GATE_RANK = 4
# Concepts this close in meaning to your words don't compete with them ("car" vs "vintage car").
SYNONYM_SIMILARITY = 0.88


def concept_vectors(embedder) -> np.ndarray:
    vecs = getattr(embedder, "_concept_vectors", None)
    if vecs is None:
        vecs = np.stack([embedder.embed_text(TEMPLATE.format(c)) for c in concept_list()])
        try:
            embedder._concept_vectors = vecs
        except AttributeError:
            pass
    return vecs


class WordGate:
    def __init__(self, embedder, words: str, rank: int = GATE_RANK):
        self.words = words.strip()
        self.rank = rank
        self.vector = embedder.embed_text(TEMPLATE.format(self.words)).astype(np.float32)
        concepts = concept_list()
        vecs = concept_vectors(embedder).astype(np.float32)
        same = np.array([c.lower() == self.words.lower() for c in concepts])
        keep = ~same & ((vecs @ self.vector) < SYNONYM_SIMILARITY)
        self.rivals = vecs[keep]

    def check(self, images: np.ndarray, chunk: int = 20_000) -> tuple[np.ndarray, np.ndarray]:
        """(passes, word score) for each row of CLIP image fingerprints."""
        n = len(images)
        passes = np.zeros(n, dtype=bool)
        scores = np.zeros(n, dtype=np.float32)
        for i in range(0, n, chunk):
            block = images[i:i + chunk].astype(np.float32)
            q = block @ self.vector
            higher = (block @ self.rivals.T > q[:, None]).sum(axis=1)
            passes[i:i + chunk] = higher < self.rank
            scores[i:i + chunk] = q
        return passes, scores
