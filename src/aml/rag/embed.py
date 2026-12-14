"""Embedding backends. sentence-transformers in normal use; a hashing embedder for tests."""

import hashlib
import re
from functools import lru_cache

import numpy as np

from aml.config import settings


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder (no downloads). For tests and CI only."""

    dim = 384

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9\-]+", t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.clip(norms, 1e-9, None)


class SentenceTransformerEmbedder:
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


@lru_cache
def get_embedder():
    if settings.embed_model == "hash":
        return HashEmbedder()
    return SentenceTransformerEmbedder(settings.embed_model)
