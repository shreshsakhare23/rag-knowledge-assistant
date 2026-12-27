"""Offline deterministic embedder and optional SentenceTransformer embedder."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "what",
        "when",
        "where",
        "which",
        "with",
    }
)


class Embedder(Protocol):
    """Protocol implemented by text embedding backends."""

    dim: int

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings with shape (n, dim)."""


class HashedNgramEmbedder:
    """Fast, zero-download signed feature-hashing embedder for local FAISS indexing.

    Encodes word unigrams, word bigrams, and character trigrams into a fixed-dimension
    L2-normalized float32 vector so incremental ingestion works without refitting.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, byteorder="little", signed=False)
        bucket = value % self.dim
        sign = 1.0 if ((value >> 63) & 1) == 0 else -1.0
        return bucket, sign

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        raw_tokens = _WORD_RE.findall(text.lower())
        tokens = [t for t in raw_tokens if t not in _STOPWORDS] or raw_tokens

        counts: dict[str, float] = {}
        for tok in tokens:
            counts[f"w:{tok}"] = counts.get(f"w:{tok}", 0.0) + 1.0
            if len(tok) >= 4:
                padded = f"<{tok}>"
                for idx in range(len(padded) - 2):
                    tri = f"c:{padded[idx:idx + 3]}"
                    counts[tri] = counts.get(tri, 0.0) + 0.35

        for idx in range(len(tokens) - 1):
            bg = f"b:{tokens[idx]}_{tokens[idx + 1]}"
            counts[bg] = counts.get(bg, 0.0) + 1.25

        for feature, tf in counts.items():
            weight = 1.0 + math.log(tf) if tf > 1.0 else tf
            bucket, sign = self._hash_feature(feature)
            vec[bucket] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)


class SentenceTransformerEmbedder:
    """Optional dense neural embedder backed by sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)
