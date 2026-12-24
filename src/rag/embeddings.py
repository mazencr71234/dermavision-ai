"""Embedding backends for RAG.

The preferred backend is multilingual Sentence Transformers. A lexical hashing
backend is available only as an explicit/visible fallback; it is not cross-lingual
and is never silently substituted for an existing semantic index.
"""
from __future__ import annotations

import logging
import numpy as np

log = logging.getLogger(__name__)
SBERT_DEFAULT = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class HashingEmbedder:
    """Deterministic lexical hashing. It can tokenize Arabic text but cannot translate
    between Arabic queries and English-only source passages.
    """
    name = "hashing-lexical"
    multilingual = False
    min_score = 0.12

    def __init__(self, dim: int = 16384):
        if dim < 128:
            raise ValueError("hashing dimension must be at least 128")
        from sklearn.feature_extraction.text import HashingVectorizer
        self.dim = int(dim)
        self.vec = HashingVectorizer(
            n_features=self.dim,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
            lowercase=True,
            stop_words="english",
            token_pattern=r"(?u)\b\w\w+\b",
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        clean = [str(t or "") for t in texts]
        if not clean:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.vec.transform(clean).astype(np.float32).toarray()


class SbertEmbedder:
    multilingual = True
    min_score = 0.30

    def __init__(self, model: str = SBERT_DEFAULT, *, local_files_only: bool = False):
        from sentence_transformers import SentenceTransformer
        self.name = f"sbert:{model}"
        self.model_name = model
        self.m = SentenceTransformer(model, local_files_only=local_files_only)
        self.dim = int(self.m.get_sentence_embedding_dimension())
        if self.dim <= 0:
            raise ValueError("Sentence Transformer returned an invalid embedding dimension")

    def encode(self, texts: list[str]) -> np.ndarray:
        clean = [str(t or "") for t in texts]
        if not clean:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self.m.encode(clean, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim != 2 or arr.shape != (len(clean), self.dim):
            raise ValueError(f"unexpected Sentence Transformer output shape: {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Sentence Transformer produced non-finite embeddings")
        return arr


def get_embedder(name: str | None = None, allow_fallback: bool = True, local_files_only: bool = False):
    """Return an embedder.

    name: 'sbert[:model]' | 'hashing' | None (default multilingual SBERT).
    Set ``allow_fallback=False`` when index/query compatibility must be strict.
    """
    if name and name.startswith("hashing"):
        return HashingEmbedder()
    model = name.split(":", 1)[1] if name and name.startswith("sbert:") else SBERT_DEFAULT
    try:
        return SbertEmbedder(model, local_files_only=local_files_only)
    except Exception as exc:
        if not allow_fallback:
            raise RuntimeError(
                f"Multilingual embedding model unavailable ({type(exc).__name__}: {exc}). "
                "Install sentence-transformers and make the model available locally. "
                "Do not use lexical hashing as an equivalent cross-lingual replacement."
            ) from exc
        log.warning(
            "Sentence Transformer unavailable (%s); using explicitly marked lexical hashing. "
            "This fallback does not provide Arabic-to-English semantic matching.",
            exc,
        )
        return HashingEmbedder()
