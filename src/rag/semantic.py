"""Semantic chunking with structure-first boundaries and lossless short-tail handling."""
from __future__ import annotations

import logging
import re

import numpy as np

log = logging.getLogger(__name__)

_ABBR = re.compile(r"\b(Fig|Figs|et al|vs|e\.g|i\.e|Dr|No|approx|ca|Eq|Ref|Refs)\.$", re.I)
_SPLIT = re.compile(r"(?<=[.!?؟])\s+(?=[A-Z\u0600-\u06FF0-9\"'(\[])")


def split_sentences(text: str) -> list[str]:
    """Split prose without dropping abbreviation continuations."""
    text = (text or "").strip()
    if not text:
        return []
    out: list[str] = []
    cur = ""
    for piece in _SPLIT.split(text):
        cur = f"{cur} {piece}".strip() if cur else piece
        if _ABBR.search(cur):
            continue
        out.append(cur)
        cur = ""
    if cur:
        out.append(cur)
    return [s.strip() for s in out if s.strip()]


def _wc(s: str) -> int:
    return len(s.split())


def _fallback_max_chunks(sentences: list[str], max_words: int) -> list[str]:
    """Deterministic fallback that preserves every non-empty sentence."""
    chunks: list[str] = []
    current: list[str] = []
    words = 0
    for sentence in sentences:
        count = _wc(sentence)
        if current and words + count > max_words:
            chunks.append(" ".join(current).strip())
            current, words = [], 0
        current.append(sentence)
        words += count
    if current:
        chunks.append(" ".join(current).strip())
    return [c for c in chunks if c]


def semantic_split(
    sentences: list[str],
    embedder,
    min_words: int = 40,
    max_words: int = 180,
    percentile: float = 25,
    window: int = 2,
) -> list[str]:
    """Split sentences at low-similarity boundaries while preserving all content.

    Short sections intentionally remain a single chunk. If an embedder fails or returns
    invalid vectors, a deterministic size-based split is used rather than losing text.
    """
    sentences = [str(s).strip() for s in (sentences or []) if str(s).strip()]
    if not sentences:
        return []
    if max_words < 1:
        raise ValueError("max_words must be positive")
    if min_words < 1:
        raise ValueError("min_words must be positive")
    if len(sentences) < 4 or sum(map(_wc, sentences)) <= min_words * 1.5:
        return [" ".join(sentences)]

    try:
        vectors = np.asarray(embedder.encode(sentences), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(sentences) or vectors.shape[1] == 0:
            raise ValueError(f"unexpected embedding shape: {vectors.shape}")
        if not np.isfinite(vectors).all():
            raise ValueError("embeddings contain non-finite values")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.maximum(norms, 1e-9)
    except Exception as exc:
        log.warning("semantic embeddings unavailable; using size-based chunking: %s", exc)
        return _fallback_max_chunks(sentences, max_words)

    sims: list[float] = []
    for i in range(len(sentences) - 1):
        left = vectors[max(0, i - window + 1): i + 1].mean(axis=0)
        right = vectors[i + 1: i + 1 + window].mean(axis=0)
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        sims.append(float(np.dot(left, right) / max(denom, 1e-9)))
    similarities = np.asarray(sims, dtype=np.float32)
    threshold = min(float(np.percentile(similarities, percentile)), float(similarities.mean() - 0.5 * similarities.std()))
    strong = float(similarities.mean() - 1.5 * similarities.std())

    chunks: list[str] = []
    current: list[str] = []
    words = 0
    for i, sentence in enumerate(sentences):
        current.append(sentence)
        words += _wc(sentence)
        last = i == len(sentences) - 1
        next_words = _wc(sentences[i + 1]) if not last else 0
        semantic_boundary = not last and (
            (similarities[i] < threshold and words >= min_words)
            or (similarities[i] < strong and words >= 15)
        )
        size_boundary = not last and words + next_words > max_words
        if semantic_boundary or size_boundary or last:
            chunk = " ".join(current).strip()
            if chunk:
                chunks.append(chunk)
            current, words = [], 0

    # Merge a very short trailing chunk into its predecessor. Keep the pop and
    # assignment as separate statements: augmented assignment evaluates its target
    # before pop(), which caused the original IndexError when the list shrank.
    if len(chunks) > 1 and _wc(chunks[-1]) < max(1, min_words // 2):
        tail = chunks.pop()
        chunks[-1] = f"{chunks[-1]} {tail}".strip()

    # Defensive invariant: all input sentences must be represented exactly once.
    if sum(_wc(c) for c in chunks) != sum(_wc(s) for s in sentences):
        log.warning("semantic chunking word-count invariant failed; using deterministic fallback")
        return _fallback_max_chunks(sentences, max_words)
    return chunks


def semantic_chunk_text(text: str, embedder, **kw) -> list[dict]:
    """Chunk heading-delimited text into [{text, heading}], retaining short sections."""
    text = text or ""
    text = re.sub(r"(?m)^#{1,6}[ \t]+", "## ", text)
    text = re.sub(r"(?m)^(## .*)$", r"\n\1\n", text)
    heading, buf, out = "", [], []

    def flush():
        nonlocal buf
        if buf:
            content = " ".join(p.strip() for p in buf if p.strip()).strip()
            sentences = split_sentences(content)
            for chunk in semantic_split(sentences, embedder, **kw):
                # Do not discard small but meaningful text sections. Heading-only
                # paragraphs never enter this path, so every non-empty body is kept.
                if chunk.strip():
                    out.append({"text": chunk.strip(), "heading": heading})
        buf = []

    for para in (p.strip() for p in text.split("\n\n") if p.strip()):
        if para.startswith("## "):
            flush()
            heading = para[3:].strip()
        else:
            buf.append(para)
    flush()
    return out
