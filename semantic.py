"""Semantic chunking: inside each heading-delimited section, cut where the meaning shifts.

Sentences are embedded; a boundary is placed where the similarity between the sentences before and after a position falls into the lowest
percentile of the section, subject to min/max chunk size. Section headings are kept as metadata (structure first, semantics second)."""
from __future__ import annotations
import re

import numpy as np

_ABBR = re.compile(r"\b(Fig|Figs|et al|vs|e\.g|i\.e|Dr|No|approx|ca|Eq|Ref|Refs)\.$", re.I)
_SPLIT = re.compile(r"(?<=[.!?؟])\s+(?=[A-Z\u0600-\u06FF0-9\"'(\[])")


def split_sentences(text: str) -> list[str]:
    out, cur = [], ""
    for piece in _SPLIT.split(text.strip()):
        cur = f"{cur} {piece}".strip() if cur else piece
        if _ABBR.search(cur): continue
        out.append(cur); cur = ""
    if cur: out.append(cur)
    return [s for s in out if s.strip()]


def _wc(s: str) -> int: return len(s.split())


def semantic_split(sentences: list[str], embedder, min_words: int = 40, max_words: int = 180, percentile: float = 25, window: int = 2) -> list[str]:
    n = len(sentences)
    if n < 4 or sum(map(_wc, sentences)) <= min_words * 1.5:
        return [" ".join(sentences)] if sentences else []
    E = embedder.encode(sentences).astype(np.float32); E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    sims = np.array([float(np.dot(E[max(0, i - window + 1):i + 1].mean(0), E[i + 1:i + 1 + window].mean(0)) /
                           ((np.linalg.norm(E[max(0, i - window + 1):i + 1].mean(0)) * np.linalg.norm(E[i + 1:i + 1 + window].mean(0))) + 1e-9)) for i in range(n - 1)])
    # a boundary must be a real dip: below the percentile AND clearly below the section's mean similarity (ties at the maximum never count)
    thr = min(np.percentile(sims, percentile), sims.mean() - 0.5 * sims.std())
    strong = sims.mean() - 1.5 * sims.std()             # very pronounced topic change: allowed even before min_words
    chunks, cur, words = [], [], 0
    for i, s in enumerate(sentences):
        cur.append(s); words += _wc(s)
        last = i == n - 1
        cut = (not last) and ((sims[i] < thr and words >= min_words) or (sims[i] < strong and words >= 15) or words + _wc(sentences[i + 1]) > max_words)
        if cut or last:
            chunks.append(" ".join(cur)); cur, words = [], 0
    if len(chunks) > 1 and _wc(chunks[-1]) < min_words // 2:
        chunks[-2] += " " + chunks.pop()
    return chunks


def semantic_chunk_text(text: str, embedder, **kw) -> list[dict]:
    """text uses '## heading' lines (as produced by processing.extract_html / acquire.parse_jats). Returns [{text, heading}]."""
    text = re.sub(r"(?m)^#{1,6}[ \t]+", "## ", text); text = re.sub(r"(?m)^(## .*)$", r"\n\1\n", text)
    heading, buf, out = "", [], []

    def flush():
        nonlocal buf
        if buf:
            for c in semantic_split(split_sentences(" ".join(buf)), embedder, **kw):
                if _wc(c) >= 15: out.append({"text": c, "heading": heading})
        buf = []

    for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
        if para.startswith("## "):
            flush(); heading = para[3:].strip()
        else:
            buf.append(para)
    flush()
    return out
