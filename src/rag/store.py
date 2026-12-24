"""Persistent RAG knowledge base with FAISS search and an explicit NumPy fallback.

Chunks and metadata live in chunks.jsonl; normalized vectors live in embeddings.npy;
manifest.json records the embedder and active search backend. FAISS is optional at
runtime so an API process can still start when the FAISS wheel is unavailable.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path

import numpy as np

try:  # optional at import time; the application must remain available without FAISS
    import faiss  # type: ignore
except Exception:  # pragma: no cover - depends on environment
    faiss = None

from config.settings import KB
from src.rag.processing import chunk_text, clean_text, text_hash
from src.rag.semantic import semantic_chunk_text

log = logging.getLogger(__name__)


class KnowledgeBase:
    def __init__(self, root: Path = KB / "index"):
        self.root = Path(root)
        self.chunks: list[dict] = []
        self.emb: np.ndarray | None = None
        self.manifest: dict = {}
        self._faiss_index = None
        self.backend = "unloaded"
        self.load_warnings: list[str] = []

    @property
    def exists(self) -> bool:
        return all((self.root / name).is_file() for name in ("chunks.jsonl", "embeddings.npy", "manifest.json"))

    @staticmethod
    def _normalise_rows(vectors: np.ndarray) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"embedding matrix must be 2D, got shape {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("embedding matrix contains non-finite values")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return np.ascontiguousarray(arr / np.maximum(norms, 1e-12), dtype=np.float32)

    def load(self) -> "KnowledgeBase":
        if not self.exists:
            raise FileNotFoundError(f"Knowledge base index is incomplete: {self.root}")
        lines = (self.root / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        chunks = [json.loads(line) for line in lines if line.strip()]
        with (self.root / "embeddings.npy").open("rb") as stream:
            emb = np.load(stream, allow_pickle=False)
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        emb = self._normalise_rows(emb)
        if len(chunks) != len(emb):
            raise ValueError(f"index mismatch: {len(chunks)} chunks but {len(emb)} embedding rows")
        if len(chunks) and not all(isinstance(c, dict) and c.get("chunk_id") and c.get("source_id") for c in chunks):
            raise ValueError("chunks.jsonl contains invalid or incomplete chunk metadata")
        expected_dim = manifest.get("dim")
        if expected_dim is not None and int(expected_dim) != int(emb.shape[1]):
            raise ValueError(f"embedding dimension mismatch: manifest={expected_dim}, matrix={emb.shape[1]}")

        self.chunks, self.emb, self.manifest = chunks, emb, manifest
        self._faiss_index = None
        self.load_warnings = []
        faiss_path = self.root / "faiss.index"
        if faiss is not None and faiss_path.is_file():
            try:
                index = faiss.read_index(str(faiss_path))
                if int(index.ntotal) != len(chunks) or int(index.d) != int(emb.shape[1]):
                    raise ValueError(f"FAISS index shape mismatch (ntotal={index.ntotal}, dim={index.d})")
                self._faiss_index = index
                self.backend = "faiss"
            except Exception as exc:
                warning = f"FAISS index unavailable or corrupt; using NumPy fallback ({type(exc).__name__}: {exc})"
                self.load_warnings.append(warning)
                log.warning(warning)
                self.backend = "numpy"
        else:
            self.backend = "numpy"
            if faiss is None and faiss_path.exists():
                self.load_warnings.append("FAISS package is not installed; using NumPy fallback")
            elif faiss is None:
                self.load_warnings.append("FAISS package is not installed; using NumPy fallback")
            elif not faiss_path.exists():
                self.load_warnings.append("FAISS index file is absent; using NumPy fallback")
        return self

    def _atomic_write_text(self, path: Path, content: str) -> None:
        fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, path)
        except Exception:
            try:
                os.unlink(name)
            except OSError:
                pass
            raise

    def save(self) -> None:
        if self.emb is None:
            self.emb = np.zeros((0, int(self.manifest.get("dim", 0))), dtype=np.float32)
        self.emb = self._normalise_rows(self.emb)
        if len(self.chunks) != len(self.emb):
            raise ValueError(f"cannot save mismatched chunks/embeddings: {len(self.chunks)} vs {len(self.emb)}")
        if len(self.chunks) and any(not c.get("chunk_id") or not c.get("source_id") for c in self.chunks):
            raise ValueError("every chunk must have a stable chunk_id and source_id")

        self.root.mkdir(parents=True, exist_ok=True)
        chunks_text = "\n".join(json.dumps(c, ensure_ascii=False) for c in self.chunks)
        self._atomic_write_text(self.root / "chunks.jsonl", chunks_text)

        fd, name = tempfile.mkstemp(prefix=".embeddings.", suffix=".npy", dir=self.root)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.save(stream, self.emb, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.root / "embeddings.npy")
        except Exception:
            try:
                os.unlink(name)
            except OSError:
                pass
            raise

        if faiss is not None and len(self.chunks):
            index = faiss.IndexFlatIP(int(self.emb.shape[1]))
            index.add(self.emb)
            fd, name = tempfile.mkstemp(prefix=".faiss.", suffix=".index", dir=self.root)
            os.close(fd)
            try:
                faiss.write_index(index, name)
                os.replace(name, self.root / "faiss.index")
            except Exception:
                try:
                    os.unlink(name)
                except OSError:
                    pass
                raise
            self._faiss_index, self.backend = index, "faiss"
        else:
            # Do not leave an obsolete FAISS file that could be mistaken for the
            # current vector set after a rebuild in an environment without FAISS.
            try:
                (self.root / "faiss.index").unlink()
            except FileNotFoundError:
                pass
            self._faiss_index, self.backend = None, "numpy"

        self.manifest.update(
            n_chunks=len(self.chunks),
            n_sources=len({c["source_id"] for c in self.chunks}),
            updated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
            dim=int(self.emb.shape[1]),
            vector_backend=self.backend,
        )
        self._atomic_write_text(self.root / "manifest.json", json.dumps(self.manifest, indent=2, ensure_ascii=False))

    def add_document(self, text: str, meta: dict, embedder, semantic: bool = False) -> int:
        """Clean, chunk, de-duplicate and embed one document.

        Replacement is prepared in local variables and committed only after the
        embedding step succeeds, so a failed re-ingestion cannot delete the
        previously indexed version of that source from the in-memory index.
        """
        if not meta.get("id"):
            raise ValueError("document metadata must include a non-empty 'id'")
        sid = str(meta["id"])
        existing_embedder = self.manifest.get("embedder")
        if self.chunks and existing_embedder not in (None, embedder.name):
            raise ValueError(f"Index was built with {existing_embedder}; rebuild it to use {embedder.name}")

        keep = [i for i, chunk in enumerate(self.chunks) if chunk.get("source_id") != sid]
        remaining_chunks = [self.chunks[i] for i in keep]
        remaining_emb = self.emb[keep].copy() if self.emb is not None and keep else None
        seen = {c.get("hash") for c in remaining_chunks}
        pieces = semantic_chunk_text(clean_text(text), embedder) if semantic else chunk_text(clean_text(text))
        new: list[dict] = []
        for j, piece in enumerate(pieces):
            body = str(piece.get("text", "")).strip()
            if not body:
                continue
            digest = text_hash(body)
            if digest in seen:
                continue
            seen.add(digest)
            chunk = {
                "chunk_id": f"{sid}#{j}",
                "source_id": sid,
                "title": meta.get("title", ""),
                "publisher": meta.get("publisher", ""),
                "url": meta.get("url", ""),
                "heading": piece.get("heading", ""),
                "text": body,
                "hash": digest,
                "retrieved_at": meta.get("retrieved_at", time.strftime("%Y-%m-%d")),
                "lang": meta.get("lang", "en"),
            }
            for key in ("doi", "year", "journal", "authors", "license", "source_type", "license_policy"):
                if meta.get(key) not in (None, ""):
                    chunk[key] = meta[key]
            new.append(chunk)

        new_vectors = None
        if new:
            new_vectors = self._normalise_rows(np.asarray(embedder.encode([c["text"] for c in new]), dtype=np.float32))
            if remaining_emb is not None and len(remaining_emb):
                if remaining_emb.shape[1] != new_vectors.shape[1]:
                    raise ValueError(f"embedding dimension mismatch: existing={remaining_emb.shape[1]}, new={new_vectors.shape[1]}")
                combined_emb = np.vstack([remaining_emb, new_vectors]).astype(np.float32, copy=False)
            else:
                combined_emb = new_vectors
        else:
            combined_emb = remaining_emb

        # Commit the source replacement only after chunking/encoding succeeds.
        self.chunks = remaining_chunks + new
        self.emb = combined_emb
        self._faiss_index = None
        self.backend = "unsaved"
        if new:
            self.manifest.update(
                embedder=embedder.name,
                multilingual=bool(getattr(embedder, "multilingual", False)),
                min_score=float(getattr(embedder, "min_score", 0.1)),
                chunking="structure+semantic" if semantic else "structure",
            )
        return len(new)

    def search(self, qvec: np.ndarray, k: int = 5) -> list[dict]:
        if k <= 0 or not self.chunks:
            return []
        if self.emb is None:
            raise RuntimeError("knowledge base embeddings are not loaded")
        query = np.asarray(qvec, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.emb.shape[1]:
            raise ValueError(f"query embedding dimension mismatch: query={query.shape[1]}, index={self.emb.shape[1]}")
        if not np.isfinite(query).all():
            raise ValueError("query embedding contains non-finite values")
        norm = float(np.linalg.norm(query))
        if norm <= 1e-12:
            return []
        query = np.ascontiguousarray(query / norm, dtype=np.float32)

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(query, min(int(k), len(self.chunks)))
            ranked = [(int(idx), float(score)) for idx, score in zip(indices[0], scores[0]) if 0 <= int(idx) < len(self.chunks)]
        else:
            scores = (self.emb @ query[0]).astype(np.float32)
            top = np.argsort(-scores)[:min(int(k), len(self.chunks))]
            ranked = [(int(i), float(scores[i])) for i in top]
        return [{**self.chunks[i], "score": score} for i, score in ranked]
