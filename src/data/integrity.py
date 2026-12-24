"""File integrity helpers: sha256 manifests, readable-image checks, perceptual hashing."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def read_ok(path: Path) -> tuple[bool, tuple[int, int] | None]:
    """True if OpenCV can decode the file; also returns (h, w)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return False, None
    return True, (img.shape[0], img.shape[1])


def dhash(path: Path, size: int = 8) -> str | None:
    """Difference hash for near-duplicate detection (64-bit hex)."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    s = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):0{size * size // 4}x}"


def write_manifest(files: list[Path], root: Path, out: Path) -> dict:
    man = {str(p.relative_to(root)): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man


def verify_manifest(root: Path, manifest: Path) -> list[str]:
    """Return list of problems (missing/mismatching files)."""
    man = json.loads(manifest.read_text(encoding="utf-8"))
    bad = []
    for rel, meta in man.items():
        p = root / rel
        if not p.exists():
            bad.append(f"missing:{rel}")
        elif sha256(p) != meta["sha256"]:
            bad.append(f"checksum_mismatch:{rel}")
    return bad
