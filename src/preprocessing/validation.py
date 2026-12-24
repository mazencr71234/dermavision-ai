"""Stage 2 – Image validation. Heuristic quality checks only; no clinical claims."""
from __future__ import annotations
import io
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from config.settings import ALLOWED_EXT, MAX_UPLOAD_MB

log = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)    # message codes
    warnings: list[str] = field(default_factory=list)  # message codes
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "metrics": self.metrics}


def decode_image(data: bytes) -> np.ndarray | None:
    """Decode bytes to RGB uint8, or None if unreadable."""
    arr = np.frombuffer(data, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def validate_image(data: bytes, filename: str, min_side: int = 96, max_side: int = 12000) -> tuple[ValidationResult, np.ndarray | None]:
    """Return (result, rgb_image). Codes are translated by the UI layer (ar/en)."""
    res = ValidationResult(ok=True)
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        res.errors.append("unsupported_extension")
    if len(data) == 0:
        res.errors.append("empty_file")
    elif len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        res.errors.append("file_too_large")
    if res.errors:
        res.ok = False
        return res, None

    img = decode_image(data)
    if img is None:
        res.errors.append("unreadable_or_corrupt")
        res.ok = False
        return res, None

    h, w = img.shape[:2]
    res.metrics.update(width=w, height=h, size_kb=round(len(data) / 1024, 1))
    if min(h, w) < min_side:
        res.errors.append("image_too_small")
    if max(h, w) > max_side:
        res.errors.append("image_too_large")

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    bright = float(gray.mean())
    contrast = float(gray.std())
    sat = float(cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 1].mean())
    res.metrics.update(sharpness=round(blur, 1), brightness=round(bright, 1),
                       contrast=round(contrast, 1), saturation=round(sat, 1))
    if blur < 30:
        res.warnings.append("image_blurry")
    if bright < 40:
        res.warnings.append("image_too_dark")
    elif bright > 220:
        res.warnings.append("image_too_bright")
    if contrast < 15:
        res.warnings.append("low_contrast")
    if sat < 12:
        res.warnings.append("nearly_grayscale")
    ar = max(h, w) / max(1, min(h, w))
    if ar > 2.0:
        res.warnings.append("unusual_aspect_ratio")
    # Domain check is heuristic: dermoscopic images usually have a centered lesion on skin tones.
    # We cannot verify the modality from pixels alone, so we always warn when the check is inconclusive.
    res.warnings.append("modality_not_verified")
    res.ok = not res.errors
    return res, (img if res.ok else None)
