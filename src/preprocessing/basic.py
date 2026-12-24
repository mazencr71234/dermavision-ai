"""Section S1 – image-processing basics (educational + reusable)."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np


def _validate_image(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.size == 0 or arr.ndim not in (2, 3):
        raise ValueError("image must be a non-empty 2D or 3D array")
    if arr.ndim == 3 and arr.shape[2] not in (1, 3, 4):
        raise ValueError("image must have 1, 3, or 4 channels")
    return arr


def _odd_kernel(ksize: int) -> int:
    if not isinstance(ksize, (int, np.integer)) or ksize < 1:
        raise ValueError("kernel size must be a positive integer")
    return int(ksize) if int(ksize) % 2 else int(ksize) + 1


def read_image(path: str | Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_image(path: str | Path, img: np.ndarray) -> None:
    arr = _validate_image(img)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 2:
        out = arr
    elif arr.shape[2] == 4:
        out = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    elif arr.shape[2] == 1:
        out = arr[:, :, 0]
    else:
        out = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)
    if not cv2.imwrite(str(path), out):
        raise IOError(f"Cannot write {path}")


def resize(img: np.ndarray, size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Resize RGB/grayscale image; ``size`` follows OpenCV's (width, height) order."""
    arr = _validate_image(img)
    if len(size) != 2 or any(not isinstance(v, (int, np.integer)) or v < 1 for v in size):
        raise ValueError("size must be a pair of positive integers (width, height)")
    width, height = int(size[0]), int(size[1])
    source_h, source_w = arr.shape[:2]
    # INTER_AREA is the appropriate default when either dimension is reduced.
    interpolation = cv2.INTER_AREA if width < source_w or height < source_h else cv2.INTER_LINEAR
    return cv2.resize(arr, (width, height), interpolation=interpolation)


def to_gray(img: np.ndarray) -> np.ndarray:
    arr = _validate_image(img)
    if arr.ndim == 2:
        return arr.copy()
    if arr.shape[2] == 1:
        return arr[:, :, 0].copy()
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


def add_salt_pepper(img: np.ndarray, amount: float = 0.04, seed: int = 42) -> np.ndarray:
    arr = _validate_image(img)
    if not 0.0 <= float(amount) <= 1.0:
        raise ValueError("amount must be between 0 and 1")
    if arr.dtype != np.uint8:
        raise ValueError("salt-and-pepper noise expects uint8 image values in [0, 255]")
    rng = np.random.default_rng(seed)
    out = arr.copy()
    mask = rng.random(arr.shape[:2])
    out[mask < amount / 2] = 0
    out[(mask >= amount / 2) & (mask < amount)] = 255
    return out


def gaussian_blur(img: np.ndarray, ksize: int = 5, sigma: float = 0) -> np.ndarray:
    arr = _validate_image(img)
    return cv2.GaussianBlur(arr, (_odd_kernel(ksize), _odd_kernel(ksize)), sigma)


def median_filter(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    arr = _validate_image(img)
    return cv2.medianBlur(arr, _odd_kernel(ksize))


def threshold(gray: np.ndarray, method: str = "otsu", value: int = 127) -> tuple[np.ndarray, float]:
    """Return (binary mask where dark pixels = 255, threshold used)."""
    arr = _validate_image(gray)
    if arr.ndim != 2:
        raise ValueError("threshold expects a grayscale image")
    if arr.dtype != np.uint8:
        raise ValueError("threshold expects uint8 grayscale values in [0, 255]")
    if method == "otsu":
        threshold_value, binary = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elif method in {"fixed", "binary", "manual"}:
        if not 0 <= int(value) <= 255:
            raise ValueError("fixed threshold value must be in [0, 255]")
        threshold_value, binary = cv2.threshold(arr, int(value), 255, cv2.THRESH_BINARY_INV)
    else:
        raise ValueError(f"unsupported threshold method: {method}")
    return binary, float(threshold_value)
