"""Section S2 – morphological operations on binary images / segmentation masks."""
from __future__ import annotations
import cv2
import numpy as np


def _binary_mask(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("morphological operations expect a non-empty 2D mask")
    return (arr > 0).astype(np.uint8) * 255


def structuring_element(shape: str = "ellipse", size: int = 5) -> np.ndarray:
    shapes = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}
    if shape not in shapes:
        raise ValueError(f"unsupported structuring element shape: {shape}")
    if not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError("structuring element size must be a positive integer")
    return cv2.getStructuringElement(shapes[shape], (int(size), int(size)))


def erode(m, se): return cv2.erode(_binary_mask(m), se)
def dilate(m, se): return cv2.dilate(_binary_mask(m), se)
def opening(m, se): return cv2.morphologyEx(_binary_mask(m), cv2.MORPH_OPEN, se)
def closing(m, se): return cv2.morphologyEx(_binary_mask(m), cv2.MORPH_CLOSE, se)


def boundary(mask: np.ndarray, se: np.ndarray | None = None) -> np.ndarray:
    """Boundary extraction: A - erode(A)."""
    binary = _binary_mask(mask)
    se = se if se is not None else structuring_element("rect", 3)
    return cv2.subtract(binary, cv2.erode(binary, se))


def fill_regions(mask: np.ndarray) -> np.ndarray:
    """Fill holes via flood fill from the border (background), then invert."""
    binary = _binary_mask(mask)
    h, w = binary.shape
    padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(binary, holes)


def connected_components(mask: np.ndarray, connectivity: int = 8) -> dict:
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    binary = (_binary_mask(mask) > 0).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=connectivity)
    components = [{
        "label": i,
        "area": int(stats[i, cv2.CC_STAT_AREA]),
        "bbox": [int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])],
        "centroid": [float(centroids[i][0]), float(centroids[i][1])],
    } for i in range(1, n)]
    return {"count": n - 1, "labels": labels, "components": sorted(components, key=lambda item: -item["area"])}


def largest_component(mask: np.ndarray) -> np.ndarray:
    binary = _binary_mask(mask)
    components = connected_components(binary)
    if components["count"] == 0:
        return np.zeros_like(binary)
    return ((components["labels"] == components["components"][0]["label"]) * 255).astype(np.uint8)


def clean_mask(mask: np.ndarray, size: int = 5) -> np.ndarray:
    """Typical mask post-processing: open -> close -> fill -> keep largest component."""
    se = structuring_element("ellipse", size)
    return largest_component(fill_regions(closing(opening(mask, se), se)))
