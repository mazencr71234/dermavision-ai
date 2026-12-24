"""Section S3 – handcrafted features for the SVM branch (colour, texture, shape, gradients)."""
from __future__ import annotations
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog
from skimage.measure import regionprops, label

FEATURE_SIZE = (128, 128)


def mean_pixel(rgb, mask=None):
    px = rgb[mask > 0] if mask is not None and mask.any() else rgb.reshape(-1, 3)
    return px.mean(0), px.std(0)


def color_histogram(rgb, bins=8, mask=None):
    m = (mask > 0).astype(np.uint8) if mask is not None and mask.any() else None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    out = []
    for img, ch, rng in [(rgb, 0, 256), (rgb, 1, 256), (rgb, 2, 256), (hsv, 0, 180), (hsv, 1, 256)]:
        h = cv2.calcHist([img], [ch], m, [bins], [0, rng]).ravel()
        out.append(h / max(h.sum(), 1e-9))
    return np.concatenate(out)


def glcm_features(gray, distances=(1, 3), levels=32):
    q = (gray.astype(np.float32) / 256 * levels).astype(np.uint8)
    g = graycomatrix(q, list(distances), [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=levels, symmetric=True, normed=True)
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    return np.concatenate([graycoprops(g, p).mean(axis=1) for p in props])


def hog_features(gray):
    g = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    return hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)


def shape_features(mask):
    if mask is None or not (mask > 0).any():
        return np.zeros(7)
    props = max(regionprops(label(mask > 0)), key=lambda r: r.area)
    per = max(props.perimeter, 1e-9)
    return np.array([props.area / mask.size, per / max(mask.shape), 4 * np.pi * props.area / per ** 2,
                     props.solidity, props.eccentricity, props.extent, props.axis_major_length / max(props.axis_minor_length, 1e-9)])


def gradient_features(gray):
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    return np.array([mag.mean(), mag.std(), np.percentile(mag, 90)])


def extract_feature_vector(rgb: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, list[str]]:
    """Return (vector, names). `mask` is optional (e.g. from U-Net) and is resized to FEATURE_SIZE."""
    rgb = cv2.resize(rgb, FEATURE_SIZE, interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask, FEATURE_SIZE, interpolation=cv2.INTER_NEAREST) if mask is not None else None
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mu, sd = mean_pixel(rgb, m)
    parts = [("mean_rgb", mu), ("std_rgb", sd), ("hist", color_histogram(rgb, mask=m)),
             ("glcm", glcm_features(gray)), ("hog", hog_features(gray)),
             ("shape", shape_features(m)), ("grad", gradient_features(gray))]
    vec = np.concatenate([p for _, p in parts]).astype(np.float32)
    names = [f"{n}_{i}" for n, p in parts for i in range(len(p))]
    return vec, names
