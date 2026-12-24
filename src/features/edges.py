"""Section S4 – edge and corner/feature detection."""
from __future__ import annotations
import cv2
import numpy as np

_ROBERTS = (np.array([[1, 0], [0, -1]], np.float32), np.array([[0, 1], [-1, 0]], np.float32))
_PREWITT = (np.array([[-1, 0, 1]] * 3, np.float32), np.array([[-1, 0, 1]] * 3, np.float32).T)


def _mag(gray, kx, ky):
    g = gray.astype(np.float32)
    m = np.hypot(cv2.filter2D(g, -1, kx), cv2.filter2D(g, -1, ky))
    return cv2.normalize(m, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def roberts(gray): return _mag(gray, *_ROBERTS)
def prewitt(gray): return _mag(gray, *_PREWITT)


def sobel(gray, ksize=3):
    g = gray.astype(np.float32)
    m = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=ksize), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=ksize))
    return cv2.normalize(m, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def canny(gray, low=50, high=150, blur=5):
    return cv2.Canny(cv2.GaussianBlur(gray, (blur | 1, blur | 1), 0), low, high)


def harris(gray, block=2, ksize=3, k=0.04, rel_thresh=0.01):
    r = cv2.cornerHarris(np.float32(gray), block, ksize, k)
    return r, (r > rel_thresh * r.max())


def draw_corners(rgb, resp_mask):
    out = rgb.copy()
    out[cv2.dilate(resp_mask.astype(np.uint8), None) > 0] = (217, 130, 114)
    return out


def sift(gray, n=500):
    s = cv2.SIFT_create(nfeatures=n)
    return s.detectAndCompute(gray, None)


def draw_keypoints(rgb, kps):
    return cv2.drawKeypoints(rgb, kps, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
