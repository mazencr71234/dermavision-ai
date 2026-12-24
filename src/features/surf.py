"""Section S6 – SURF.

1. `opencv_surf_available()` tests the real OpenCV SURF (patented, needs a non-free contrib build).
2. The functions below are an *educational re-implementation* of the SURF stages
   (integral image -> box-filter approximate Hessian -> determinant -> NMS -> Haar-wavelet orientation
   -> 64-d descriptor -> matching). It is NOT OpenCV's SURF and the UI labels it "SURF-style".
   Known simplifications vs. the original: filter lobes use integer sizes without scale-space interpolation, no sub-pixel
   refinement, simplified Gaussian weighting, no upright (U-SURF) variant, and no Laplacian-sign index. Its keypoints and
   descriptors will therefore NOT match those of OpenCV SURF; use it to study the algorithm, not to reproduce published numbers.
"""
from __future__ import annotations
import cv2
import numpy as np


def opencv_surf_available() -> bool:
    try:
        cv2.xfeatures2d.SURF_create(400)
        return True
    except Exception:
        return False


def integral_image(gray: np.ndarray) -> np.ndarray:
    return np.pad(gray.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def box(ii, r0, c0, r1, c1):
    """Sum over [r0:r1, c0:c1) using the integral image (clipped to bounds)."""
    H, W = ii.shape[0] - 1, ii.shape[1] - 1
    r0, r1 = np.clip([r0, r1], 0, H); c0, c1 = np.clip([c0, c1], 0, W)
    return ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]


def hessian_det_response(ii: np.ndarray, size: int) -> np.ndarray:
    """det(H_approx) = Dxx*Dyy - (0.9*Dxy)^2 for a filter of side `size` (9, 15, 21, 27...)."""
    H, W = ii.shape[0] - 1, ii.shape[1] - 1
    l = size // 3
    b = (size - 1) // 2
    rr, cc = np.mgrid[0:H, 0:W]
    def S(r0, c0, r1, c1):
        r0 = np.clip(r0, 0, H); r1 = np.clip(r1, 0, H); c0 = np.clip(c0, 0, W); c1 = np.clip(c1, 0, W)
        return ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]
    # Dyy: 3 stacked lobes (+1,-2,+1) of width 2l-1 and height l
    w2 = 2 * l - 1
    dyy = (S(rr - l - l // 2, cc - w2 // 2, rr - l // 2, cc + w2 // 2 + 1)
           - 2 * S(rr - l // 2, cc - w2 // 2, rr + l // 2 + 1, cc + w2 // 2 + 1)
           + S(rr + l // 2 + 1, cc - w2 // 2, rr + l // 2 + 1 + l, cc + w2 // 2 + 1))
    dxx = (S(rr - w2 // 2, cc - l - l // 2, rr + w2 // 2 + 1, cc - l // 2)
           - 2 * S(rr - w2 // 2, cc - l // 2, rr + w2 // 2 + 1, cc + l // 2 + 1)
           + S(rr - w2 // 2, cc + l // 2 + 1, rr + w2 // 2 + 1, cc + l // 2 + 1 + l))
    dxy = (S(rr - l, cc + 1, rr, cc + 1 + l) + S(rr + 1, cc - l, rr + 1 + l, cc)
           - S(rr - l, cc - l, rr, cc) - S(rr + 1, cc + 1, rr + 1 + l, cc + 1 + l))
    a = 1.0 / (size * size)
    return (dxx * a) * (dyy * a) - (0.9 * dxy * a) ** 2


def detect(gray: np.ndarray, sizes=(9, 15, 21), thresh=1e-5, max_kp=150) -> list[tuple[int, int, int, float]]:
    """Return keypoints (x, y, size, response) after 3x3 NMS per scale, strongest first."""
    ii = integral_image(gray.astype(np.float64) / 255.0)
    kps = []
    for s in sizes:
        r = hessian_det_response(ii, s)
        mx = cv2.dilate(r.astype(np.float32), np.ones((3, 3), np.uint8))
        ys, xs = np.where((r >= mx) & (r > thresh))
        margin = s
        for y, x in zip(ys, xs):
            if margin <= x < gray.shape[1] - margin and margin <= y < gray.shape[0] - margin:
                kps.append((int(x), int(y), s, float(r[y, x])))
    kps.sort(key=lambda k: -k[3])
    return kps[:max_kp]


def haar(ii, x, y, s):
    """Haar wavelet responses (dx, dy) of side s at (x, y)."""
    h = s // 2
    dx = box(ii, y - h, x, y + h, x + h) - box(ii, y - h, x - h, y + h, x)
    dy = box(ii, y, x - h, y + h, x + h) - box(ii, y - h, x - h, y, x + h)
    return dx, dy


def orientation(ii, x, y, scale):
    s = max(2, int(round(scale / 3)))
    rs = 6 * s
    vecs = []
    for i in range(-6, 7):
        for j in range(-6, 7):
            if i * i + j * j <= 36:
                dx, dy = haar(ii, x + i * s, y + j * s, 4 * s)
                g = np.exp(-(i * i + j * j) / (2 * 2.0 ** 2))
                vecs.append((dx * g, dy * g))
    v = np.array(vecs)
    ang = np.arctan2(v[:, 1], v[:, 0])
    best, bm = 0.0, 0.0
    for t in np.arange(0, 2 * np.pi, np.pi / 12):
        d = np.angle(np.exp(1j * (ang - t)))
        sel = np.abs(d) < np.pi / 6
        m = np.hypot(v[sel, 0].sum(), v[sel, 1].sum())
        if m > bm:
            bm, best = m, np.arctan2(v[sel, 1].sum(), v[sel, 0].sum())
    return float(best)


def describe(gray: np.ndarray, kps) -> tuple[list, np.ndarray]:
    """64-d SURF-style descriptor: 4x4 subregions x (sum dx, sum|dx|, sum dy, sum|dy|)."""
    ii = integral_image(gray.astype(np.float64) / 255.0)
    out, keep = [], []
    for (x, y, size, resp) in kps:
        s = max(2, int(round(size / 3)))
        th = orientation(ii, x, y, size)
        c, sn = np.cos(th), np.sin(th)
        d = []
        for gi in range(4):
            for gj in range(4):
                sx = sax = sy = say = 0.0
                for u in range(5):
                    for v in range(5):
                        px = (gi * 5 + u - 10 + 0.5) * s
                        py = (gj * 5 + v - 10 + 0.5) * s
                        X, Y = int(round(x + c * px - sn * py)), int(round(y + sn * px + c * py))
                        dx, dy = haar(ii, X, Y, 2 * s)
                        rdx, rdy = c * dx + sn * dy, -sn * dx + c * dy
                        sx += rdx; sax += abs(rdx); sy += rdy; say += abs(rdy)
                d += [sx, sax, sy, say]
        d = np.array(d, np.float32)
        n = np.linalg.norm(d)
        if n > 1e-9:
            out.append(d / n); keep.append((x, y, size, resp, th))
    return keep, (np.array(out, np.float32) if out else np.zeros((0, 64), np.float32))


def match(d1: np.ndarray, d2: np.ndarray, ratio: float = 0.75):
    if len(d1) < 2 or len(d2) < 2:
        return []
    bf = cv2.BFMatcher(cv2.NORM_L2)
    return [m for m, n in bf.knnMatch(d1, d2, k=2) if m.distance < ratio * n.distance]


def draw(rgb, kps):
    out = rgb.copy()
    for k in kps:
        x, y, size = k[0], k[1], k[2]
        cv2.circle(out, (x, y), max(2, size // 2), (214, 174, 112), 1)
        if len(k) > 4:
            cv2.line(out, (x, y), (int(x + size / 2 * np.cos(k[4])), int(y + size / 2 * np.sin(k[4]))), (217, 130, 114), 1)
    return out
