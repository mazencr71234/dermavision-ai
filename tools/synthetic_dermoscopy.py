"""Procedural, clearly ARTIFICIAL dermoscopy-style image generator.

Used for (a) the landing-page artwork, (b) the image-processing audit and (c) demos. It contains no patient data and must always
be captioned as an illustration. Deterministic for a given seed. Returns (rgb uint8, lesion_mask uint8 0/255)."""
from __future__ import annotations
import cv2
import numpy as np
from scipy.spatial import cKDTree


def _noise(h, w, sigma, rng, amp=1.0):
    n = rng.standard_normal((h, w)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigma)
    return amp * n / (n.std() + 1e-6)


def generate(size: int = 900, seed: int = 7, hairs: int = 3, tone: tuple = (219, 176, 154)) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.array(tone, np.float32)[None, None, :] * np.ones((h, w, 3), np.float32)
    # skin: large-scale tone drift, pores, faint creases
    base *= (1 + 0.035 * _noise(h, w, size / 4, rng))[..., None]
    base *= (1 + 0.03 * _noise(h, w, 1.3, rng))[..., None]
    crease = _noise(h, w, 6, rng); crease = cv2.GaussianBlur(crease, (0, 0), 1) * np.abs(np.sin(xx / size * 9 + 2 * crease))
    base *= (1 - 0.025 * np.clip(crease, 0, 2))[..., None]
    # lesion contour: radius modulated by low-order harmonics + fine jitter
    cx, cy = w * (0.5 + 0.03 * rng.uniform(-1, 1)), h * (0.5 + 0.03 * rng.uniform(-1, 1))
    th = np.arctan2(yy - cy, xx - cx); r = np.hypot(xx - cx, yy - cy)
    R = size * 0.27
    rad = R * (1 + sum(rng.uniform(0.02, 0.10) / k * np.cos(k * th + rng.uniform(0, 6.28)) for k in range(2, 7)))
    rad = rad * (1 + 0.025 * _noise(h, w, 9, rng))
    d = (r - rad) / (size * 0.012)                       # signed, scaled distance to the border
    inside = 1 / (1 + np.exp(np.clip(d, -30, 30)))       # soft mask
    mask = (inside > 0.5).astype(np.uint8) * 255
    # pigment field
    f1, f2, f3 = (_noise(h, w, s, rng) for s in (size / 10, size / 22, size / 45))
    core = np.clip(0.5 + 0.35 * f1 + 0.2 * f2, 0, 1)[..., None]
    brown_d, brown_l = np.array([52, 30, 26], np.float32), np.array([128, 78, 54], np.float32)
    pig = brown_d * (1 - core) + brown_l * core
    pig = pig + (np.clip(f3, 0, 3)[..., None] * np.array([-10, -4, 6], np.float32))
    blue = np.clip(f2 - 0.8, 0, 2)[..., None] * np.array([-35, -10, 30], np.float32); pig = pig + blue   # blue-grey areas
    red = np.clip(-f1 - 0.9, 0, 2)[..., None] * np.array([40, -12, -10], np.float32); pig = pig + red
    # pigment network (Voronoi web) concentrated toward the periphery
    pts = rng.uniform(0, size, (260, 2)); dd, _ = cKDTree(pts).query(np.stack([xx.ravel(), yy.ravel()], 1), k=2)
    web = np.clip(1 - (dd[:, 1] - dd[:, 0]).reshape(h, w) / 4.5, 0, 1); web = cv2.GaussianBlur(web, (0, 0), 0.9)
    periph = np.clip((r / (rad + 1e-3)), 0, 1.2) ** 2
    pig = pig * (1 - 0.35 * (web * np.clip(periph, 0.2, 1))[..., None])
    # globules
    glob = np.zeros((h, w), np.float32)
    for _ in range(46):
        a, rr = rng.uniform(0, 6.28), rng.uniform(0.05, 0.85) * R
        gx, gy = int(cx + rr * np.cos(a)), int(cy + rr * np.sin(a)); cv2.circle(glob, (gx, gy), int(rng.uniform(2, 6)), 1.0, -1)
    glob = cv2.GaussianBlur(glob, (0, 0), 1.2); pig = pig * (1 - 0.45 * glob[..., None])
    img = base * (1 - inside[..., None]) + pig * inside[..., None]
    # soft halo / border shading
    img *= (1 - 0.10 * np.exp(-np.abs(d) / 2.2)[..., None] * (1 - inside[..., None]))
    # hairs
    hair = np.zeros((h, w), np.float32)
    for _ in range(hairs):
        x0, y0 = rng.uniform(0, size, 2); ang = rng.uniform(0, 3.14); L = rng.uniform(0.35, 0.8) * size
        pts_h = np.array([[x0 + t * np.cos(ang) + 18 * np.sin(t / 60), y0 + t * np.sin(ang) + 18 * np.cos(t / 90)] for t in np.linspace(-L / 2, L / 2, 60)], np.int32)
        cv2.polylines(hair, [pts_h], False, 1.0, int(rng.integers(1, 3)), cv2.LINE_AA)
    hair = cv2.GaussianBlur(hair, (0, 0), 0.8); img = img * (1 - 0.55 * hair[..., None]) + np.array([40, 28, 24]) * 0.55 * hair[..., None]
    # optics: vignette, specular glints, sensor noise
    v = np.hypot(xx - w / 2, yy - h / 2) / (size * 0.72); img *= (1 - 0.35 * np.clip(v, 0, 1) ** 2.2)[..., None]
    for _ in range(5):
        gx, gy = rng.uniform(0.15, 0.85, 2) * size; g = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * rng.uniform(2, 5) ** 2)); img += 55 * g[..., None] * (0.4 + inside[..., None] * 0.6)
    img += rng.normal(0, 2.2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), mask
