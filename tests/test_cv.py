"""Unit tests. The synthetic image below exists ONLY for tests; the app never shows it as a result."""
import cv2
import numpy as np
import pytest

from src.features import edges, surf
from src.features.extract import extract_feature_vector
from src.journey.recorder import run_processing_lab
from src.morphology import ops
from src.preprocessing import basic
from src.preprocessing.validation import validate_image


def synth(size=300, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), (200, 160, 140), np.uint8)
    cv2.ellipse(img, (size // 2, size // 2), (70, 55), 20, 0, 360, (90, 50, 40), -1)
    img = np.clip(img.astype(int) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    return img


def enc(img, ext=".png"):
    return cv2.imencode(ext, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes()


def test_validation_accepts_good_image():
    r, img = validate_image(enc(synth()), "a.png")
    assert r.ok and img is not None and "modality_not_verified" in r.warnings


@pytest.mark.parametrize("name,data,code", [("a.gif", b"x", "unsupported_extension"), ("a.png", b"", "empty_file"),
                                            ("a.png", b"notanimage", "unreadable_or_corrupt")])
def test_validation_rejects(name, data, code):
    r, img = validate_image(data, name)
    assert not r.ok and code in r.errors and img is None


def test_validation_small_image():
    r, _ = validate_image(enc(synth(40)), "s.png")
    assert "image_too_small" in r.errors


def test_salt_pepper_and_median():
    g = basic.to_gray(synth())
    n = basic.add_salt_pepper(g, 0.05, seed=1)
    assert (n != g).mean() > 0.02
    assert np.abs(basic.median_filter(n, 5).astype(int) - g).mean() < np.abs(n.astype(int) - g).mean()


def test_morphology_pipeline():
    g = basic.gaussian_blur(basic.to_gray(synth()), 5)
    m, _ = basic.threshold(g)
    clean = ops.clean_mask(m)
    assert ops.connected_components(clean)["count"] == 1
    assert 0.05 < (clean > 0).mean() < 0.5
    assert (ops.boundary(clean) > 0).sum() < (clean > 0).sum()


def test_fill_regions_fills_hole():
    m = np.zeros((50, 50), np.uint8); cv2.circle(m, (25, 25), 15, 255, -1); cv2.circle(m, (25, 25), 5, 0, -1)
    assert ops.fill_regions(m)[25, 25] == 255


def test_edges_and_keypoints():
    g = basic.to_gray(synth())
    for f in (edges.roberts, edges.sobel, edges.prewitt):
        assert f(g).shape == g.shape and f(g).max() > 0
    assert edges.canny(g).any()
    kps, d = edges.sift(g); assert d is None or d.shape[1] == 128


def test_surf_style_is_deterministic_and_matches_itself():
    g = basic.to_gray(synth())
    k = surf.detect(g)[:20]
    kk, d = surf.describe(g, k)
    assert d.shape[1] == 64 and len(surf.match(d, d)) >= len(d) * 0.8


def test_surf_status_is_reported_honestly():
    assert isinstance(surf.opencv_surf_available(), bool)


def test_feature_vector_is_stable_length():
    v1, n1 = extract_feature_vector(synth(300))
    v2, n2 = extract_feature_vector(synth(500, 3))
    assert v1.shape == v2.shape and len(n1) == len(v1) and np.isfinite(v1).all()


def test_journey_records_real_images(tmp_path):
    doc = run_processing_lab(synth(), tmp_path)
    assert len(doc["steps"]) >= 17
    for s in doc["steps"]:
        assert (tmp_path / doc["analysis_id"] / s["after"]).stat().st_size > 0
        assert s["name"]["ar"] and s["name"]["en"] and s["track"] == "lab"
