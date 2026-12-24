import numpy as np
import pytest

from src.preprocessing import basic
from src.morphology import ops


def test_resize_uses_area_when_either_dimension_is_reduced_and_keeps_shape():
    portrait = np.zeros((400, 100, 3), dtype=np.uint8)
    landscape = np.zeros((100, 400, 3), dtype=np.uint8)
    assert basic.resize(portrait, (200, 200)).shape == (200, 200, 3)
    assert basic.resize(landscape, (200, 200)).shape == (200, 200, 3)


def test_noise_does_not_mutate_original_and_is_reproducible():
    img = np.full((40, 40, 3), 128, dtype=np.uint8)
    original = img.copy()
    first = basic.add_salt_pepper(img, 0.1, seed=9)
    second = basic.add_salt_pepper(img, 0.1, seed=9)
    assert np.array_equal(img, original)
    assert np.array_equal(first, second)


def test_invalid_image_parameters_are_reported():
    img = np.zeros((20, 20), dtype=np.uint8)
    with pytest.raises(ValueError):
        basic.resize(img, (0, 20))
    with pytest.raises(ValueError):
        basic.gaussian_blur(img, 0)
    with pytest.raises(ValueError):
        basic.add_salt_pepper(img, 1.1)
    with pytest.raises(ValueError):
        basic.threshold(img, "unknown")


def test_morphology_normalizes_mask_and_rejects_non_2d():
    mask = np.zeros((30, 30), dtype=np.float32)
    mask[8:22, 8:22] = 1.0
    se = ops.structuring_element("ellipse", 3)
    result = ops.opening(mask, se)
    assert result.dtype == np.uint8 and result.shape == mask.shape
    with pytest.raises(ValueError):
        ops.fill_regions(np.zeros((10, 10, 3), dtype=np.uint8))


def test_region_fill_and_largest_component_edge_cases():
    empty = np.zeros((20, 20), dtype=np.uint8)
    assert not ops.fill_regions(empty).any()
    assert not ops.largest_component(empty).any()
    ring = np.zeros((20, 20), dtype=np.uint8)
    ring[3:17, 3:17] = 255
    ring[7:13, 7:13] = 0
    filled = ops.fill_regions(ring)
    assert filled[9, 9] == 255
