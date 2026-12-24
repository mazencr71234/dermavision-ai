"""Classical (non-learned) lesion mask: blur -> Otsu -> morphology. NOT U-Net.
Used (a) for SVM shape features consistently at train and inference time and (b) as a clearly-labelled Lab experiment."""
import cv2
import numpy as np

from src.morphology import ops
from src.preprocessing import basic


def classical_mask(rgb: np.ndarray, size: int = 256) -> np.ndarray:
    small = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    g = basic.gaussian_blur(basic.to_gray(small), 5)
    m, _ = basic.threshold(g, "otsu")
    # a border-touching foreground usually means the skin, not the lesion: invert
    if m[0].mean() > 127 and m[-1].mean() > 127 and m[:, 0].mean() > 127:
        m = cv2.bitwise_not(m)
    return cv2.resize(ops.clean_mask(m, 7), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
