import cv2
import numpy as np


def overlay(rgb: np.ndarray, mask: np.ndarray, gt: np.ndarray | None = None, alpha: float = 0.35) -> np.ndarray:
    """Semi-transparent coral fill + coral contour for the prediction; optional gold contour for a reference mask."""
    out = rgb.copy()
    m = mask > 0
    out[m] = (out[m] * (1 - alpha) + np.array([217, 130, 114]) * alpha).astype(np.uint8)
    cs, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (217, 130, 114), max(1, rgb.shape[0] // 200))
    if gt is not None:
        cg, _ = cv2.findContours((gt > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cg, -1, (214, 174, 112), max(1, rgb.shape[0] // 200))
    return out
