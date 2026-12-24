import numpy as np
from src.evaluation.metrics import classification_metrics, seg_metrics


def test_classification_metrics_known_values():
    m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], ["a", "b"])
    assert m["accuracy"] == 0.75 and m["per_class_recall"] == {"a": 0.5, "b": 1.0} and m["balanced_accuracy"] == 0.75
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]


def test_seg_metrics_known_values():
    a = np.zeros((4, 4)); a[:2] = 1; b = np.zeros((4, 4)); b[:1] = 1
    m = seg_metrics(a, b)
    assert abs(m["dice"] - 2 * 4 / 12) < 1e-5 and abs(m["iou"] - 0.5) < 1e-5 and abs(m["pixel_recall"] - 1) < 1e-5
