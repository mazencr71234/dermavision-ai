"""Evaluation metrics from the report (§10). Every number is computed from supplied predictions; nothing is stored by default."""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def classification_metrics(y_true, y_pred, classes: list[str]) -> dict:
    labels = list(range(len(classes)))
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(yt, yp, labels=labels, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=labels)
    return {
        "n": int(len(yt)), "classes": classes,
        "accuracy": float(accuracy_score(yt, yp)),
        "precision_macro": float(p.mean()), "recall_macro": float(r.mean()),
        "f1_weighted": float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0)),
        "macro_f1": float(f.mean()), "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i, c in enumerate(classes)},
        "per_class_recall": {c: float(r[i]) for i, c in enumerate(classes)},
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion(cm, classes, path: Path, title: str = "Confusion matrix") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(cm, float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(norm, cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45); ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7, color="white" if norm[i, j] > .5 else "black")
    fig.colorbar(im, fraction=.046); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def seg_metrics(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> dict:
    """Binary masks (any dtype; >0 is foreground). Returns Dice, IoU, pixel precision and recall."""
    p, g = pred > 0, gt > 0
    tp = float((p & g).sum()); fp = float((p & ~g).sum()); fn = float((~p & g).sum())
    return {"dice": (2 * tp + eps) / (2 * tp + fp + fn + eps), "iou": (tp + eps) / (tp + fp + fn + eps),
            "pixel_precision": (tp + eps) / (tp + fp + eps), "pixel_recall": (tp + eps) / (tp + fn + eps)}


def mean_seg(rows: list[dict]) -> dict:
    keys = ["dice", "iou", "pixel_precision", "pixel_recall"]
    return {"n": len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in keys}, **{f"{k}_std": float(np.std([r[k] for r in rows])) for k in keys}} if rows else {"n": 0}


def save_report(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
