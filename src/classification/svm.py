"""SVM branch (Traditional ML baseline). Train/val/test discipline:
hyper-parameters are chosen on VAL only; TEST is evaluated once, on request."""
from __future__ import annotations
import itertools
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config.settings import HAM_CLASSES, MODELS, OUTPUTS, SEED
from src.evaluation.metrics import classification_metrics, plot_confusion, save_report
from src.features.extract import extract_feature_vector
from src.features.selection import build_svm_pipeline
from src.preprocessing.basic import read_image
from src.segmentation.classical import classical_mask

log = logging.getLogger(__name__)
MODEL_FILE = "svm_ham10000.joblib"


def features_for(rgb: np.ndarray) -> np.ndarray:
    return extract_feature_vector(rgb, classical_mask(rgb))[0]


def _one(path: str) -> tuple[np.ndarray | None, str | None]:
    try:
        return features_for(read_image(path)), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def build_matrix(df: pd.DataFrame, cache: Path | None = None, path_col: str = "path", jobs: int = 1) -> tuple[np.ndarray, np.ndarray]:
    if cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["ids"]) == list(df["image_id"]):
            log.info("using cached features %s", cache)
            return z["X"], z["y"]
    log.info("extracting features from %d images (jobs=%d)", len(df), jobs)
    results = joblib.Parallel(n_jobs=jobs, verbose=5 if len(df) > 200 else 0)(joblib.delayed(_one)(str(p)) for p in df[path_col])
    X, y, ids = [], [], []
    for (vec, err), r in zip(results, df.itertuples()):
        if vec is None:                       # keep going, but never silently
            log.warning("skipping %s: %s", r.image_id, err)
            continue
        X.append(vec); y.append(HAM_CLASSES.index(r.dx)); ids.append(r.image_id)
    if not X:
        raise RuntimeError("No image could be read: check the 'path' column of the split files.")
    X, y = np.stack(X), np.array(y)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=X, y=y, ids=np.array(ids))
    return X, y


def predict_labels(pipe, X: np.ndarray) -> np.ndarray:
    """The ONE decision rule (highest class probability), used both for evaluation and for inference."""
    return pipe.named_steps["svm"].classes_[pipe.predict_proba(X).argmax(1)]


PREPROCESSING = {"feature_image_size": [128, 128], "colour_space": "RGB (HSV for histograms)",
                 "mask": "classical Otsu + morphology (not U-Net)",
                 "features": ["mean/std RGB", "colour histograms", "GLCM", "HOG", "shape", "gradient magnitude"],
                 "pipeline": ["VarianceThreshold", "StandardScaler", "SelectKBest(f_classif)", "RBF SVC (class_weight=balanced)"],
                 "decision_rule": "argmax of predict_proba"}


def train(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame | None = None, out_dir: Path = MODELS,
          rep_dir: Path = OUTPUTS / "reports", cache_dir: Path | None = None, smoke: bool = False,
          grid: dict | None = None, jobs: int = 1) -> dict:
    t0 = time.time()
    Xtr, ytr = build_matrix(train_df, cache_dir / "svm_train.npz" if cache_dir else None, jobs=jobs)
    Xva, yva = build_matrix(val_df, cache_dir / "svm_val.npz" if cache_dir else None, jobs=jobs)
    grid = grid or {"C": [1, 10, 100], "gamma": ["scale", 1e-3], "k": ["all", 100]}
    combos = list(itertools.product(grid["C"], grid["gamma"], grid["k"]))
    best, trials = (-1, None), []
    for n, (C, gamma, k) in enumerate(combos, 1):
        kk = k if k == "all" else min(k, Xtr.shape[1])
        # probability=False makes the search several times faster; only the winner is refitted with probabilities
        pipe = build_svm_pipeline(kk, C, gamma, probability=False).fit(Xtr, ytr)
        f1 = f1_score(yva, pipe.predict(Xva), average="macro", zero_division=0)
        log.info("[%d/%d] C=%s gamma=%s k=%s val macro-F1=%.4f", n, len(combos), C, gamma, k, f1)
        trials.append({"C": C, "gamma": gamma, "k": k, "val_macro_f1": float(f1)})
        if f1 > best[0]:
            best = (f1, (kk, C, gamma), {"C": C, "gamma": gamma, "k": k})
    log.info("fitting the final model with probability estimates: %s", best[2])
    pipe = build_svm_pipeline(*best[1]).fit(Xtr, ytr)
    present = sorted(set(ytr) | set(yva))
    out = {"model": "SVM", "smoke_test": smoke, "trained": True, "seed": SEED, "n_train": int(len(ytr)), "n_val": int(len(yva)),
           "best_params": best[2], "trials": trials, "classes": HAM_CLASSES, "classes_present_in_train_val": [HAM_CLASSES[i] for i in present],
           "mask_source": "classical_otsu_morphology (not U-Net)",
           "val": classification_metrics(yva, predict_labels(pipe, Xva), HAM_CLASSES)}
    if test_df is not None:
        Xte, yte = build_matrix(test_df, cache_dir / "svm_test.npz" if cache_dir else None, jobs=jobs)
        out["test"] = classification_metrics(yte, predict_labels(pipe, Xte), HAM_CLASSES)
        plot_confusion(out["test"]["confusion_matrix"], HAM_CLASSES, rep_dir / "svm_confusion_test.png", "SVM – test")
    out["seconds"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in out.items() if k not in ("val", "test", "trials")}
    tmp = out_dir / (MODEL_FILE + ".tmp")
    joblib.dump({"pipeline": pipe, "classes": HAM_CLASSES, "preprocessing": PREPROCESSING, "meta": meta}, tmp)
    tmp.replace(out_dir / MODEL_FILE)          # an interrupted save never leaves a half-written model
    save_report({str(i): c for i, c in enumerate(HAM_CLASSES)}, out_dir / "svm_class_mapping.json")
    save_report({**PREPROCESSING, "best_params": best[2], "seed": SEED, "smoke_test": smoke}, out_dir / "svm_preprocessing.json")
    save_report(out, rep_dir / "svm_metrics.json")
    return out


class SVMPredictor:
    def __init__(self, path: Path | None = None):
        self.bundle = joblib.load(path or MODELS / MODEL_FILE)
        declared = list(self.bundle.get("classes", []))
        if declared != list(HAM_CLASSES):
            raise ValueError(f"SVM class mapping mismatch: expected {HAM_CLASSES}, checkpoint has {declared}")
        if "pipeline" not in self.bundle or "svm" not in getattr(self.bundle["pipeline"], "named_steps", {}):
            raise ValueError("SVM checkpoint does not contain the expected fitted pipeline")
        self.meta = self.bundle.get("meta", {})

    def predict(self, rgb: np.ndarray) -> dict:
        proba = self.bundle["pipeline"].predict_proba(features_for(rgb)[None])[0]
        classes = self.bundle["pipeline"].named_steps["svm"].classes_
        full = np.zeros(len(HAM_CLASSES)); full[classes] = proba
        i = int(full.argmax())
        return {"label": HAM_CLASSES[i], "confidence": float(full[i]), "probabilities": {c: float(p) for c, p in zip(HAM_CLASSES, full)}}
