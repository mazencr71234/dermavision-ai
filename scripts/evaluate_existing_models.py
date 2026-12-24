#!/usr/bin/env python
"""Re-evaluate existing, non-smoke HAM10000 checkpoints on the untouched held-out test split.

This script never trains or changes model weights. Each metrics report is bound to the exact
checkpoint SHA-256 and test-split SHA-256 so stale metrics cannot be mistaken for current results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import DATA, HAM_CLASSES, MODELS, OUTPUTS  # noqa: E402
from src.evaluation.metrics import classification_metrics, plot_confusion, save_report  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_splits(split_dir: Path) -> tuple[dict[str, pd.DataFrame], Path]:
    paths = {k: split_dir / f"ham10000_{k}.csv" for k in ("train", "val", "test")}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing official HAM10000 split files: " + ", ".join(missing))
    frames = {k: pd.read_csv(p) for k, p in paths.items()}
    for name, frame in frames.items():
        required = {"image_id", "lesion_id", "dx", "path"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{name} split missing columns: {sorted(required - set(frame.columns))}")
        if frame.empty or frame.path.isna().any() or not frame.path.map(lambda x: Path(str(x)).is_file()).all():
            raise ValueError(f"{name} split contains no rows or missing image files")
        unknown = set(frame.dx.astype(str)) - set(HAM_CLASSES)
        if unknown:
            raise ValueError(f"{name} split contains unexpected labels: {sorted(unknown)}")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        for key in ("image_id", "lesion_id"):
            overlap = set(frames[a][key].astype(str)) & set(frames[b][key].astype(str))
            if overlap:
                raise ValueError(f"Data leakage: {key} overlap between {a} and {b}: {len(overlap)}")
    leakage_path = OUTPUTS / "reports" / "dataset" / "leakage_check.json"
    if not leakage_path.is_file():
        leakage_path = OUTPUTS / "reports" / "leakage_check.json"
    if not leakage_path.is_file():
        raise FileNotFoundError("The grouped split leakage audit is missing; refusing final test evaluation")
    leak = json.loads(leakage_path.read_text(encoding="utf-8"))
    if leak.get("leakage_free") is not True:
        raise ValueError(f"Leakage audit is not clean: {leak}")
    return frames, leakage_path


def evaluate_svm(test_df: pd.DataFrame, checkpoint: Path, split_path: Path, jobs: int) -> dict:
    import numpy as np
    from src.classification.svm import SVMPredictor, build_matrix, predict_labels

    predictor = SVMPredictor(checkpoint)
    if predictor.meta.get("smoke_test", True):
        raise ValueError("SVM checkpoint is a smoke-test model; final evaluation is blocked")
    X, y_true = build_matrix(test_df, cache=None, jobs=jobs)
    if len(y_true) != len(test_df):
        raise ValueError(f"SVM feature extraction skipped {len(test_df) - len(y_true)} test images")
    y_pred = predict_labels(predictor.bundle["pipeline"], X)
    report = classification_metrics(y_true, y_pred, HAM_CLASSES)
    report.update({
        "model": "SVM", "smoke_test": False,
        "evaluation": {
            "method": "reloaded_checkpoint_on_untouched_test_split",
            "checkpoint_path": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
            "test_split_sha256": sha256(split_path), "n_test_images": int(len(y_true)),
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        },
    })
    return report


def evaluate_efficientnet(test_df: pd.DataFrame, checkpoint: Path, split_path: Path, batch: int, workers: int) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from src.classification.efficientnet import EfficientNetPredictor, HamDS, predict_loader

    predictor = EfficientNetPredictor(checkpoint, device="cuda" if torch.cuda.is_available() else "cpu")
    if predictor.meta.get("smoke_test", True):
        raise ValueError("EfficientNet checkpoint is a smoke-test model; final evaluation is blocked")
    dataset = HamDS(test_df, train=False, size=predictor.size)
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers)
    probabilities, y_true = predict_loader(predictor.model, loader, predictor.dev)
    y_pred = probabilities.argmax(axis=1)
    if len(y_true) != len(test_df):
        raise ValueError(f"EfficientNet evaluated {len(y_true)} rows, expected {len(test_df)}")
    report = classification_metrics(y_true, y_pred, HAM_CLASSES)
    report.update({
        "model": "EfficientNetB0", "smoke_test": False,
        "evaluation": {
            "method": "reloaded_checkpoint_on_untouched_test_split",
            "checkpoint_path": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
            "test_split_sha256": sha256(split_path), "n_test_images": int(len(y_true)),
            "device": str(predictor.dev), "input_size": predictor.size,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        },
    })
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("svm", "efficientnet", "all"), default="all")
    parser.add_argument("--splits", type=Path, default=DATA / "metadata" / "splits")
    parser.add_argument("--models-dir", type=Path, default=MODELS)
    parser.add_argument("--reports-dir", type=Path, default=OUTPUTS / "reports")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    frames, _ = verify_splits(args.splits)
    test_df = frames["test"]
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    requested = ("svm", "efficientnet") if args.model == "all" else (args.model,)
    completed = {}
    for kind in requested:
        filename = "svm_ham10000.joblib" if kind == "svm" else "efficientnet_b0_ham10000.pt"
        checkpoint = args.models_dir / filename
        if not checkpoint.is_file():
            completed[kind] = {"state": "missing_checkpoint", "path": str(checkpoint)}
            print(f"{kind}: checkpoint missing; no metric generated")
            continue
        if kind == "svm":
            report = evaluate_svm(test_df, checkpoint, args.splits / "ham10000_test.csv", args.jobs)
        else:
            report = evaluate_efficientnet(test_df, checkpoint, args.splits / "ham10000_test.csv", args.batch, args.workers)
        out = args.reports_dir / f"{kind}_metrics.json"
        save_report(report, out)
        plot_confusion(report["confusion_matrix"], HAM_CLASSES, args.reports_dir / f"{kind}_confusion_test.png", f"{kind} – held-out test")
        completed[kind] = {"state": "evaluated", "report": str(out), "checkpoint_sha256": report["evaluation"]["checkpoint_sha256"],
                           "test_n": report["n"], "accuracy": report["accuracy"], "macro_f1": report["macro_f1"],
                           "balanced_accuracy": report["balanced_accuracy"]}
        print(f"{kind}: evaluated {report['n']} held-out images | accuracy={report['accuracy']:.4f} | macro-F1={report['macro_f1']:.4f} | balanced-accuracy={report['balanced_accuracy']:.4f}")
    summary = {"state": "completed_with_missing_models" if any(v.get("state") != "evaluated" for v in completed.values()) else "completed",
               "models": completed, "classes": HAM_CLASSES, "test_split_sha256": sha256(args.splits / "ham10000_test.csv"),
               "evaluated_at": datetime.now(timezone.utc).isoformat()}
    save_report(summary, args.reports_dir / "existing_checkpoint_evaluation_summary.json")
    return 0 if any(v.get("state") == "evaluated" for v in completed.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
