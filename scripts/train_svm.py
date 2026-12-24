#!/usr/bin/env python
"""Train the SVM baseline. Hyper-parameters are selected on VAL; add --evaluate-test to score TEST once at the end.
  python scripts/train_svm.py [--limit 200] [--evaluate-test]
--limit trains on a small random sample and marks the result as a SMOKE TEST (never a final result)."""
import argparse, logging, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import DATA, MODELS, OUTPUTS, SEED  # noqa: E402
from src.classification import svm  # noqa: E402



def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(DATA / "metadata/splits")); ap.add_argument("--limit", type=int)
    ap.add_argument("--evaluate-test", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1, help="CPU cores for feature extraction (-1 = all)")
    a = ap.parse_args()
    files = {k: Path(a.splits) / f"ham10000_{k}.csv" for k in ("train", "val", "test")}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        sys.exit("Split files not found:\n  " + "\n  ".join(missing) +
                 "\nRun first:\n  python scripts/download_data.py ham10000\n  python scripts/audit_datasets.py ham10000")
    d = {k: pd.read_csv(p) for k, p in files.items()}
    if a.limit:
        d = {k: v.sample(min(len(v), a.limit if k == "train" else max(a.limit // 3, 20)), random_state=SEED) for k, v in d.items()}
    res = svm.train(d["train"], d["val"], d["test"] if a.evaluate_test else None, cache_dir=None if a.limit else OUTPUTS / "cache",
                    smoke=bool(a.limit), jobs=a.jobs if len(d["train"]) > 200 else 1)
    print({k: res[k] for k in ("smoke_test", "n_train", "best_params")})
    for name in ("val", "test"):
        if name in res:
            m = res[name]
            print(f"\n{name}: macro-F1 = {m['macro_f1']:.4f}  balanced accuracy = {m['balanced_accuracy']:.4f}")
            for c, v in m["per_class"].items():
                print(f"  {c:6s} precision={v['precision']:.3f} recall={v['recall']:.3f} support={v['support']}")
    print("\nmodel:", MODELS / svm.MODEL_FILE, "\nreport:", OUTPUTS / "reports" / "svm_metrics.json")


if __name__ == "__main__":
    main()
