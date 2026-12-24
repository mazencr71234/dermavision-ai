#!/usr/bin/env python
"""Train EfficientNetB0 (transfer learning, then fine-tuning).
  python scripts/train_efficientnet.py                       # full run (use a GPU, see docs/COLAB_TRAINING.md)
  python scripts/train_efficientnet.py --limit 64 --epochs-head 1 --epochs-ft 1 --no-pretrained   # local smoke test
Test data is only evaluated after the best epoch is chosen on VAL, and only with --evaluate-test."""
import argparse, logging, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import DATA, SEED  # noqa: E402
from src.classification import efficientnet  # noqa: E402


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(DATA / "metadata/splits")); ap.add_argument("--limit", type=int)
    ap.add_argument("--epochs-head", type=int, default=3); ap.add_argument("--epochs-ft", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--workers", type=int, default=0 if sys.platform == "win32" else 2)
    ap.add_argument("--no-pretrained", action="store_true"); ap.add_argument("--weights-file")
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--weighted-sampler", action="store_true"); ap.add_argument("--evaluate-test", action="store_true")
    a = ap.parse_args()
    d = {k: pd.read_csv(Path(a.splits) / f"ham10000_{k}.csv") for k in ("train", "val", "test")}
    if a.limit:
        d = {k: v.sample(min(len(v), a.limit if k == "train" else max(a.limit // 2, 16)), random_state=SEED) for k, v in d.items()}
    r = efficientnet.train(d["train"], d["val"], d["test"] if a.evaluate_test else None, epochs_head=a.epochs_head, epochs_ft=a.epochs_ft, batch=a.batch,
                           pretrained=not a.no_pretrained, weights_file=a.weights_file, workers=a.workers, smoke=bool(a.limit), sampler=a.weighted_sampler, resume=a.resume)
    print("smoke_test:", r["smoke_test"], "val macro-F1:", round(r["val"]["macro_f1"], 4))


if __name__ == "__main__":
    main()
