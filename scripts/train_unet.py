#!/usr/bin/env python
"""Train U-Net on IMA++ consensus masks (see scripts/audit_datasets.py imapp, which writes the split CSVs).
  python scripts/train_unet.py [--limit 32 --epochs 2 --base 8]   # --limit = smoke test"""
import argparse, logging, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import DATA, RAW, SEED  # noqa: E402
from src.segmentation import unet  # noqa: E402


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(DATA / "metadata/splits")); ap.add_argument("--limit", type=int)
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size", type=int, default=256); ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0 if sys.platform == "win32" else 2); ap.add_argument("--evaluate-test", action="store_true")
    ap.add_argument("--images", default=str(RAW / "isic_images")); ap.add_argument("--masks", default=str(RAW / "imapp/segs"))
    a = ap.parse_args()
    d = {k: pd.read_csv(Path(a.splits) / f"imapp_{k}.csv") for k in ("train", "val", "test")}
    if "image_path" not in d["train"].columns:        # official metadata-level splits: attach real file paths, keep only rows whose files exist
        from src.data import imapp_official as io
        for k in d:
            d[k], st = io.resolve_paths(d[k], Path(a.images), Path(a.masks)); print(f"{k}: {st}")
        if not len(d["train"]) or not len(d["val"]):
            sys.exit("No usable image+mask pairs on disk. Download first: python scripts/download_data.py imapp ; python scripts/download_data.py isic")
    if a.limit:
        d = {k: v.sample(min(len(v), a.limit if k == "train" else max(a.limit // 2, 4)), random_state=SEED) for k, v in d.items()}
    r = unet.train(d["train"], d["val"], d["test"] if a.evaluate_test else None, epochs=a.epochs, batch=a.batch, size=a.size, base=a.base, workers=a.workers, smoke=bool(a.limit))
    print("smoke_test:", r["smoke_test"], "val Dice vs consensus:", round(r["val"]["vs_consensus"]["dice"], 4))


if __name__ == "__main__":
    main()
