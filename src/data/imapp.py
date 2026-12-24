"""IMA++ (multi-annotator segmentation): mask indexing, image linking, audit, consensus masks, splits.

The exact file layout/columns of the Zenodo release could not be inspected in the build environment, so this module does
NOT hard-code them. Masks are linked by the ISIC id (ISIC_#######) found in the file name; the annotator is the remaining
part of the name (or the parent folder). If your copy differs, `audit()` reports exactly what could not be linked.
"""
from __future__ import annotations
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config.settings import SEED
from src.data.integrity import read_ok

ISIC_RE = re.compile(r"ISIC_\d{7}")
EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def index_masks(mask_root: Path) -> pd.DataFrame:
    rows = []
    for p in Path(mask_root).rglob("*"):
        if p.suffix.lower() in EXT and (m := ISIC_RE.search(p.name)):
            rest = p.stem.replace(m.group(0), "").strip("_- ") or p.parent.name
            rows.append({"isic_id": m.group(0), "mask_path": str(p), "annotator": rest})
    return pd.DataFrame(rows, columns=["isic_id", "mask_path", "annotator"])


def index_images(img_root: Path) -> dict[str, Path]:
    return {m.group(0): p for p in Path(img_root).rglob("*") if p.suffix.lower() in EXT and (m := ISIC_RE.search(p.stem)) and "mask" not in str(p).lower()}


def audit(mask_root: Path, img_root: Path, out_dir: Path) -> dict:
    import json
    out_dir.mkdir(parents=True, exist_ok=True)
    masks = index_masks(mask_root)
    imgs = index_images(img_root)
    problems = {"unreadable_masks": [], "empty_masks": [], "size_mismatch": [], "masks_without_image": []}
    rows = []
    for r in masks.itertuples():
        ok, shape = read_ok(Path(r.mask_path))
        if not ok:
            problems["unreadable_masks"].append(r.mask_path); continue
        m = cv2.imread(r.mask_path, cv2.IMREAD_GRAYSCALE)
        if (m > 127).sum() == 0:
            problems["empty_masks"].append(r.mask_path)
        if r.isic_id not in imgs:
            problems["masks_without_image"].append(r.mask_path)
        else:
            ih = cv2.imread(str(imgs[r.isic_id]), cv2.IMREAD_UNCHANGED).shape[:2]
            if ih != m.shape[:2]:
                problems["size_mismatch"].append({"mask": r.mask_path, "mask_hw": list(m.shape[:2]), "image_hw": list(ih)})
        rows.append({**r._asdict(), "mask_hw": m.shape[:2], "foreground_frac": float((m > 127).mean())})
    per_img = masks.groupby("isic_id").size()
    stats = {"masks": len(masks), "unique_images_with_masks": int(per_img.size), "images_available": len(imgs),
             "images_without_masks": len(set(imgs) - set(masks["isic_id"])),
             "annotations_per_image": per_img.value_counts().sort_index().to_dict(),
             **{k: len(v) for k, v in problems.items()}}
    pd.DataFrame(rows).to_csv(out_dir / "imapp_audit_masks.csv", index=False)
    (out_dir / "imapp_audit.json").write_text(json.dumps({"stats": stats, "problems": problems}, indent=2, default=str), encoding="utf-8")
    return stats


def consensus_mask(mask_paths: list[str], hw: tuple[int, int] | None = None, thr: float = 0.5) -> np.ndarray:
    """Pixel-wise majority vote of binary masks (resized with nearest-neighbour to `hw` or the first mask's size)."""
    ms = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in mask_paths]
    ms = [m for m in ms if m is not None]
    if not ms:
        raise ValueError("no readable masks")
    hw = hw or ms[0].shape[:2]
    stack = np.stack([(cv2.resize(m, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST) > 127) for m in ms]).astype(np.float32)
    return ((stack.mean(0) >= thr) * 255).astype(np.uint8)


def build_consensus(masks: pd.DataFrame, imgs: dict[str, Path], out_dir: Path) -> pd.DataFrame:
    """Write consensus masks (per-annotator masks stay untouched) and return the training table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for iid, g in masks.groupby("isic_id"):
        if iid not in imgs:
            continue
        hw = cv2.imread(str(imgs[iid]), cv2.IMREAD_UNCHANGED).shape[:2]
        c = consensus_mask(g["mask_path"].tolist(), hw)
        cp = out_dir / f"{iid}.png"
        cv2.imwrite(str(cp), c)
        rows.append({"isic_id": iid, "image_path": str(imgs[iid]), "consensus_path": str(cp), "n_annotators": len(g),
                     "annotator_paths": "|".join(g["mask_path"])})
    return pd.DataFrame(rows)


def make_splits(table: pd.DataFrame, out_dir: Path, group_col: str | None = None, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """70/15/15 split grouped by patient/lesion id when a column is supplied, else by ISIC id (one image = one group)."""
    groups = table[group_col] if group_col else table["isic_id"]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    rest, te = next(gss.split(table, groups=groups))
    sub = table.iloc[rest]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=seed)
    tr, va = next(gss2.split(sub, groups=(sub[group_col] if group_col else sub["isic_id"])))
    out = {"train": sub.iloc[tr], "val": sub.iloc[va], "test": table.iloc[te]}
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, d in out.items():
        d.assign(split=k).to_csv(out_dir / f"imapp_{k}.csv", index=False)
    return out
