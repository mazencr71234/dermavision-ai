"""TEST-ONLY generators for tiny fake datasets with the same *layout* as HAM10000 / IMA++.
Images are synthetic blobs: they exist to exercise code paths and must never be presented as medical data or results."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def blob(seed: int, size=(120, 160), cls: int = 0):
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.full((h, w, 3), (205, 165, 145), np.uint8)
    col = (90 + 18 * cls, 55, 45 + 10 * cls)
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2 + int(rng.integers(-10, 10)), h // 2), (int(rng.integers(25, 45)), int(rng.integers(20, 35))), int(rng.integers(0, 90)), 0, 360, 255, -1)
    img[m > 0] = col
    img = np.clip(img.astype(int) + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
    return img, m


def make_ham(root: Path, n_lesions=70, per_lesion=(1, 2, 3), seed=0) -> Path:
    rng = np.random.default_rng(seed)
    (root / "HAM10000_images_part_1").mkdir(parents=True, exist_ok=True)
    rows, k = [], 0
    for L in range(n_lesions):
        c = int(rng.choice(7, p=[.07, .1, .15, .05, .13, .45, .05]))
        for _ in range(int(rng.choice(per_lesion))):
            iid = f"ISIC_{k:07d}"; k += 1
            img, _ = blob(k, cls=c)
            cv2.imwrite(str(root / "HAM10000_images_part_1" / f"{iid}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            rows.append({"lesion_id": f"HAM_{L:07d}", "image_id": iid, "dx": CLASSES[c], "dx_type": "histo", "age": 50, "sex": "male", "localization": "back"})
    pd.DataFrame(rows).to_csv(root / "HAM10000_metadata.csv", index=False)
    return root


def make_imapp(mask_root: Path, img_root: Path, n=24, annotators=(1, 2, 3), seed=1):
    mask_root.mkdir(parents=True, exist_ok=True); img_root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        iid = f"ISIC_{5000000 + i}"
        img, m = blob(i + 100, size=(96, 128))
        cv2.imwrite(str(img_root / f"{iid}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        for a in annotators[: 1 + i % len(annotators)]:
            mm = cv2.dilate(m, np.ones((1 + 2 * (a % 2), 1 + 2 * (a % 2)), np.uint8)) if a > 1 else m
            cv2.imwrite(str(mask_root / f"{iid}_annotator{a}.png"), mm)
