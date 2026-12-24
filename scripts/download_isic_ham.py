#!/usr/bin/env python
"""HAM10000 training set from the official ISIC Challenge 2018 (Task 3) files, listed at
https://challenge.isic-archive.com/data/ (CC BY-NC 4.0). Resumable; stops unless everything verifies.
  python scripts/download_isic_ham.py [--check-only] [--pin <file with SHA-256 of an earlier run>]"""
import argparse, hashlib, io, json, sys, zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from config.settings import DATA, HAM_CLASSES, RAW  # noqa: E402
from download_data import UA, extract_images, stream  # noqa: E402
from src.data.ham import index_images  # noqa: E402
from src.data.integrity import read_ok  # noqa: E402

BASE = "https://isic-archive.s3.amazonaws.com/challenges/2018"
FILES = {k: f"ISIC2018_Task3_Training_{v}" for k, v in
         {"images": "Input.zip", "labels": "GroundTruth.zip", "lesions": "LesionGroupings.csv"}.items()}
# Published HAM10000 figures (Tschandl et al. 2018): the download must reproduce them exactly.
EXPECTED = {"nv": 6705, "mel": 1113, "bkl": 1099, "bcc": 514, "akiec": 327, "vasc": 142, "df": 115}
EXPECTED_LESIONS = 7470
ID_LIST = ROOT / "data/metadata/ham10000/official_image_ids.txt"


def check_access() -> None:
    for name in FILES.values():
        r = requests.head(f"{BASE}/{name}", headers=UA, timeout=60)
        print(f"HTTP {r.status_code}  {int(r.headers.get('content-length', 0)) / 1e6:9.1f} MB  {name}", flush=True)
        if r.status_code != 200:
            raise SystemExit(f"ACCESS REFUSED by the official ISIC storage: HTTP {r.status_code} {r.headers.get('server', '')}")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_metadata(labels_zip: Path, lesions_csv: Path) -> pd.DataFrame:
    with zipfile.ZipFile(labels_zip) as z:
        member = next(n for n in z.namelist() if n.lower().endswith("groundtruth.csv"))
        gt = pd.read_csv(io.BytesIO(z.read(member)))
    gt.columns = [c.strip().lower() for c in gt.columns]
    les = pd.read_csv(lesions_csv)
    les.columns = [c.strip().lower() for c in les.columns]
    onehot = gt[HAM_CLASSES]
    if not (onehot.sum(axis=1) == 1).all():
        raise SystemExit("Ground truth is not exactly one class per image")
    gt["dx"] = onehot.idxmax(axis=1)
    m = gt[["image", "dx"]].merge(les, on="image", how="left", validate="one_to_one")
    return m.rename(columns={"image": "image_id", "diagnosis_confirm_type": "dx_type"})


def verify(meta: pd.DataFrame, images: dict, official_ids: set) -> list:
    problems = []
    ids = set(meta["image_id"])
    if ids != official_ids or len(meta) != len(official_ids):
        problems.append(f"image ids differ from the project's HAM10000 list (missing {len(official_ids - ids)}, extra {len(ids - official_ids)})")
    counts = meta["dx"].value_counts().to_dict()
    if counts != EXPECTED:
        problems.append(f"class counts differ from the publication: {counts}")
    if meta["lesion_id"].isna().any() or meta["lesion_id"].nunique() != EXPECTED_LESIONS:
        problems.append(f"lesion ids: {meta['lesion_id'].nunique()} unique, expected {EXPECTED_LESIONS}")
    if set(images) != ids:
        problems.append(f"image files: {len(ids - set(images))} missing, {len(set(images) - ids)} unexpected")
    bad = [i for i in sorted(ids & set(images)) if not read_ok(images[i])[0]]
    if bad:
        problems.append(f"{len(bad)} unreadable images, e.g. {bad[:3]}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true"); ap.add_argument("--pin")
    a = ap.parse_args()
    check_access()
    if a.check_only:
        return
    out = RAW / "ham10000"
    paths = {k: stream(f"{BASE}/{n}", out / n) for k, n in FILES.items()}
    hashes = {p.name: sha256(p) for p in paths.values()}
    if a.pin and Path(a.pin).exists() and json.loads(Path(a.pin).read_text()) != hashes:
        raise SystemExit("The downloaded files differ from the earlier verified run; not continuing.")
    extract_images(paths["images"], out / "images")
    meta = build_metadata(paths["labels"], paths["lesions"])
    print("checking every image ...", flush=True)
    problems = verify(meta, index_images(out / "images"), set(ID_LIST.read_text().split()))
    if problems:
        raise SystemExit("VERIFICATION FAILED:\n  " + "\n  ".join(problems))
    meta.to_csv(out / "HAM10000_metadata.csv", index=False)
    if a.pin:
        Path(a.pin).parent.mkdir(parents=True, exist_ok=True)
        Path(a.pin).write_text(json.dumps(hashes, indent=2))
    (DATA / "metadata").mkdir(parents=True, exist_ok=True)
    (DATA / "metadata/ham10000_manifest.json").write_text(json.dumps({"source": BASE, "sha256": hashes, "images": len(meta)}, indent=2))
    print(f"VERIFIED: {len(meta)} images, {meta['lesion_id'].nunique()} lesions, classes {meta['dx'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
