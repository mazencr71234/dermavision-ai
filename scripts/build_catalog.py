#!/usr/bin/env python
"""Build/refresh the SQLite catalog (<data>/derma.db) and export the reproducible split CSVs.
  python scripts/build_catalog.py                                  # IMA++ from the official metadata already in data/metadata/imapp
  python scripts/build_catalog.py --ham-root data/raw/ham10000     # also audits + splits the REAL HAM10000 download
  python scripts/build_catalog.py --images data/raw/isic_images --masks data/raw/imapp/segs   # scans real files, verifies every mask md5"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config.settings as S  # noqa: E402
from src.data.catalog import Catalog  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--meta", default=str(S.DATA / "metadata" / "imapp")); ap.add_argument("--consensus", choices=["MV", "ST"], default="MV")
ap.add_argument("--ham-root"); ap.add_argument("--images"); ap.add_argument("--masks"); ap.add_argument("--no-md5", action="store_true")
a = ap.parse_args()
cat = Catalog()
r = cat.load_imapp(Path(a.meta), a.consensus)
print("IMA++ metadata loaded:", json.dumps({"split_sizes": r["split_sizes"], "excluded_images": r["excluded"], "leakage_free": r["leakage"]["leakage_free"], "matches_published_counts": r["audit"]["matches_published_counts"]}))
if a.images or a.masks:
    rep = cat.refresh_imapp_files(Path(a.images) if a.images else None, Path(a.masks) if a.masks else None, Path(a.meta), not a.no_md5)
    print("IMA++ files:", {k: v for k, v in rep.items() if k.endswith(("found", "expected", "_ok", "_count"))})
if a.ham_root:
    h = cat.load_ham(Path(a.ham_root)); print("HAM10000:", json.dumps({"splits": h["split_sizes"], "leakage_free": h["leakage"]["leakage_free"]}))
print(json.dumps({k: v for k, v in cat.summary().items() if k != "_provenance"}, indent=1)[:1800]); cat.close()
