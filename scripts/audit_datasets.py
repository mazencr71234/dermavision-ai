#!/usr/bin/env python
"""Audit HAM10000 / IMA++ and create reproducible split files.

  python scripts/audit_datasets.py ham10000 [--root <HAM10000 folder>]
  python scripts/audit_datasets.py imapp --masks data/raw/imapp --images data/raw/isic_images [--group-col lesion_id --metadata path.csv]
"""
import argparse, json, shutil, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import DATA, OUTPUTS, RAW, SEED  # noqa: E402
from src.data import imapp  # noqa: E402

REP = OUTPUTS / "reports" / "dataset"
SPL = DATA / "metadata" / "splits"


def run_ham(a):
    from src.data.catalog import Catalog, db_path
    root = Path(a.root)
    db, backup = db_path(), db_path().with_name("derma.db.bak")
    if db.exists() and not backup.exists():
        shutil.copy2(db, backup)                       # one-time safety copy; only HAM10000 rows are changed
    cat = Catalog()
    try:
        r = cat.load_ham(root, SEED, SPL, REP)         # audit + grouped splits + leakage check + catalog rows
    finally:
        cat.close()
    stats, leak = r["stats"], r["leakage"]
    (REP / "leakage_check.json").write_text(json.dumps(leak, indent=2), encoding="utf-8")
    print(json.dumps({"stats": {k: stats[k] for k in ("n_metadata", "class_counts")}, "splits": r["split_sizes"], "leakage": leak}, indent=2))
    for p in stats["problems"]:
        print(f"PROBLEM: {p['check']} = {p['value']}")
    if not leak["leakage_free"]:
        raise SystemExit("LEAKAGE DETECTED – see leakage_check.json")


def run_imapp_official(a):
    from src.data.catalog import Catalog
    cat = Catalog(); r = cat.load_imapp(Path(a.meta), a.consensus)
    if a.images or a.masks:
        r["files"] = cat.refresh_imapp_files(Path(a.images) if a.images else None, Path(a.masks) if a.masks else None, Path(a.meta))
    (REP).mkdir(parents=True, exist_ok=True)
    (REP / "imapp_official_audit.json").write_text(json.dumps(r, indent=2, default=str), encoding="utf-8"); cat.close()
    print(json.dumps({"audit": r["audit"], "leakage": r["leakage"], "splits": r["split_sizes"]}, indent=1, default=str)[:2500])
    if not r["leakage"]["leakage_free"]:
        raise SystemExit("LEAKAGE DETECTED")


def run_imapp(a):
    stats = imapp.audit(Path(a.masks), Path(a.images), REP)
    masks, imgs = imapp.index_masks(Path(a.masks)), imapp.index_images(Path(a.images))
    table = imapp.build_consensus(masks, imgs, DATA / "masks" / "consensus")
    gcol = None
    if a.group_col and a.metadata:
        md = pd.read_csv(a.metadata)
        key = next((c for c in md.columns if "isic" in c.lower()), None)
        if key is not None and a.group_col in md.columns:
            md["isic_id"] = md[key].astype(str).str.extract(r"(ISIC_\d{7})")[0]
            table = table.merge(md[["isic_id", a.group_col]].drop_duplicates("isic_id"), on="isic_id", how="left")
            table[a.group_col] = table[a.group_col].fillna(table["isic_id"]); gcol = a.group_col
    sp = imapp.make_splits(table, SPL, gcol, SEED)
    for x, y in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(sp[x]["isic_id"]) & set(sp[y]["isic_id"]), "image overlap between splits"
    print(json.dumps(stats, indent=2, default=str), {k: len(v) for k, v in sp.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); s = ap.add_subparsers(dest="c", required=True)
    h = s.add_parser("ham10000"); h.add_argument("--root", default=str(RAW / "ham10000")); h.set_defaults(f=run_ham)
    i = s.add_parser("imapp"); i.add_argument("--masks", default=str(RAW / "imapp")); i.add_argument("--images", default=str(RAW / "isic_images"))
    i.add_argument("--group-col"); i.add_argument("--metadata"); i.set_defaults(f=run_imapp)
    o = s.add_parser("imapp-official"); o.add_argument("--meta", default=str(DATA / "metadata/imapp")); o.add_argument("--consensus", choices=["MV", "ST"], default="MV")
    o.add_argument("--images"); o.add_argument("--masks"); o.set_defaults(f=run_imapp_official)
    a = ap.parse_args(); a.f(a)
