"""HAM10000: indexing, audit, group-stratified splitting and leakage checks."""
from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config.settings import HAM_CLASSES, SEED
from src.data.integrity import dhash, md5, read_ok

log = logging.getLogger(__name__)
IMG_EXT = {".jpg", ".jpeg", ".png"}


def index_images(root: Path) -> dict[str, Path]:
    """Map image_id (file stem) -> path, searching recursively (HAM10000 ships as part_1/part_2)."""
    return {p.stem: p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT and "mask" not in p.stem.lower()}


def read_table(path: Path) -> pd.DataFrame:
    """Read a comma- or tab-separated table (the delimiter is taken from the header line)."""
    with open(path, encoding="utf-8-sig") as f:
        head = f.readline()
    return pd.read_csv(path, sep="\t" if "\t" in head else ",", encoding="utf-8-sig")


def load_metadata(root: Path) -> pd.DataFrame:
    root = Path(root)
    cands = sorted(root.rglob("HAM10000_metadata*.csv")) or sorted(root.rglob("*metadata*.csv"))
    # Harvard Dataverse serves the table as HAM10000_metadata(.tab); browsers may also drop the extension.
    cands = cands or sorted(p for p in root.rglob("HAM10000_metadata*") if p.is_file() and p.suffix.lower() in {"", ".tab", ".tsv"})
    if not cands:
        raise FileNotFoundError(f"No HAM10000 metadata (HAM10000_metadata.csv / .tab) under {root}")
    df = read_table(cands[0])
    missing = {"image_id", "dx", "lesion_id"} - set(df.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns {missing}; has {list(df.columns)}")
    return df


def audit(root: Path, out_dir: Path, hash_images: bool = True, official_ids_file: Path | None = None) -> dict:
    """Run the report's §7 checks. Writes dataset_audit_report.csv + per-image table + stats.json + chart."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_metadata(root)
    imgs = index_images(root)
    rows = []
    meta["path"] = meta["image_id"].map(lambda i: str(imgs[i]) if i in imgs else None)
    meta["file_found"] = meta["path"].notna()
    ok, hw, h1, h2 = [], [], [], []
    for p in meta["path"]:
        if not isinstance(p, str):
            ok.append(False); hw.append(None); h1.append(None); h2.append(None); continue
        good, shape = read_ok(Path(p))
        ok.append(good); hw.append(shape)
        h1.append(md5(Path(p)) if hash_images and good else None)
        h2.append(dhash(Path(p)) if hash_images and good else None)
    meta["readable"], meta["hw"], meta["md5"], meta["dhash"] = ok, hw, h1, h2
    meta["height"] = [s[0] if s else None for s in hw]
    meta["width"] = [s[1] if s else None for s in hw]

    n_meta = len(meta)
    extra_files = sorted(set(imgs) - set(meta["image_id"]))
    unknown_labels = sorted(set(meta["dx"].dropna()) - set(HAM_CLASSES))
    dup_exact = meta[meta["md5"].notna() & meta.duplicated("md5", keep=False)]
    dup_near = meta[meta["dhash"].notna() & meta.duplicated("dhash", keep=False)]
    lesion_counts = meta.groupby("lesion_id").size()
    cls = meta["dx"].value_counts().reindex(HAM_CLASSES).fillna(0).astype(int)

    def add(check, value, status, note=""):
        rows.append({"check": check, "value": value, "status": status, "note": note})

    add("metadata_rows", n_meta, "info", "published size is ~10,015")
    import config.settings as _S
    off = Path(official_ids_file) if official_ids_file else _S.DATA / "metadata" / "ham10000" / "official_image_ids.txt"
    if off.exists():
        ids = set(off.read_text().split()); have = set(meta["image_id"])
        add("official_ids_total", len(ids), "info", f"from {off.name} (IMA++ repository list of HAM10000 ids)")
        add("official_ids_missing_from_metadata", len(ids - have), "ok" if not ids - have else "problem")
        add("metadata_ids_not_in_official_list", len(have - ids), "ok" if not have - ids else "warning")
        add("official_ids_without_image_file", len(ids - set(imgs)), "ok" if not ids - set(imgs) else "problem")
    add("image_files_found", int(meta["file_found"].sum()), "ok" if meta["file_found"].all() else "problem")
    add("missing_image_files", int((~meta["file_found"]).sum()), "ok" if meta["file_found"].all() else "problem")
    add("unreadable_images", int((meta["file_found"] & ~meta["readable"]).sum()), "ok" if not (meta["file_found"] & ~meta["readable"]).any() else "problem")
    add("image_files_without_metadata", len(extra_files), "ok" if not extra_files else "warning")
    for c in ["image_id", "dx", "lesion_id"]:
        add(f"missing_{c}", int(meta[c].isna().sum()), "ok" if meta[c].isna().sum() == 0 else "problem")
    add("unknown_labels", ",".join(unknown_labels) or "none", "ok" if not unknown_labels else "problem")
    add("exact_duplicate_images", len(dup_exact), "ok" if dup_exact.empty else "warning")
    add("near_duplicate_images_dhash", len(dup_near), "ok" if dup_near.empty else "warning", "dhash collisions need visual review")
    add("lesions_with_multiple_images", int((lesion_counts > 1).sum()), "info", "requires lesion-level splitting")
    add("images_per_lesion_max", int(lesion_counts.max()), "info")
    add("image_sizes_distinct", int(meta[["height", "width"]].drop_duplicates().shape[0]), "info")
    for c, n in cls.items():
        add(f"class_count_{c}", int(n), "info")
    imb = cls.max() / max(cls[cls > 0].min(), 1) if (cls > 0).any() else float("nan")
    add("imbalance_ratio_max_over_min", round(float(imb), 2), "info", "handled with class weights / weighted sampling, never by duplicating data across splits")

    pd.DataFrame(rows).to_csv(out_dir / "dataset_audit_report.csv", index=False)
    meta.drop(columns=["hw"]).to_csv(out_dir / "ham10000_audit_images.csv", index=False)
    stats = {"n_metadata": n_meta, "class_counts": cls.to_dict(), "sex": meta.get("sex", pd.Series(dtype=str)).value_counts().to_dict(),
             "age_mean": float(meta["age"].mean()) if "age" in meta else None,
             "problems": [r for r in rows if r["status"] == "problem"], "warnings": [r for r in rows if r["status"] == "warning"]}
    (out_dir / "dataset_statistics.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(cls.index, cls.values, color="#2D7775"); ax.set_title("HAM10000 class distribution"); ax.set_ylabel("images")
    for i, v in enumerate(cls.values):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / "class_distribution.png", dpi=130); plt.close(fig)
    md = ["# HAM10000 Data Quality Report", ""] + [f"- **{r['check']}**: {r['value']} ({r['status']}) {r['note']}" for r in rows]
    (out_dir / "data_quality_report.md").write_text("\n".join(md), encoding="utf-8")
    return stats


def merged_groups(meta: pd.DataFrame) -> np.ndarray:
    """Group ids = connected components of {same lesion_id} U {identical md5} U {identical dhash}.
    Exact/near-duplicate images therefore always end up in the same split."""
    parent = list(range(len(meta)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    for col in ("lesion_id", "md5", "dhash"):
        if col not in meta:
            continue
        first: dict = {}
        for i, v in enumerate(meta[col].tolist()):
            if isinstance(v, float) and np.isnan(v):
                continue
            if v in first:
                parent[find(i)] = find(first[v])
            else:
                first[v] = i
    return np.array([find(i) for i in range(len(meta))])


def make_splits(meta: pd.DataFrame, out_dir: Path, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """~70/15/15 split, stratified by dx, grouped by lesion_id. Deterministic for a given seed."""
    meta = meta.dropna(subset=["image_id", "dx", "lesion_id"]).reset_index(drop=True)
    y, g = meta["dx"].values, merged_groups(meta)
    idx = np.arange(len(meta))
    folds = list(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed).split(idx, y, g))
    test_idx = folds[0][1]
    rest = np.setdiff1d(idx, test_idx)
    f2 = list(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed).split(rest, y[rest], g[rest]))
    val_idx = rest[f2[0][1]]
    train_idx = np.setdiff1d(rest, val_idx)
    out = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ii in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        d = meta.iloc[np.sort(ii)][["image_id", "lesion_id", "dx"] + [c for c in ("path", "md5", "dhash") if c in meta]].copy()
        d["split"] = name
        d.to_csv(out_dir / f"ham10000_{name}.csv", index=False)
        out[name] = d
    return out


def check_leakage(splits: dict[str, pd.DataFrame], audit_images: pd.DataFrame | None = None) -> dict:
    """Return counts of overlaps between splits. All must be zero."""
    names = list(splits)
    rep = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rep[f"lesion_overlap_{a}_{b}"] = len(set(splits[a]["lesion_id"]) & set(splits[b]["lesion_id"]))
            rep[f"image_overlap_{a}_{b}"] = len(set(splits[a]["image_id"]) & set(splits[b]["image_id"]))
            if audit_images is not None and "md5" in audit_images:
                m = audit_images.set_index("image_id")
                ha = set(m.loc[m.index.intersection(splits[a]["image_id"]), "md5"].dropna())
                hb = set(m.loc[m.index.intersection(splits[b]["image_id"]), "md5"].dropna())
                rep[f"md5_overlap_{a}_{b}"] = len(ha & hb)
                da = set(m.loc[m.index.intersection(splits[a]["image_id"]), "dhash"].dropna())
                db = set(m.loc[m.index.intersection(splits[b]["image_id"]), "dhash"].dropna())
                rep[f"dhash_overlap_{a}_{b}"] = len(da & db)
    rep["leakage_free"] = all(v == 0 for k, v in rep.items())
    return rep
