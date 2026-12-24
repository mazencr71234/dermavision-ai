"""IMA++ built on the OFFICIAL metadata schema (data/metadata/imapp/*, fetched by scripts/fetch_official_metadata.py).

Facts used here come from the authors' README and CSVs: seg_metadata.csv(ISIC_id,img_filename,seg_filename,annotator,tool,skill_level,mskObjectID,mask_md5);
annotator codes A00-A15 are human annotators; `ST` (STAPLE) and `MV` (majority vote) are OFFICIAL consensus masks that exist only for images with
>=2 human annotations; img_metadata.csv carries a licence per image plus partial patient_id / lesion_id. Masks come from Zenodo (segs.zip),
original images from the ISIC Archive. Nothing here needs the images/masks to compute metadata-level audit and splits."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config.settings import SEED

HIGH_SEVERITY = {"Empty mask", "Mask covers entire image"}   # from the authors' own QA (mask_qa.py)
CONSENSUS = {"ST", "MV"}


def load(meta_dir: Path) -> dict:
    d = Path(meta_dir)
    need = ["IMAplusplus_seg_metadata.csv", "IMAplusplus_img_metadata.csv", "IMAplusplus_seg_metadata_qa_results.csv"]
    miss = [n for n in need if not (d / n).exists()]
    if miss:
        raise FileNotFoundError(f"{miss} missing in {d}. Run: python scripts/fetch_official_metadata.py")
    out = {"seg": pd.read_csv(d / need[0]), "img": pd.read_csv(d / need[1]), "qa": pd.read_csv(d / need[2])}
    for k, n in [("multi", "IMAplusplus_multiannotator_subset_seg_metadata.csv")]:
        out[k] = pd.read_csv(d / n) if (d / n).exists() else None
    out["ham_ids"] = set((d.parent / "ham10000" / "official_image_ids.txt").read_text().split()) if (d.parent / "ham10000" / "official_image_ids.txt").exists() else set()
    return out


def masks_table(seg: pd.DataFrame, qa: pd.DataFrame) -> pd.DataFrame:
    m = seg.rename(columns={"ISIC_id": "isic_id", "skill_level": "skill"}).copy()
    m["kind"] = np.where(m["annotator"].isin(CONSENSUS), m["annotator"], "human")
    q = qa.rename(columns={"mask": "seg_filename", "issue": "qa_issue", "severity": "qa_severity"})[["seg_filename", "qa_issue", "qa_severity"]]
    q = q.sort_values("qa_severity").drop_duplicates("seg_filename")      # one row per mask (high < low alphabetically: keep the 'high' one first)
    m = m.merge(q, on="seg_filename", how="left")
    m["usable"] = ~m["qa_issue"].isin(HIGH_SEVERITY)
    return m


def image_table(img: pd.DataFrame, masks: pd.DataFrame) -> pd.DataFrame:
    t = img.rename(columns={"isic_id": "isic_id"}).copy()
    h = masks[(masks.kind == "human") & masks.usable]
    agg = h.groupby("isic_id").agg(n_human=("seg_filename", "size"), annotators=("annotator", lambda s: "|".join(sorted(s))),
                                   human_masks=("seg_filename", lambda s: "|".join(sorted(s))))
    t = t.merge(agg, left_on="isic_id", right_index=True, how="left")
    t["n_human"] = t["n_human"].fillna(0).astype(int)
    for k in CONSENSUS:
        ok = masks[(masks.kind == k) & masks.usable].set_index("isic_id")["seg_filename"]
        t[f"{k.lower()}_mask"] = t["isic_id"].map(ok)
    return t


def group_ids(df: pd.DataFrame, cols=("patient_id", "lesion_id")) -> np.ndarray:
    """Union-find over shared patient/lesion ids; images without any id are their own group (limitation: unknown relations cannot be merged)."""
    parent = list(range(len(df)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for c in cols:
        first = {}
        for i, v in enumerate(df[c].tolist()):
            if isinstance(v, float) and np.isnan(v):
                continue
            if v in first: parent[find(i)] = find(first[v])
            else: first[v] = i
    return np.array([find(i) for i in range(len(df))])


def training_table(imgs: pd.DataFrame, consensus: str = "MV") -> pd.DataFrame:
    """One row per image with the segmentation TARGET: official consensus (MV/ST) for multi-annotator images, the single usable human mask otherwise."""
    assert consensus in CONSENSUS
    t = imgs.copy(); cmask = t[f"{consensus.lower()}_mask"]
    use_c = cmask.notna() & (t.n_human >= 2)
    t["target_kind"] = np.where(use_c, consensus, np.where(t.n_human >= 1, "single", "none"))
    first_human = t["human_masks"].fillna("").str.split("|").str[0]
    t["target_mask"] = np.where(use_c, cmask, np.where(t.n_human >= 1, first_human, None))
    t["excluded_reason"] = np.where(t.target_kind == "none", "no usable mask (empty / full-image only)", None)
    t["group_id"] = group_ids(t)
    return t


def make_splits(tt: pd.DataFrame, out_dir: Path, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """~70/15/15, grouped by patient/lesion (union-find), stratified by 'has multiple annotators' so every split can evaluate per-annotator."""
    ok = tt[tt.target_kind != "none"].reset_index(drop=True)
    y, g, idx = (ok.n_human >= 2).astype(int).values, ok.group_id.values, np.arange(len(ok))
    te = list(StratifiedGroupKFold(7, shuffle=True, random_state=seed).split(idx, y, g))[0][1]
    rest = np.setdiff1d(idx, te)
    va = rest[list(StratifiedGroupKFold(6, shuffle=True, random_state=seed).split(rest, y[rest], g[rest]))[0][1]]
    tr = np.setdiff1d(rest, va)
    cols = ["isic_id", "group_id", "target_kind", "target_mask", "n_human", "annotators", "human_masks", "patient_id", "lesion_id", "copyright_license", "pixels_x", "pixels_y"]
    out = {}; out_dir.mkdir(parents=True, exist_ok=True)
    for name, ii in [("train", tr), ("val", va), ("test", te)]:
        d = ok.iloc[np.sort(ii)][cols].copy(); d["split"] = name; d.to_csv(out_dir / f"imapp_{name}.csv", index=False); out[name] = d
    tt[tt.target_kind == "none"][["isic_id", "excluded_reason"]].to_csv(out_dir / "imapp_excluded.csv", index=False)
    return out


def leakage(splits: dict[str, pd.DataFrame]) -> dict:
    rep, names = {}, list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rep[f"image_overlap_{a}_{b}"] = len(set(splits[a].isic_id) & set(splits[b].isic_id))
            rep[f"group_overlap_{a}_{b}"] = len(set(splits[a].group_id) & set(splits[b].group_id))
    rep["leakage_free"] = all(v == 0 for v in rep.values()); return rep


def metadata_audit(m: dict) -> dict:
    """Facts computable from the official CSVs alone (no images, no masks)."""
    seg, img, ham = m["seg"], m["img"], m["ham_ids"]
    mk = masks_table(seg, m["qa"]); it = image_table(img, mk)
    human = mk[mk.kind == "human"]
    dup_across = mk[mk.duplicated("mask_md5", keep=False)].groupby("mask_md5").isic_id.nunique()
    published = {"images": 14967, "masks_total_zenodo": 22472, "human_masks": 17684, "multi_annotator_images": 2394}   # numbers stated in the authors' README
    a = {
     "images_in_img_metadata": int(img.isic_id.nunique()), "images_in_seg_metadata": int(seg.ISIC_id.nunique()),
     "ids_consistent_between_files": set(img.isic_id) == set(seg.ISIC_id), "mask_rows": int(len(seg)), "human_masks": int(len(human)),
     "consensus_ST": int((mk.kind == "ST").sum()), "consensus_MV": int((mk.kind == "MV").sum()),
     "images_with_multiple_human_annotations": int((it.n_human_all > 1).sum()) if "n_human_all" in it else int((human.groupby("isic_id").size() > 1).sum()),
     "annotations_per_image": {int(k): int(v) for k, v in human.groupby("isic_id").size().value_counts().sort_index().items()},
     "annotator_counts": {k: int(v) for k, v in human.annotator.value_counts().items()}, "tool_counts": {k: int(v) for k, v in human.tool.value_counts().items()},
     "skill_counts": {k: int(v) for k, v in human.skill.value_counts().items()},
     "duplicate_seg_filenames": int(seg.seg_filename.duplicated().sum()), "masks_with_identical_md5_across_different_images": int((dup_across > 1).sum()),
     "qa_issues": {f"{i} ({s})": int(n) for (i, s), n in m["qa"].groupby(["issue", "severity"]).size().items()},
     "masks_excluded_by_high_severity_qa": int((~mk.usable).sum()),
     "qa_entries_total": int(len(m["qa"])), "qa_entries_matching_released_masks": int(m["qa"]["mask"].isin(seg.seg_filename).sum()),
     "qa_entries_not_in_release": int((~m["qa"]["mask"].isin(seg.seg_filename)).sum()),   # e.g. the 59 'Empty mask' entries: masks the authors removed before release
     "licence_counts": {str(k): int(v) for k, v in img.copyright_license.value_counts(dropna=False).items()},
     "images_with_patient_id": int(img.patient_id.notna().sum()), "unique_patients": int(img.patient_id.nunique()),
     "images_with_lesion_id": int(img.lesion_id.notna().sum()), "unique_lesions": int(img.lesion_id.nunique()),
     "image_pixels_max": [int(img.pixels_x.max()), int(img.pixels_y.max())], "image_pixels_min": [int(img.pixels_x.min()), int(img.pixels_y.min())],
     "ham10000_official_ids": len(ham), "ham10000_ids_also_in_imapp": len(ham & set(img.isic_id)),
     "matches_published_counts": {"images": int(img.isic_id.nunique()) == published["images"], "masks_total": len(seg) == published["masks_total_zenodo"],
                                  "human_masks": len(human) == published["human_masks"], "multi_annotator_images": int((human.groupby("isic_id").size() > 1).sum()) == published["multi_annotator_images"]},
    }
    return a


def locate(root: Path | None, exts: set[str]) -> dict[str, Path]:
    if not root or not Path(root).exists():
        return {}
    return {p.name: p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in exts}


def file_audit(m: dict, images_dir: Path | None, masks_dir: Path | None, check_md5: bool = True) -> dict:
    """Compare what is on disk with the official metadata: presence, md5 of every mask (mask_md5), readability, and mask/image size agreement."""
    import cv2
    seg, img = m["seg"], m["img"]
    imgs = locate(images_dir, {".jpg", ".jpeg", ".png"}); msk = locate(masks_dir, {".png"})
    by_stem = {}
    for n, p in imgs.items(): by_stem[Path(n).stem.upper()] = p
    res = {"images_dir": str(images_dir), "masks_dir": str(masks_dir), "images_expected": len(img), "images_found": 0, "images_unreadable": [], "image_size_mismatch": [],
           "masks_expected": len(seg), "masks_found": 0, "masks_md5_ok": 0, "masks_md5_bad": [], "masks_unreadable": [], "mask_size_mismatch": []}
    dims = {}
    for r in img.itertuples():
        p = by_stem.get(r.isic_id.upper())
        if p is None: continue
        res["images_found"] += 1; a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if a is None: res["images_unreadable"].append(r.isic_id); continue
        dims[r.isic_id] = a.shape[:2]
        if (a.shape[1], a.shape[0]) != (int(r.pixels_x), int(r.pixels_y)): res["image_size_mismatch"].append(f"{r.isic_id}: file {a.shape[1]}x{a.shape[0]} vs metadata {int(r.pixels_x)}x{int(r.pixels_y)}")
    for r in seg.itertuples():
        p = msk.get(r.seg_filename)
        if p is None: continue
        res["masks_found"] += 1
        if check_md5:
            if hashlib.md5(p.read_bytes()).hexdigest() == r.mask_md5: res["masks_md5_ok"] += 1
            else: res["masks_md5_bad"].append(r.seg_filename)
        a = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if a is None: res["masks_unreadable"].append(r.seg_filename); continue
        if r.ISIC_id in dims and a.shape[:2] != dims[r.ISIC_id]: res["mask_size_mismatch"].append(r.seg_filename)
    for k in ("images_unreadable", "image_size_mismatch", "masks_md5_bad", "masks_unreadable", "mask_size_mismatch"):
        res[k + "_count"] = len(res[k]); res[k] = res[k][:50]
    return res


def resolve_paths(table: pd.DataFrame, images_dir: Path, masks_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Add image_path / consensus_path (= target mask) / annotator_paths columns used by the U-Net code; keep only rows whose files exist."""
    imgs = {Path(n).stem.upper(): p for n, p in locate(images_dir, {".jpg", ".jpeg", ".png"}).items()}; msk = locate(masks_dir, {".png"})
    t = table.copy()
    t["image_path"] = t.isic_id.str.upper().map(lambda s: str(imgs[s]) if s in imgs else None)
    t["consensus_path"] = t.target_mask.map(lambda n: str(msk[n]) if n in msk else None)
    t["annotator_paths"] = t.human_masks.fillna("").map(lambda s: "|".join(str(msk[x]) for x in s.split("|") if x in msk))
    keep = t.image_path.notna() & t.consensus_path.notna()
    return t[keep].reset_index(drop=True), {"rows": len(t), "usable_with_files": int(keep.sum()), "missing_image": int(t.image_path.isna().sum()), "missing_target_mask": int(t.consensus_path.isna().sum())}
