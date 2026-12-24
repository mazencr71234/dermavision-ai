"""Tests on the REAL official IMA++ metadata shipped in data/metadata/imapp (no images or masks are needed or claimed)."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.data import imapp_official as io
from src.data.catalog import Catalog

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "metadata" / "imapp"
pytestmark = pytest.mark.skipif(not (META / "IMAplusplus_seg_metadata.csv").exists(), reason="run scripts/fetch_official_metadata.py")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    m = io.load(META); mk = io.masks_table(m["seg"], m["qa"]); it = io.image_table(m["img"], mk); tt = io.training_table(it, "MV")
    sp = io.make_splits(tt, tmp_path_factory.mktemp("splits"))
    return m, mk, it, tt, sp


def test_counts_match_the_authors_published_numbers(built):
    m, *_ = built
    a = io.metadata_audit(m)
    assert all(a["matches_published_counts"].values()), a["matches_published_counts"]
    assert a["consensus_ST"] == a["consensus_MV"] == a["images_with_multiple_human_annotations"] == 2394
    assert a["ids_consistent_between_files"] and a["ham10000_ids_also_in_imapp"] == 0 and a["ham10000_official_ids"] == 10015
    assert a["qa_entries_not_in_release"] == 59           # the 'Empty mask' entries removed before release


def test_training_targets_use_official_consensus_and_never_flagged_masks(built):
    _, mk, _, tt, _ = built
    multi = tt[tt.n_human >= 2]
    assert (multi.target_kind == "MV").all() and multi.target_mask.str.contains("_MV_").all()
    single = tt[(tt.n_human == 1)]
    assert (single.target_kind == "single").all() and not single.target_mask.str.contains("_MV_|_ST_").any()
    bad = set(mk[~mk.usable].seg_filename)
    assert not (set(tt.target_mask.dropna()) & bad), "a QA-flagged mask became a training target"
    for _, r in single.head(200).iterrows():
        assert r.target_mask.startswith(r.isic_id) and r.target_mask in r.human_masks.split("|")


def test_st_consensus_option(built):
    _, _, it, _, _ = built
    t = io.training_table(it, "ST"); assert t[t.n_human >= 2].target_mask.str.contains("_ST_").all()


def test_splits_are_group_disjoint_complete_and_balanced(built):
    _, _, _, tt, sp = built
    leak = io.leakage(sp); assert leak["leakage_free"], leak
    assert sum(len(v) for v in sp.values()) == (tt.target_kind != "none").sum()
    for pid, g in tt[tt.patient_id.notna()].groupby("patient_id"):          # one patient never spans splits
        assert pd.concat([sp[k][sp[k].isic_id.isin(g.isic_id)] for k in sp]).split.nunique() == 1
    frac = {k: (v.n_human >= 2).mean() for k, v in sp.items()}
    assert max(frac.values()) - min(frac.values()) < 0.03, frac
    assert 0.68 < len(sp["train"]) / sum(len(v) for v in sp.values()) < 0.72


def test_splits_are_reproducible(built, tmp_path):
    _, _, _, tt, sp = built
    sp2 = io.make_splits(tt, tmp_path)
    assert list(sp["test"].isic_id) == list(sp2["test"].isic_id)


def test_catalog_db_content_and_honest_file_flags(tmp_path):
    c = Catalog(tmp_path / "d.db"); r = c.load_imapp(META, splits_dir=tmp_path / "s")
    s = c.summary()["imapp"]
    assert (s["images_in_metadata"], s["masks_in_metadata"]) == (14967, 22472)
    assert s["images_on_disk"] == 0 and s["masks_on_disk"] == 0, "no file may be reported present before a real scan"
    assert s["licences"] == {"CC-0": 14639, "CC-BY-NC": 328} and s["leakage_free"] is True and not s["audit_problems"]
    assert sum(s["splits"].values()) == 14967 and r["leakage"]["leakage_free"]
    assert c.q("SELECT COUNT(*) FROM masks WHERE dataset='imapp' AND kind='human'")[0][0] == 17684
    prov = {p["file"]: p for p in c.summary()["_provenance"]}
    for f, v in prov.items():                                            # recorded SHA-256 really matches the files in the project
        assert hashlib.sha256((ROOT / "data" / "metadata" / f).read_bytes()).hexdigest() == v["sha256"]
    c.close()


def test_file_scan_detects_presence_md5_and_size_problems(tmp_path):
    m = io.load(META); row = m["seg"].iloc[0]; irow = m["img"][m["img"].isic_id == row.ISIC_id].iloc[0]
    (tmp_path / "masks").mkdir(); (tmp_path / "imgs").mkdir()
    cv2.imwrite(str(tmp_path / "masks" / row.seg_filename), np.zeros((10, 10), np.uint8))          # wrong content -> md5 must NOT match
    cv2.imwrite(str(tmp_path / "imgs" / f"{row.ISIC_id}.jpg"), np.zeros((20, 30, 3), np.uint8))   # wrong size -> mismatch must be reported
    rep = io.file_audit(m, tmp_path / "imgs", tmp_path / "masks")
    assert rep["images_found"] == 1 and rep["masks_found"] == 1 and rep["masks_md5_ok"] == 0 and rep["masks_md5_bad_count"] == 1 and rep["image_size_mismatch_count"] == 1
    c = Catalog(tmp_path / "d.db"); c.load_imapp(META, splits_dir=tmp_path / "s"); c.refresh_imapp_files(tmp_path / "imgs", tmp_path / "masks", META)
    s = c.summary()["imapp"]; assert s["images_on_disk"] == 1 and s["masks_on_disk"] == 1 and "files_masks_md5_bad_count" in s["audit_problems"]; c.close()


def test_resolve_paths_keeps_only_existing_pairs(built, tmp_path):
    _, _, _, tt, sp = built
    r0 = sp["train"].iloc[0]; (tmp_path / "m").mkdir(); (tmp_path / "i").mkdir()
    (tmp_path / "m" / r0.target_mask).write_bytes(b"x"); (tmp_path / "i" / f"{r0.isic_id}.jpg").write_bytes(b"x")
    t, st = io.resolve_paths(sp["train"].head(50), tmp_path / "i", tmp_path / "m")
    assert st["usable_with_files"] == 1 and t.iloc[0].isic_id == r0.isic_id and st["missing_image"] == 49


def test_ham_catalog_code_path_with_testonly_fixture(tmp_path):
    """Code-path test only (the fixture is synthetic test data, never shown as results)."""
    from tests.synth_data import make_ham
    root = make_ham(tmp_path / "h", n_lesions=30)
    c = Catalog(tmp_path / "d.db"); r = c.load_ham(root, splits_dir=tmp_path / "s", rep_dir=tmp_path / "rep")
    s = c.summary()["ham10000"]
    assert r["leakage"]["leakage_free"] and s["images_on_disk"] == s["images_in_metadata"] and sum(s["labels"].values()) == s["images_in_metadata"]; c.close()
