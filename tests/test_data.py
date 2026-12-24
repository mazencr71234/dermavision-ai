import pandas as pd
from src.data import ham, imapp
from src.data.integrity import write_manifest, verify_manifest
from tests.synth_data import make_ham, make_imapp


def test_ham_audit_split_and_no_leakage(tmp_path):
    root = make_ham(tmp_path / "ham")
    st = ham.audit(root, tmp_path / "rep")
    assert st["n_metadata"] > 70 and not st["problems"]
    assert (tmp_path / "rep" / "dataset_audit_report.csv").exists() and (tmp_path / "rep" / "class_distribution.png").exists()
    meta = pd.read_csv(tmp_path / "rep" / "ham10000_audit_images.csv")
    sp = ham.make_splits(meta, tmp_path / "spl", seed=42)
    leak = ham.check_leakage(sp, meta)
    assert leak["leakage_free"], leak
    assert sum(len(v) for v in sp.values()) == len(meta)
    # reproducibility
    sp2 = ham.make_splits(meta, tmp_path / "spl2", seed=42)
    assert list(sp["test"]["image_id"]) == list(sp2["test"]["image_id"])


def test_audit_detects_missing_and_corrupt(tmp_path):
    root = make_ham(tmp_path / "ham")
    files = sorted(root.rglob("*.jpg"))
    files[0].unlink(); files[1].write_bytes(b"garbage")
    st = ham.audit(root, tmp_path / "rep")
    names = {p["check"] for p in st["problems"]}
    assert {"missing_image_files", "unreadable_images"} <= names


def test_imapp_consensus_and_split(tmp_path):
    make_imapp(tmp_path / "m", tmp_path / "i")
    st = imapp.audit(tmp_path / "m", tmp_path / "i", tmp_path / "rep")
    assert st["masks_without_image"] == 0 and st["unique_images_with_masks"] == 24
    masks, imgs = imapp.index_masks(tmp_path / "m"), imapp.index_images(tmp_path / "i")
    tab = imapp.build_consensus(masks, imgs, tmp_path / "cons")
    assert len(tab) == 24 and tab["n_annotators"].max() == 3
    sp = imapp.make_splits(tab, tmp_path / "spl")
    assert not set(sp["train"]["isic_id"]) & set(sp["test"]["isic_id"])


def test_manifest_roundtrip(tmp_path):
    f = tmp_path / "a.bin"; f.write_bytes(b"123")
    write_manifest([f], tmp_path, tmp_path / "m.json")
    assert verify_manifest(tmp_path, tmp_path / "m.json") == []
    f.write_bytes(b"124")
    assert verify_manifest(tmp_path, tmp_path / "m.json")
