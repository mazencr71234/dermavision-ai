"""ISIC download: metadata building and verification, on SYNTHETIC files with the official layout. No internet."""
import importlib.util
import zipfile
from pathlib import Path

import pandas as pd

from src.data import ham
from tests.synth_data import make_ham

ROOT = Path(__file__).resolve().parents[1]


def test_builds_metadata_and_rejects_incomplete_sets(tmp_path):
    spec = importlib.util.spec_from_file_location("isic_ham", ROOT / "scripts" / "download_isic_ham.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    src = make_ham(tmp_path / "gen", n_lesions=14)
    meta = ham.load_metadata(src)
    gt = pd.DataFrame({"image": meta.image_id, **{c.upper(): (meta.dx == c).astype(float) for c in m.HAM_CLASSES}})
    with zipfile.ZipFile(tmp_path / "gt.zip", "w") as z:
        z.writestr("x/ISIC2018_Task3_Training_GroundTruth.csv", gt.to_csv(index=False))
    meta.rename(columns={"image_id": "image"})[["image", "lesion_id"]].assign(diagnosis_confirm_type="histopathology").to_csv(tmp_path / "l.csv", index=False)
    built = m.build_metadata(tmp_path / "gt.zip", tmp_path / "l.csv")
    assert dict(zip(built.image_id, built.dx)) == dict(zip(meta.image_id, meta.dx))
    imgs, ids = ham.index_images(src), set(meta.image_id)
    m.EXPECTED, m.EXPECTED_LESIONS = built.dx.value_counts().to_dict(), built.lesion_id.nunique()
    assert m.verify(built, imgs, ids) == []
    imgs.pop(next(iter(imgs)))
    assert any("missing" in p for p in m.verify(built, imgs, ids))
