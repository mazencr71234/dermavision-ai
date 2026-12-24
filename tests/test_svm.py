import pandas as pd
from config.settings import HAM_CLASSES
from src.classification import svm
from src.data import ham
from tests.synth_data import make_ham


def test_svm_end_to_end_on_synthetic(tmp_path):
    root = make_ham(tmp_path / "h", n_lesions=60)
    meta = ham.load_metadata(root); imgs = ham.index_images(root)
    meta["path"] = meta["image_id"].map(lambda i: str(imgs[i]))
    sp = ham.make_splits(meta, tmp_path / "s")
    res = svm.train(sp["train"], sp["val"], sp["test"], out_dir=tmp_path / "m", rep_dir=tmp_path / "r", smoke=True,
                    grid={"C": [1], "gamma": ["scale"], "k": ["all"]})
    assert res["smoke_test"] and res["test"]["n"] == len(sp["test"]) and 0 <= res["test"]["macro_f1"] <= 1
    assert (tmp_path / "r" / "svm_metrics.json").exists() and (tmp_path / "r" / "svm_confusion_test.png").exists()
    from src.preprocessing.basic import read_image
    out = svm.SVMPredictor(tmp_path / "m" / svm.MODEL_FILE).predict(read_image(meta["path"].iloc[0]))
    assert out["label"] in HAM_CLASSES and abs(sum(out["probabilities"].values()) - 1) < 1e-6
