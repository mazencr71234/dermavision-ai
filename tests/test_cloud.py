"""Remote-inference client and EfficientNet resume. SYNTHETIC data only."""
import requests
import pytest

from src.api import remote
from tests.synth_data import make_ham


def test_remote_never_invents_a_result(monkeypatch):
    monkeypatch.setenv("DERMA_INFERENCE_URL", "http://127.0.0.1:9")
    r = remote.predict(b"x", "a.png")
    assert r["available"] is False and "label" not in r
    def slow(*a, **k): raise requests.Timeout()
    monkeypatch.setattr(remote.requests, "post", slow)
    assert remote.predict(b"x", "a.png")["reason"] == "remote_timeout"


def test_efficientnet_resumes(tmp_path):
    pytest.importorskip("torch")
    from src.classification import efficientnet
    from src.data import ham
    root = make_ham(tmp_path / "h", n_lesions=30)
    meta = ham.load_metadata(root); imgs = ham.index_images(root); meta["path"] = meta["image_id"].map(lambda i: str(imgs[i]))
    sp = ham.make_splits(meta, tmp_path / "s")
    kw = dict(out_dir=tmp_path / "m", rep_dir=tmp_path / "r", epochs_head=1, batch=8, pretrained=False, workers=0, smoke=True)
    efficientnet.train(sp["train"].head(16), sp["val"].head(8), epochs_ft=1, **kw)
    res = efficientnet.train(sp["train"].head(16), sp["val"].head(8), epochs_ft=2, resume=True, **kw)
    assert [(h["stage"], h["epoch"]) for h in res["history"]] == [("head", 1), ("finetune", 1), ("finetune", 2)]


def test_efficientnet_continues_after_disconnect(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from src.classification import efficientnet
    from src.data import ham
    root = make_ham(tmp_path / "h", n_lesions=30)
    meta = ham.load_metadata(root); imgs = ham.index_images(root); meta["path"] = meta["image_id"].map(lambda i: str(imgs[i]))
    sp = ham.make_splits(meta, tmp_path / "s")
    args = (sp["train"].head(16), sp["val"].head(8))
    kw = dict(out_dir=tmp_path / "m", rep_dir=tmp_path / "r", epochs_head=1, epochs_ft=2, batch=8, pretrained=False, workers=0, smoke=True)
    real, calls = efficientnet.predict_loader, []

    def dies_in_third_epoch(*a):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*a)

    monkeypatch.setattr(efficientnet, "predict_loader", dies_in_third_epoch)
    with pytest.raises(KeyboardInterrupt):
        efficientnet.train(*args, **kw)
    monkeypatch.setattr(efficientnet, "predict_loader", real)
    res = efficientnet.train(*args, resume=True, **kw)
    assert [(h["stage"], h["epoch"]) for h in res["history"]] == [("head", 1), ("finetune", 1), ("finetune", 2)]
