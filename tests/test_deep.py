"""Smoke tests on SYNTHETIC data: they prove the code runs end to end. The resulting numbers mean nothing medically."""
import numpy as np
import pandas as pd
import torch
from config.settings import HAM_CLASSES
from src.classification import efficientnet
from src.data import ham, imapp
from src.segmentation import unet
from src.segmentation.overlay import overlay
from tests.synth_data import make_ham, make_imapp


def test_efficientnet_b0_architecture():
    m = efficientnet.build_model(pretrained=False)
    assert m.classifier[1].out_features == 7
    assert 4.0e6 < sum(p.numel() for p in m.parameters()) < 5.5e6   # B0 with a 7-class head
    assert efficientnet.class_weights([0] * 90 + [1] * 10, 2)[1] > efficientnet.class_weights([0] * 90 + [1] * 10, 2)[0]


def test_efficientnet_smoke_train_and_predict(tmp_path):
    root = make_ham(tmp_path / "h", n_lesions=24)
    meta = ham.load_metadata(root); imgs = ham.index_images(root)
    meta["path"] = meta["image_id"].map(lambda i: str(imgs[i]))
    sp = ham.make_splits(meta, tmp_path / "s")
    res = efficientnet.train(sp["train"].head(24), sp["val"].head(12), sp["test"].head(12), out_dir=tmp_path / "m", rep_dir=tmp_path / "r",
                             epochs_head=1, epochs_ft=1, batch=8, pretrained=False, workers=0, smoke=True)
    assert res["smoke_test"] and (tmp_path / "m" / efficientnet.CKPT).exists() and res["test"]["n"] == len(sp["test"].head(12))
    from src.preprocessing.basic import read_image
    out = efficientnet.EfficientNetPredictor(tmp_path / "m" / efficientnet.CKPT, "cpu").predict(read_image(meta["path"].iloc[0]))
    assert out["label"] in HAM_CLASSES and abs(sum(out["probabilities"].values()) - 1) < 1e-4


def test_unet_shapes_and_smoke_train(tmp_path):
    net = unet.UNet(base=8)
    assert net(torch.zeros(2, 3, 64, 64)).shape == (2, 1, 64, 64)
    assert net(torch.zeros(1, 3, 70, 90)).shape == (1, 1, 70, 90)   # non-power-of-two inputs
    make_imapp(tmp_path / "m", tmp_path / "i", n=16)
    masks, imgs = imapp.index_masks(tmp_path / "m"), imapp.index_images(tmp_path / "i")
    tab = imapp.build_consensus(masks, imgs, tmp_path / "c")
    sp = imapp.make_splits(tab, tmp_path / "s")
    res = unet.train(sp["train"], sp["val"], sp["test"], out_dir=tmp_path / "mod", rep_dir=tmp_path / "r", epochs=2, batch=4, size=64, base=8, workers=0, smoke=True)
    assert res["smoke_test"] and "vs_each_annotator" in res["test"] and 0 <= res["test"]["vs_consensus"]["dice"] <= 1
    pred = unet.UNetPredictor(tmp_path / "mod" / unet.CKPT, "cpu").predict(np.zeros((90, 120, 3), np.uint8) + 120)
    assert pred["mask"].shape == (90, 120) and overlay(np.zeros((90, 120, 3), np.uint8), pred["mask"]).shape == (90, 120, 3)
