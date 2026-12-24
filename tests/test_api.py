import io
import cv2
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import config.settings as S
from src.api import main
from tests.synth_data import blob, make_ham, make_imapp


def png_bytes(seed=3):
    img, _ = blob(seed, size=(240, 320))
    return cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes()


@pytest.fixture()
def client(): return TestClient(main.app)


def test_health_and_status_without_models(client):
    assert client.get("/api/health").json()["ok"]
    st = client.get("/api/status").json()
    assert all(not v["available"] for v in st["models"].values()) and st["rag"]["index_built"] is False
    assert client.get("/api/metrics").json()["models"]["svm"]["state"] == "not_evaluated"


def test_analyze_without_models_makes_no_predictions(client):
    r = client.post("/api/analyze", files={"file": ("x.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    j = r.json()
    assert not j["predictions"]["efficientnet"].get("label") and not j["predictions"]["svm"].get("label") and not j["predictions"]["unet"].get("mask")
    steps = j["journey"]
    assert {s["track"] for s in steps} == {"pipeline", "lab"} and any(s["key"] == "p_unet" and not s["ok"] for s in steps)
    assert j["features"]["feature_dim"] > 100
    img = client.get(f"/api/analyses/{j['analysis_id']}/files/{steps[-1]['after']}")
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    assert client.get(f"/api/analyses/{j['analysis_id']}").json()["analysis_id"] == j["analysis_id"]
    assert any(a["analysis_id"] == j["analysis_id"] for a in client.get("/api/analyses").json())
    assert client.delete(f"/api/analyses/{j['analysis_id']}").status_code == 200
    assert client.get(f"/api/analyses/{j['analysis_id']}").status_code == 404


@pytest.mark.parametrize("name,data,code", [("a.gif", b"GIF89a", "unsupported_extension"), ("a.png", b"junk", "unreadable_or_corrupt")])
def test_rejects_bad_uploads(client, name, data, code):
    r = client.post("/api/analyze", files={"file": (name, data, "application/octet-stream")})
    assert r.status_code == 422 and code in r.json()["detail"]["validation"]["errors"]


def test_path_traversal_blocked(client):
    assert client.get("/api/analyses/../../etc/passwd").status_code in (400, 404)
    assert client.get("/api/analyses/abcdefabcdef/files/..%2Fresult.json").status_code in (400, 404)


def test_chat_states(client):
    r = client.post("/api/chat", json={"question": "What is dermoscopy?"}).json()
    assert r["mode"] == "no_index" and r["disclaimer"]
    assert client.post("/api/chat", json={"question": ""}).status_code == 422


def test_full_flow_with_smoke_models(client, tmp_path, monkeypatch):
    """Trains tiny models on synthetic data, then runs the real endpoint. Every model output must be flagged smoke_test."""
    monkeypatch.setattr(S, "ENABLE_UNET", True)       # off by default in the app
    from src.classification import efficientnet, svm
    from src.data import ham, imapp
    from src.segmentation import unet
    root = make_ham(tmp_path / "h", n_lesions=30)
    meta = ham.load_metadata(root); imgs = ham.index_images(root); meta["path"] = meta["image_id"].map(lambda i: str(imgs[i]))
    sp = ham.make_splits(meta, tmp_path / "s")
    svm.train(sp["train"], sp["val"], None, out_dir=S.MODELS, rep_dir=S.OUTPUTS / "reports", smoke=True, grid={"C": [1], "gamma": ["scale"], "k": ["all"]})
    efficientnet.train(sp["train"].head(16), sp["val"].head(8), None, out_dir=S.MODELS, rep_dir=S.OUTPUTS / "reports", epochs_head=1, epochs_ft=1, batch=8, pretrained=False, workers=0, smoke=True)
    make_imapp(tmp_path / "m", tmp_path / "i", n=12)
    tab = imapp.build_consensus(imapp.index_masks(tmp_path / "m"), imapp.index_images(tmp_path / "i"), tmp_path / "c")
    isp = imapp.make_splits(tab, tmp_path / "is")
    unet.train(isp["train"], isp["val"], None, out_dir=S.MODELS, rep_dir=S.OUTPUTS / "reports", epochs=1, batch=4, size=64, base=8, workers=0, smoke=True)
    st = client.get("/api/status").json()["models"]
    assert all(v["available"] and v["smoke_test"] for v in st.values())
    j = client.post("/api/analyze", files={"file": ("x.png", png_bytes(), "image/png")}).json()
    p = j["predictions"]
    assert p["svm"]["label"] in S.HAM_CLASSES and p["efficientnet"]["label"] in S.HAM_CLASSES and p["unet"]["mask"] == "unet_mask.png"
    assert p["svm"]["smoke_test"] and p["efficientnet"]["smoke_test"] and p["unet"]["smoke_test"]
    assert isinstance(j["models_agree"], bool) and "abstained" in p["svm"]
    m = client.get("/api/metrics").json()["models"]
    assert m["svm"]["state"] == "smoke_test" and m["efficientnet"]["state"] == "smoke_test" and m["unet"]["state"] == "smoke_test"
    assert any(a["smoke"] for a in client.get("/api/analyses").json())
