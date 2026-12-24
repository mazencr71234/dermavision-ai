"""DermaVision AI backend (FastAPI). Serves the JSON API and the static UI.

Honesty rules enforced here: no prediction is ever produced by a model that has not been trained; smoke-test checkpoints are
labelled as such in every response; metrics endpoints read real report files only."""
from __future__ import annotations
import json
import logging
import mimetypes
import os
import re
import shutil
import time
import uuid
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config.settings as S
from src.api import remote
from src.data.catalog import Catalog, db_path          # imported at start-up so the first /api/datasets call is fast
from src.features.extract import extract_feature_vector
from src.features.surf import opencv_surf_available
from src.journey.recorder import Journey, run_processing_lab
from src.preprocessing import basic
from src.preprocessing.validation import validate_image
from src.rag.assistant import RagAssistant
from src.segmentation.classical import classical_mask
from src.segmentation.overlay import overlay

mimetypes.add_type("font/woff2", ".woff2")   # Windows registry may lack this type
log = logging.getLogger("derma.api")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
app = FastAPI(title="DermaVision AI", version="1.0", description="Research and educational prototype – not a medical device.")
ID_RE, FILE_RE = re.compile(r"^[0-9a-f]{12}$"), re.compile(r"^[A-Za-z0-9_.-]+\.(png|json)$")
_cache: dict = {}


def sessions_dir() -> Path:
    d = S.OUTPUTS / "sessions"; d.mkdir(parents=True, exist_ok=True); return d


# ---------------------------------------------------------------- models
def _load(kind: str):
    """Return (predictor|None, status dict). Reloads when the checkpoint file changes."""
    if kind == "unet" and not S.ENABLE_UNET:
        return None, {"available": False, "reason": "disabled_by_configuration"}
    files = {"svm": "svm_ham10000.joblib", "efficientnet": "efficientnet_b0_ham10000.pt", "unet": "unet_imapp.pt"}
    p = S.MODELS / files[kind]
    if not p.exists():
        return None, {"available": False, "reason": "not_trained"}
    key = (kind, str(p), p.stat().st_mtime)
    if key not in _cache:
        try:
            if kind == "svm":
                from src.classification.svm import SVMPredictor; pr = SVMPredictor(p); smoke = pr.meta.get("smoke_test")
            elif kind == "efficientnet":
                from src.classification.efficientnet import EfficientNetPredictor; pr = EfficientNetPredictor(p, "cpu"); smoke = pr.meta.get("smoke_test")
            else:
                from src.segmentation.unet import UNetPredictor; pr = UNetPredictor(p, "cpu"); smoke = pr.meta.get("smoke_test")
            _cache[key] = (pr, {"available": True, "smoke_test": bool(smoke)})
        except Exception as e:
            log.exception("could not load %s", kind)
            _cache[key] = (None, {"available": False, "reason": "load_error", "detail": type(e).__name__})
    return _cache[key]


def models_status() -> dict:
    """Fast, low-memory readiness check: inspects checkpoints on disk without eagerly loading PyTorch/sklearn into RAM."""
    files = {"svm": "svm_ham10000.joblib", "efficientnet": "efficientnet_b0_ham10000.pt", "unet": "unet_imapp.pt"}
    out = {}
    for k, fname in files.items():
        if k == "unet" and not S.ENABLE_UNET:
            out[k] = {"available": False, "reason": "disabled_by_configuration"}
            continue
        p = S.MODELS / fname
        if not p.exists():
            out[k] = {"available": False, "reason": "not_trained"}
            continue
        key = (k, str(p), p.stat().st_mtime)
        if key in _cache:
            out[k] = _cache[key][1]
        else:
            out[k] = {"available": True, "smoke_test": False, "loaded": False}
    if remote.url():
        out["svm"] = remote.status()
    return out


def _rag() -> RagAssistant:
    """One assistant per on-disk index version; a rebuilt index gets a fresh loader."""
    index_dir = S.KB / "index"
    watched = ("manifest.json", "chunks.jsonl", "embeddings.npy", "faiss.index")
    signature = tuple(
        (name, (index_dir / name).stat().st_mtime_ns, (index_dir / name).stat().st_size)
        if (index_dir / name).is_file() else (name, None, None)
        for name in watched
    )
    key = ("rag", str(index_dir), signature, bool(os.getenv("ANTHROPIC_API_KEY")))
    if key not in _cache:
        _cache[key] = RagAssistant(index_dir)
    return _cache[key]


# ---------------------------------------------------------------- endpoints
@app.get("/api/health")
def health():
    return {"ok": True, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}


@app.get("/api/status")
def status():
    return {"models": models_status(), "rag": _rag().status(), "opencv_surf_available": opencv_surf_available(),
            "classes": S.HAM_CLASSES, "disclaimer": {"en": S.DISCLAIMER_EN, "ar": S.DISCLAIMER_AR}, "max_upload_mb": S.MAX_UPLOAD_MB}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    data = await file.read()
    return _analyze(data, file.filename or "upload")


def _selective(res: dict | None, thr: float = 0.5) -> dict | None:
    if not res:
        return None
    return {**res, "abstained": res["confidence"] < thr, "abstain_threshold": thr}


def _analyze(data: bytes, filename: str) -> dict:
    val, rgb = validate_image(data, filename)
    if not val.ok:
        raise HTTPException(422, detail={"code": "validation_failed", "validation": val.to_dict()})
    aid = uuid.uuid4().hex[:12]
    J = Journey(sessions_dir(), rgb, aid)
    pred = {}
    # ---- final pipeline, model by model (each branch uses the preprocessing that model needs)
    svm_p, svm_s = (None, {}) if remote.url() else _load("svm"); eff_p, eff_s = _load("efficientnet"); un_p, un_s = _load("unet")
    # EfficientNetB0 branch: RGB only
    size = getattr(eff_p, "size", 224)
    rgb224 = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    pred["efficientnet"] = {**eff_s}
    if eff_p:
        pred["efficientnet"].update(eff_p.predict(rgb))
    J.record("p_effnet_prep", rgb, rgb224, {"size": [size, size], "channels": "RGB", "normalisation": "ImageNet mean/std"},
             {"input_shape": [size, size, 3], "model_available": bool(eff_p)}, track="pipeline", ok=bool(eff_p), note=None if eff_p else "model_not_trained")
    # U-Net branch
    seg = {**un_s}
    if un_p:
        out = un_p.predict(rgb)
        seg.update(area_fraction=out["area_fraction"])
        basic.save_image(J.dir / "unet_mask.png", out["mask"]); basic.save_image(J.dir / "unet_overlay.png", overlay(rgb, out["mask"]))
        seg.update(mask="unet_mask.png", overlay="unet_overlay.png")
        J.record("p_unet", rgb, overlay(rgb, out["mask"]), {"input": un_p.size, "postprocess": "fill holes + largest component"}, {"lesion_area_fraction": round(out["area_fraction"], 4)}, track="pipeline")
    else:
        J.record("p_unet", rgb, rgb, {}, {"model_available": False}, track="pipeline", ok=False, note="model_not_trained")
    pred["unet"] = seg
    # SVM branch: handcrafted features (+ classical mask for shape)
    cm = classical_mask(rgb)
    vec, names = extract_feature_vector(rgb, cm)
    pred["svm"] = remote.predict(data, Path(filename).name) if remote.url() else {**svm_s}
    if svm_p:
        pred["svm"].update(svm_p.predict(rgb))
    svm_ok = "label" in pred["svm"]
    basic.save_image(J.dir / "classical_mask.png", cm)
    J.record("p_svm_features", rgb, overlay(rgb, cm), {"mask": "otsu+morphology (classical)", "feature_dim": int(len(vec))},
             {"feature_dim": int(len(vec)), "classical_lesion_fraction": round(float((cm > 0).mean()), 4), "model_available": svm_ok}, track="pipeline", ok=svm_ok,
             note=None if svm_ok else "model_not_trained")
    # ---- educational lab on the same image
    run_processing_lab(rgb, sessions_dir(), aid, journey=J)
    journey = J.save()
    shape_names = [n for n in names if n.startswith("shape_")]
    feats = {"mean_rgb": [round(float(x), 1) for x in vec[:3]], "feature_dim": int(len(vec)),
             "shape": {n: round(float(v), 4) for n, v in zip(["area_fraction", "perimeter_norm", "circularity", "solidity", "eccentricity", "extent", "axis_ratio"], vec[[names.index(n) for n in shape_names]])}}
    p_eff, p_svm = _selective(pred["efficientnet"] if eff_p else None), _selective(pred["svm"] if svm_ok else None)
    if p_eff: pred["efficientnet"] = p_eff
    if p_svm: pred["svm"] = p_svm
    agree = (p_eff["label"] == p_svm["label"]) if p_eff and p_svm else None
    result = {"analysis_id": aid, "filename": Path(filename).name, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "validation": val.to_dict(),
              "image": {"width": int(rgb.shape[1]), "height": int(rgb.shape[0])}, "predictions": pred, "models_agree": agree, "features": feats,
              "journey": journey["steps"], "disclaimer": {"en": S.DISCLAIMER_EN, "ar": S.DISCLAIMER_AR}}
    (J.dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _dir(aid: str) -> Path:
    if not ID_RE.match(aid):
        raise HTTPException(400, "bad id")
    d = sessions_dir() / aid
    if not (d / "result.json").exists():
        raise HTTPException(404, "analysis not found")
    return d


@app.get("/api/analyses")
def list_analyses():
    out = []
    for d in sorted(sessions_dir().glob("*/result.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        r = json.loads(d.read_text(encoding="utf-8")); pr = r["predictions"]
        out.append({"analysis_id": r["analysis_id"], "filename": r["filename"], "created_at": r["created_at"],
                    "efficientnet": pr["efficientnet"].get("label"), "svm": pr["svm"].get("label"), "segmented": bool(pr["unet"].get("mask")),
                    "smoke": any(pr[k].get("smoke_test") for k in pr)})
    return out


@app.get("/api/analyses/{aid}")
def get_analysis(aid: str):
    return json.loads((_dir(aid) / "result.json").read_text(encoding="utf-8"))


@app.delete("/api/analyses/{aid}")
def delete_analysis(aid: str):
    shutil.rmtree(_dir(aid)); return {"deleted": aid}


@app.get("/api/analyses/{aid}/files/{name}")
def get_file(aid: str, name: str):
    d = _dir(aid)
    if not FILE_RE.match(name) or not (d / name).is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(d / name, headers={"Cache-Control": "private, max-age=3600"})


class ChatIn(BaseModel):
    question: str
    history: list[dict] = []
    lang: str | None = None
    analysis_id: str | None = None


@app.post("/api/chat")
def chat(body: ChatIn):
    q = body.question.strip()
    if not q or len(q) > 2000:
        raise HTTPException(422, "question must be 1-2000 characters")
    ctx = None
    if body.analysis_id:
        pr = get_analysis(body.analysis_id)["predictions"]
        ctx = {k: {"label": pr[k].get("label"), "confidence": round(pr[k].get("confidence", 0), 3), "smoke_test": pr[k].get("smoke_test")} for k in ("efficientnet", "svm") if pr[k].get("label")} or None
    return _rag().ask(q, body.history, body.lang, ctx)


@app.get("/api/metrics")
def metrics():
    rep = S.OUTPUTS / "reports"
    out = {}
    for key, f in [("svm", "svm_metrics.json"), ("efficientnet", "efficientnet_metrics.json"), ("unet", "unet_metrics.json")]:
        p = rep / f
        if not p.exists():
            out[key] = {"state": "not_evaluated"}; continue
        m = json.loads(p.read_text(encoding="utf-8"))
        out[key] = {"state": "smoke_test" if m.get("smoke_test") else ("evaluated" if "test" in m else "validation_only"), **m,
                    "figures": [n for n in (f"{key}_confusion_test.png",) if (rep / n).exists()]}
        out[key].pop("history", None); out[key].pop("trials", None)
    ds = {}
    for n in ("dataset_statistics.json", "leakage_check.json"):
        if (rep / "dataset" / n).exists():
            ds[n.split(".")[0]] = json.loads((rep / "dataset" / n).read_text(encoding="utf-8"))
    ds["class_distribution_image"] = (rep / "dataset" / "class_distribution.png").exists()
    return {"models": out, "dataset": ds}


@app.get("/api/datasets")
def datasets():
    """Dataset catalog (SQLite) + what was really downloaded + the last source-access probe and data-preparation run."""
    out = {"db_built": db_path().exists(), "datasets": {}, "provenance": []}
    if out["db_built"]:
        c = Catalog(); s = c.summary(); c.close(); out["provenance"] = s.pop("_provenance"); out["datasets"] = s
    for name in ("ham10000", "imapp"):
        out["datasets"].setdefault(name, {"state": "not_loaded"})
    rep = S.OUTPUTS / "reports"
    for key, f in (("preparation", "data_preparation_status.json"), ("source_access", "source_access.json")):
        out[key] = json.loads((rep / f).read_text(encoding="utf-8")) if (rep / f).exists() else None
    return out


@app.get("/api/reports/{name}")
def report_file(name: str):
    p = S.OUTPUTS / "reports" / name
    if not FILE_RE.match(name) and not name.endswith(".png") or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/dataset-image/{name}")
def dataset_image(name: str):
    p = S.OUTPUTS / "reports" / "dataset" / name
    if not FILE_RE.match(name) or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p)


@app.exception_handler(HTTPException)
async def http_exc(_, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, dict) else {"code": "error", "message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content={"detail": detail})


UI = S.ROOT / "ui"


@app.get("/", include_in_schema=False)
def welcome_page():
    w = UI / "welcome.html"
    target = w if w.is_file() else UI / "index.html"
    return FileResponse(target, headers={"Cache-Control": "no-cache"})


@app.get("/app", include_in_schema=False)
@app.get("/app/", include_in_schema=False)
def dashboard_page():
    return FileResponse(UI / "index.html", headers={"Cache-Control": "no-cache"})


if UI.exists():
    app.mount("/", StaticFiles(directory=UI, html=True), name="ui")
