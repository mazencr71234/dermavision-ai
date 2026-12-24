"""Inference-only API: loads the exported SVM; no dataset needed. Uploaded images are processed in memory, not stored."""
from __future__ import annotations
import hashlib
import hmac
import os

from fastapi import FastAPI, File, Header, HTTPException, UploadFile

import config.settings as S
from src.classification.svm import MODEL_FILE, SVMPredictor
from src.preprocessing.validation import validate_image

app = FastAPI(title="DermaVision inference", version="1.0")
MODEL, VERSION, ERROR = None, None, "model_not_found"
_path = S.MODELS / MODEL_FILE
if _path.exists():
    try:
        MODEL = SVMPredictor(_path)
        VERSION = "svm-" + hashlib.sha256(_path.read_bytes()).hexdigest()[:12]
        if MODEL.meta.get("smoke_test"):
            MODEL, ERROR = None, "smoke_test_model_refused"
    except Exception as e:
        ERROR = f"load_error:{type(e).__name__}"


def _auth(key: str | None):
    want = os.getenv("DERMA_INFERENCE_KEY")
    if want and not hmac.compare_digest((key or "").encode(), want.encode()):
        raise HTTPException(401, "invalid API key")


@app.get("/health")
def health():
    return {"status": "ready" if MODEL else ERROR, "model_version": VERSION, "classes": S.HAM_CLASSES}


@app.post("/predict")
def predict(file: UploadFile = File(...), x_api_key: str | None = Header(None)):
    _auth(x_api_key)
    if not MODEL:
        raise HTTPException(503, ERROR)
    data = file.file.read(S.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    val, rgb = validate_image(data, file.filename or "upload")
    if not val.ok:
        raise HTTPException(422, {"errors": val.errors})
    return {"status": "ok", **MODEL.predict(rgb), "model_version": VERSION, "disclaimer": {"en": S.DISCLAIMER_EN, "ar": S.DISCLAIMER_AR}}
