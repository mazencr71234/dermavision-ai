"""Client for the deployed inference API (enabled by DERMA_INFERENCE_URL). It never invents a result."""
from __future__ import annotations
import os
import time

import requests

from config.settings import HAM_CLASSES

_status: dict = {}


def url() -> str:
    return os.getenv("DERMA_INFERENCE_URL", "").strip().rstrip("/")


def _headers() -> dict:
    key = os.getenv("DERMA_INFERENCE_KEY")
    return {"X-API-Key": key} if key else {}


def _down(reason: str, detail: str = "") -> dict:
    return {"available": False, "remote": True, "reason": reason, "detail": detail}


def status() -> dict:
    """Short health check, cached for 20 s. A sleeping free server shows as unavailable while it wakes."""
    base = url()
    if _status.get("url") == base and time.time() - _status.get("at", 0) < 20:
        return _status["value"]
    try:
        r = requests.get(f"{base}/health", headers=_headers(), timeout=4)
        r.raise_for_status()
        j = r.json()
        value = ({"available": True, "remote": True, "smoke_test": False, "model_version": j.get("model_version")}
                 if j.get("status") == "ready" else _down("remote_unavailable", str(j.get("status"))))
    except (requests.RequestException, ValueError) as e:
        value = _down("remote_unavailable", type(e).__name__)
    _status.update(url=base, at=time.time(), value=value)
    return value


def predict(data: bytes, filename: str) -> dict:
    timeout = float(os.getenv("DERMA_INFERENCE_TIMEOUT") or 120)        # covers a free-tier cold start
    try:
        r = requests.post(f"{url()}/predict", files={"file": (filename, data)}, headers=_headers(), timeout=timeout)
        if r.status_code != 200:
            return _down("remote_unavailable", f"HTTP {r.status_code}")
        j = r.json()
        if j.get("status") != "ok" or j["label"] not in HAM_CLASSES or set(j["probabilities"]) != set(HAM_CLASSES):
            return _down("remote_unavailable", "unexpected response")
        return {"available": True, "remote": True, "smoke_test": False, "label": j["label"], "confidence": float(j["confidence"]),
                "probabilities": j["probabilities"], "model_version": j["model_version"]}
    except requests.Timeout:
        return _down("remote_timeout")
    except (requests.RequestException, ValueError, KeyError, TypeError) as e:
        return _down("remote_unavailable", type(e).__name__)
