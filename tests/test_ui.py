"""Headless UI test: starts the real server, creates a real analysis through the API, and drives the UI with jsdom (needs node + `npm install` in tests/ui)."""
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "tests" / "ui"


def _jsdom_dir():
    for d in [UI / "node_modules", *[Path(x) for x in os.environ.get("NODE_PATH", "").split(os.pathsep) if x]]:
        if (d / "jsdom" / "package.json").exists():
            return d


@pytest.mark.skipif(not shutil.which("node") or _jsdom_dir() is None, reason="node/jsdom not installed (cd tests/ui && npm install, or set NODE_PATH)")
def test_ui_in_jsdom(tmp_path):
    from tests.synth_data import blob
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = {**os.environ, "DERMA_OUTPUTS": str(tmp_path / "o"), "DERMA_MODELS": str(tmp_path / "m"), "DERMA_KB": str(tmp_path / "k"), "PYTHONPATH": str(ROOT), "NODE_PATH": str(_jsdom_dir())}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.api.main:app", "--port", str(port), "--log-level", "warning"], cwd=ROOT, env=env)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                if httpx.get(base + "/api/health").status_code == 200: break
            except Exception: time.sleep(0.5)
        img, _ = blob(5, size=(240, 320))
        png = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes()
        aid = httpx.post(base + "/api/analyze", files={"file": ("t.png", png, "image/png")}, timeout=120).json()["analysis_id"]
        r = subprocess.run(["node", "ui_smoke.js", base, aid], cwd=UI, capture_output=True, text=True, timeout=180)
        assert r.returncode == 0, r.stdout + r.stderr
    finally:
        p.terminate()
