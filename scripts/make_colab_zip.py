#!/usr/bin/env python
"""Zip the project CODE only (no .env, models, images or outputs) to upload to Google Drive for Colab."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP = ["cloud", "config", "src", "scripts", "tests", "data/metadata", "requirements.txt", ".env.example", ".gitignore"]
out = ROOT / "DermaVision-code.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for item in KEEP:
        base = ROOT / item
        for p in ([base] if base.is_file() else base.rglob("*")):
            rel = p.relative_to(ROOT)
            if p.is_file() and not {"__pycache__", "node_modules", "splits"} & set(rel.parts):
                z.write(p, rel)
print(out, f"{out.stat().st_size / 1e6:.1f} MB")
