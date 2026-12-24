#!/usr/bin/env python
"""Predict on one image from the command line (uses only models that have actually been trained).
  python scripts/predict.py path/to/image.jpg"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.api import main  # noqa: E402

if len(sys.argv) != 2:
    sys.exit(__doc__)
p = Path(sys.argv[1])
r = main._analyze(p.read_bytes(), p.name)
print(json.dumps({"analysis_id": r["analysis_id"], "validation": r["validation"], "predictions": r["predictions"], "models_agree": r["models_agree"],
                  "journey_dir": f"outputs/sessions/{r['analysis_id']}"}, indent=2, ensure_ascii=False))
