#!/usr/bin/env python
"""Prepare ALL real data in one go. Every step is attempted for real and its outcome is recorded in
outputs/reports/data_preparation_status.json; a failing step (e.g. no internet) never aborts the others and never produces substitute data.
  python scripts/prepare_data.py            # everything
  python scripts/prepare_data.py --skip ham10000 isic     # skip steps
Steps: metadata (official IMA++ files) -> ham10000 -> imapp-masks -> isic -> catalog (DB + audits + splits + leakage check)"""
import argparse, json, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import config.settings as S  # noqa: E402

STEPS = {
 "metadata": [sys.executable, "scripts/fetch_official_metadata.py"],
 "ham10000": [sys.executable, "scripts/download_data.py", "ham10000"],
}
ap = argparse.ArgumentParser(); ap.add_argument("--skip", nargs="*", default=[]); ap.add_argument("--limit-isic", type=int)
ap.add_argument("--include-segmentation-assets", action="store_true",
                help="also fetch IMA++ masks and ISIC images after separately reviewing CC BY-NC-ND mask restrictions")
a = ap.parse_args(); status = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": {}}
if a.include_segmentation_assets:
    STEPS["imapp-masks"] = [sys.executable, "scripts/download_data.py", "imapp", "--accept-imapp-cc-by-nc-nd"]
    STEPS["isic"] = [sys.executable, "scripts/download_data.py", "isic"]
else:
    status["steps"]["imapp-masks"] = {"state": "skipped_license_review", "reason": "IMA++ mask record is CC BY-NC-ND 4.0; training/derivative use requires separate review"}
    status["steps"]["isic"] = {"state": "skipped_not_required", "reason": "ISIC images are not needed for HAM10000 classification; segmentation assets were not approved for this run"}
for name, cmd in STEPS.items():
    if name in a.skip: status["steps"][name] = {"state": "skipped"}; continue
    if name == "isic" and a.limit_isic: cmd = cmd + ["--limit", str(a.limit_isic)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    status["steps"][name] = {"state": "ok" if r.returncode == 0 else "failed", "exit": r.returncode, "tail": tail}
    print(f"[{'OK ' if r.returncode == 0 else 'FAIL'}] {name}: {tail[-1][:160] if tail else ''}")
cmd = [sys.executable, "scripts/build_catalog.py"]
if (S.RAW / "ham10000").exists() and any((S.RAW / "ham10000").rglob("*.csv")): cmd += ["--ham-root", str(S.RAW / "ham10000")]
if (S.RAW / "isic_images").exists() or (S.RAW / "imapp" / "segs").exists(): cmd += ["--images", str(S.RAW / "isic_images"), "--masks", str(S.RAW / "imapp" / "segs")]
r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True); status["steps"]["catalog"] = {"state": "ok" if r.returncode == 0 else "failed", "tail": (r.stdout + r.stderr).strip().splitlines()[-3:]}
print(f"[{'OK ' if r.returncode == 0 else 'FAIL'}] catalog")
import sqlite3; from src.data.catalog import Catalog
c = Catalog(); status["catalog_summary"] = {k: v for k, v in c.summary().items() if k != "_provenance"}; c.close()
out = S.OUTPUTS / "reports"; out.mkdir(parents=True, exist_ok=True); (out / "data_preparation_status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print("status written:", out / "data_preparation_status.json")
