#!/usr/bin/env python
"""Build the small deploy bundle (code + trained SVM, no dataset) for a free Render web service.
  python scripts/export_model.py --out <folder>      (run where the model was trained, so library versions match)"""
import argparse, json, platform, shutil, sys, zipfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from config.settings import MODELS  # noqa: E402

FILES = ["cloud/app.py", "config/__init__.py", "config/env.py", "config/settings.py", "src/__init__.py",
         *[f"src/{p}" for p in ("classification", "features", "preprocessing", "segmentation", "morphology", "evaluation")]]
PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "scikit-image", "joblib", "fastapi", "uvicorn", "python-multipart"]
OPENCV = ["opencv-python-headless", "opencv-contrib-python-headless", "opencv-python", "opencv-contrib-python"]


def installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--allow-small", action="store_true", help="tests only")
    a = ap.parse_args()
    model = MODELS / "svm_ham10000.joblib"
    if not model.exists():
        sys.exit(f"No trained model at {model}")
    bundle = joblib.load(model)
    meta = bundle["meta"]
    if not a.allow_small and (meta.get("smoke_test") or meta.get("n_train", 0) < 5000):
        sys.exit("Refusing to export: this model was not trained on the full HAM10000 training split.")
    out = Path(a.out) / "dermavision-inference"
    shutil.rmtree(out, ignore_errors=True)
    for f in FILES:
        src, dst = ROOT / f, out / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "unet.py", "efficientnet.py"))
        else:
            shutil.copy2(src, dst)
    (out / "models").mkdir()
    joblib.dump(bundle, out / "models" / model.name, compress=3)
    cv = next(f"{n}=={installed(n).split('+')[0]}" for n in OPENCV if installed(n))
    cv = "opencv-python-headless==" + cv.split("==")[1]          # server has no display
    reqs = [f"{n}=={installed(n)}" for n in PACKAGES if installed(n)] + [cv]
    (out / "requirements.txt").write_text("\n".join(reqs) + "\n", encoding="utf-8")
    (out / "render.yaml").write_text(f'''services:
  - type: web
    name: dermavision-inference
    runtime: python
    plan: free
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn cloud.app:app --host 0.0.0.0 --port $PORT
    envVars:
      - key: PYTHON_VERSION
        value: {platform.python_version()}
      - key: DERMA_INFERENCE_KEY
        sync: false
''', encoding="utf-8")
    (out / "model_info.json").write_text(json.dumps({"dataset": "HAM10000, doi:10.7910/DVN/DBW86T", "license": "CC BY-NC 4.0 (non-commercial)", "model": meta}, indent=2), encoding="utf-8")
    zpath = Path(a.out) / "dermavision-inference.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(out))
    size = (out / "models" / model.name).stat().st_size / 1e6
    print(f"bundle: {zpath}\nmodel file: {size:.1f} MB" + ("  (over 25 MB: push with git, not the browser)" if size > 25 else ""))


if __name__ == "__main__":
    main()
