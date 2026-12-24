#!/usr/bin/env python
"""Finish DermaVision in Colab: restore models, build the licensed RAG index, re-evaluate on real test images,
test the running app and package everything. Every stage is recorded; COMPLETE is true only if all pass.
  python scripts/colab_finalize.py --drive /content/drive/MyDrive/DermaVision"""
import argparse, json, os, shutil, subprocess, sys, time, traceback, zipfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--drive", required=True); ap.add_argument("--only", nargs="*")
A = ap.parse_args()
DRIVE = Path(A.drive); FINAL = DRIVE / "final"; REPORTS = FINAL / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
ENV = {**os.environ, "DERMA_NO_DOTENV": "1", "DERMA_RAW": os.getenv("DERMA_RAW", "/content/ham/raw"),
       "DERMA_MODELS": str(ROOT / "models"), "DERMA_KB": str(DRIVE / "knowledge_base"), "DERMA_OUTPUTS": str(ROOT / "outputs"),
       "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(ROOT)}
for k in ("DERMA_DATA", "DERMA_INFERENCE_URL", "ANTHROPIC_API_KEY"):
    ENV.pop(k, None)
os.environ.update(ENV); sys.path.insert(0, str(ROOT))
MODEL_FILES = ("svm_ham10000.joblib", "efficientnet_b0_ham10000.pt")
report = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": {}, "COMPLETE": False}


def run(*args, env=None):
    print("$", " ".join(args), flush=True)
    p = subprocess.Popen([sys.executable, *args], cwd=ROOT, env=env or ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for line in p.stdout:
        print(line, end="", flush=True); tail = (tail + [line])[-25:]
    if p.wait():
        raise RuntimeError("".join(tail))


def save():
    (REPORTS / "final_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def stage(name, fn, needs=()):
    if A.only and name not in A.only:
        return
    bad = [n for n in needs if report["stages"].get(n, {}).get("status") != "ok"]
    if bad:
        report["stages"][name] = {"status": "not_run", "reason": f"needs {bad}"}
    else:
        print(f"\n=== {name} ===", flush=True)
        try:
            report["stages"][name] = {"status": "ok", **(fn() or {})}
        except BaseException as e:
            traceback.print_exc()
            report["stages"][name] = {"status": "failed", "error": str(e)[-2500:]}
    print(name, "->", report["stages"][name]["status"], flush=True)
    save()


def models():
    import joblib, torch
    from config.settings import HAM_CLASSES
    from src.data.integrity import md5
    (ROOT / "models").mkdir(exist_ok=True)
    info = {}
    for n in MODEL_FILES:
        shutil.copy2(DRIVE / "models" / n, ROOT / "models" / n)
    for extra in ("svm_class_mapping.json", "svm_preprocessing.json"):
        shutil.copy2(DRIVE / "models" / extra, ROOT / "models" / extra)
    b = joblib.load(ROOT / "models" / MODEL_FILES[0])
    c = torch.load(ROOT / "models" / MODEL_FILES[1], map_location="cpu", weights_only=False)
    for name, classes, meta in (("svm", b["classes"], b["meta"]), ("efficientnet", c["classes"], c["meta"])):
        if list(classes) != HAM_CLASSES or meta.get("smoke_test", True):
            raise RuntimeError(f"{name}: wrong class order or smoke-test model")
        info[name] = {"classes": list(classes)}
    info["md5"] = {n: md5(ROOT / "models" / n) for n in MODEL_FILES}
    return info


def tests():
    run("-m", "pytest", "-q", "-p", "no:cacheprovider", env={k: v for k, v in ENV.items() if not k.startswith("DERMA_")})
    return {"note": "synthetic fixtures: code checks only"}


def rag():
    kb_dir = DRIVE / "knowledge_base"; kb_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "knowledge_base/sources.yaml", kb_dir / "sources.yaml")
    run("scripts/rag_ingest.py", "--embedder", "sbert", "--resume", "--pmc-max", "12", "--http-timeout", "30", "--http-retries", "3")
    sys.path.insert(0, str(ROOT / "scripts"))
    from rag_ingest import _allows_adaptation_license as allowed
    from src.rag.store import KnowledgeBase
    kb = KnowledgeBase(kb_dir / "index").load()
    docs = {c["source_id"]: c for c in kb.chunks}
    bad = [s for s, c in docs.items() if not (allowed(c.get("license", "")) or c.get("license_policy") == "nci_text_reuse")]
    if not kb.chunks or bad or kb.backend != "faiss" or not all(c.get("url") for c in docs.values()):
        raise RuntimeError(f"index check failed: chunks={len(kb.chunks)} backend={kb.backend} unlicensed={bad[:3]}")
    (REPORTS / "rag_sources.json").write_text(json.dumps([{k: c.get(k) for k in ("source_id", "title", "publisher", "url", "license", "authors", "year", "doi")} for c in docs.values()], indent=2, ensure_ascii=False), encoding="utf-8")
    return {"documents": len(docs), "chunks": len(kb.chunks), "embedder": kb.manifest.get("embedder"), "backend": kb.backend}


def data():
    import pandas as pd
    run("scripts/download_isic_ham.py", "--pin", str(DRIVE / "provenance/isic_sha256.json"))
    db = ROOT / "data/derma.db"; keep = db.read_bytes() if db.exists() else None
    try:
        run("scripts/audit_datasets.py", "ham10000")
    finally:
        if keep is not None:
            db.write_bytes(keep)          # the shipped database must not keep Colab image paths
    new = pd.read_csv(ROOT / "data/metadata/splits/ham10000_test.csv")
    old = pd.read_csv(DRIVE / "provenance/ham10000_test.csv")
    if set(new.image_id) != set(old.image_id):
        raise RuntimeError("regenerated test split differs from the one used in training")
    return {"test_images": len(new), "same_test_split_as_training": True}


def evaluate():
    run("scripts/evaluate_existing_models.py", "--model", "all", "--reports-dir", str(REPORTS))
    out = {}
    for k in ("svm", "efficientnet"):
        now = json.loads((REPORTS / f"{k}_metrics.json").read_text())
        then = json.loads((DRIVE / "outputs/reports" / f"{k}_metrics.json").read_text())["test"]
        if abs(now["macro_f1"] - then["macro_f1"]) > 0.005:
            raise RuntimeError(f"{k}: macro-F1 {now['macro_f1']:.4f} does not match training report {then['macro_f1']:.4f}")
        out[k] = {m: round(now[m], 4) for m in ("macro_f1", "balanced_accuracy", "accuracy")}
        shutil.copy2(REPORTS / f"{k}_metrics.json", ROOT / "outputs/reports" / f"{k}_metrics.json")
        shutil.copy2(REPORTS / f"{k}_confusion_test.png", ROOT / "outputs/reports" / f"{k}_confusion_test.png")
    return out


def app():
    import pandas as pd, requests
    base = "http://127.0.0.1:8765"

    def server():
        log = open(REPORTS / "server.log", "a")
        p = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.api.main:app", "--port", "8765"], cwd=ROOT, env=ENV, stdout=log, stderr=log)
        for _ in range(90):
            try:
                if requests.get(base + "/api/health", timeout=2).ok:
                    return p
            except requests.RequestException:
                time.sleep(1)
        p.kill(); raise RuntimeError("server did not start; see server.log")

    def analyze(path):
        with open(path, "rb") as f:
            r = requests.post(base + "/api/analyze", files={"file": (Path(path).name, f, "image/jpeg")}, timeout=600)
        r.raise_for_status(); return r.json()

    test = pd.read_csv(ROOT / "data/metadata/splits/ham10000_test.csv")
    sample = test.groupby("dx").head(1)          # one real held-out image per class
    out = {"images": [], "chat": {}, "invalid": {}}
    p = server()
    try:
        if "text/html" not in requests.get(base + "/", timeout=30).headers.get("content-type", ""):
            raise RuntimeError("frontend not served")
        for row in sample.itertuples():
            j = analyze(row.path); pr = j["predictions"]; item = {"image_id": row.image_id, "true": row.dx}
            for m in ("svm", "efficientnet"):
                q = pr[m]
                if not q.get("available") or q.get("smoke_test") or abs(sum(q["probabilities"].values()) - 1) > 0.01:
                    raise RuntimeError(f"{m} prediction invalid: {q}")
                item[m] = q["label"]
            item["response_keys"] = sorted(j)
            out["images"].append(item)
        for name, blob, mime in (("not_an_image", b"hello", "image/jpeg"), ("empty", b"", "image/png")):
            r = requests.post(base + "/api/analyze", files={"file": (name + ".jpg", blob, mime)}, timeout=60)
            out["invalid"][name] = r.status_code
            if not 400 <= r.status_code < 500:
                raise RuntimeError(f"invalid input {name} returned {r.status_code}")
        allowed_urls = {s["url"] for s in json.loads((REPORTS / "rag_sources.json").read_text())}
        for lang, q in (("en", "What are the dermoscopic features of melanoma?"), ("en2", "How is basal cell carcinoma recognised on dermoscopy?"),
                        ("ar", "ما هي علامات الميلانوما في الفحص بالمنظار الجلدي؟"), ("off_topic", "How do I repair a car engine?")):
            r = requests.post(base + "/api/chat", json={"question": q}, timeout=600); r.raise_for_status(); j = r.json()
            out["chat"][lang] = {"mode": j["mode"], "citations": [{"title": c.get("title"), "url": c.get("url")} for c in j["citations"]]}
            if lang != "off_topic" and (not j["citations"] or not {c.get("url") for c in j["citations"]} <= allowed_urls):
                raise RuntimeError(f"no traceable citations for {lang}: {j['mode']} {j.get('detail', '')}")
        p.terminate(); p.wait(); p = server()                       # restart: models and index reload from disk
        again = analyze(sample.iloc[0].path)["predictions"]
        if again["svm"]["label"] != out["images"][0]["svm"] or again["efficientnet"]["label"] != out["images"][0]["efficientnet"]:
            raise RuntimeError("predictions changed after restart")
        out["restart"] = "ok"
    finally:
        p.terminate()
    (REPORTS / "end_to_end.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"images_tested": len(out["images"]), "invalid_inputs": out["invalid"], "chat_modes": {k: v["mode"] for k, v in out["chat"].items()},
            "off_topic_citations": len(out["chat"]["off_topic"]["citations"])}


def package():
    pins = ("numpy", "scipy", "scikit-learn", "scikit-image", "joblib", "torch", "torchvision", "faiss-cpu", "sentence-transformers")
    lines = []
    for n in pins:
        try:
            lines.append(f"{n}=={version(n).split('+')[0]}\n")
        except PackageNotFoundError:
            pass
    (ROOT / "requirements-models.txt").write_text("".join(lines), encoding="utf-8")
    ok = all(v["status"] == "ok" for k, v in report["stages"].items()) and len(report["stages"]) >= 6
    name = "DermaVision_AI_Final.zip" if ok else "DermaVision_AI_INCOMPLETE.zip"
    skip = {"__pycache__", ".pytest_cache", "sessions", "splits", "PIP_CACHE_DIR", "TEMP", "TMP"}
    tmp = Path("/tmp") / name
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for base, prefix in ((ROOT, ""), (DRIVE / "knowledge_base", "knowledge_base/"), (REPORTS, "outputs/reports/final/")):
            for f in base.rglob("*"):
                rel = f.relative_to(base)
                if not f.is_file() or skip & set(rel.parts) or f.name == ".env" or f.suffix in {".zip", ".tmp", ".bak"}:
                    continue
                if base == ROOT and (rel.parts[0] == "knowledge_base" or rel.parts[:3] == ("outputs", "reports", "final")):
                    continue
                z.write(f, prefix + str(rel))
    shutil.copy2(tmp, DRIVE / name)
    return {"zip": name, "MB": round(tmp.stat().st_size / 1e6, 1)}


stage("models", models)
stage("tests", tests)
stage("rag", rag)
stage("data", data)
stage("evaluate", evaluate, needs=("models", "data"))
stage("app", app, needs=("models", "data", "rag"))
stages = report["stages"]
report["COMPLETE"] = len(stages) == 6 and all(v["status"] == "ok" for v in stages.values())
save()
stage("package", package)
report["COMPLETE"] = report["COMPLETE"] and report["stages"].get("package", {}).get("status") == "ok"
save()
shutil.copy2(REPORTS / "final_report.json", DRIVE / "final_report.json")
print("\nCOMPLETE:", report["COMPLETE"])
for k, v in report["stages"].items():
    print(f"  {k}: {v['status']}")
