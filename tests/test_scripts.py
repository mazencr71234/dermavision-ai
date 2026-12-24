"""Runs the real command-line scripts end to end on tiny SYNTHETIC data (smoke tests; numbers are meaningless)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from tests.synth_data import make_ham, make_imapp

ROOT = Path(__file__).resolve().parents[1]


def run(args, env, timeout=250):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, env={**os.environ, **env, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, f"{args}\n{r.stdout[-1500:]}\n{r.stderr[-2500:]}"
    return r.stdout


@pytest.fixture()
def env(tmp_path):
    return {"DERMA_DATA": str(tmp_path / "data"), "DERMA_OUTPUTS": str(tmp_path / "out"), "DERMA_MODELS": str(tmp_path / "models"), "DERMA_KB": str(tmp_path / "kb"), "DERMA_ENABLE_UNET": "1"}


def test_dataset_scripts_and_training_clis(tmp_path, env):
    make_ham(tmp_path / "ham", n_lesions=50)
    out = run(["scripts/audit_datasets.py", "ham10000", "--root", str(tmp_path / "ham")], env)
    assert '"leakage_free": true' in out
    rep = Path(env["DERMA_OUTPUTS"]) / "reports" / "dataset"
    assert (rep / "dataset_audit_report.csv").exists() and (rep / "leakage_check.json").exists()
    run(["scripts/train_svm.py", "--limit", "40", "--evaluate-test"], env)
    assert json.loads((Path(env["DERMA_OUTPUTS"]) / "reports" / "svm_metrics.json").read_text(encoding="utf-8"))["smoke_test"] is True
    run(["scripts/train_efficientnet.py", "--limit", "24", "--epochs-head", "1", "--epochs-ft", "1", "--no-pretrained", "--workers", "0", "--batch", "8"], env)
    assert (Path(env["DERMA_MODELS"]) / "efficientnet_b0_ham10000.pt").exists()
    make_imapp(tmp_path / "masks", tmp_path / "imgs", n=14)
    run(["scripts/audit_datasets.py", "imapp", "--masks", str(tmp_path / "masks"), "--images", str(tmp_path / "imgs")], env)
    run(["scripts/train_unet.py", "--limit", "8", "--epochs", "1", "--base", "8", "--size", "64", "--workers", "0", "--batch", "4", "--evaluate-test"], env)
    rep_u = json.loads((Path(env["DERMA_OUTPUTS"]) / "reports" / "unet_metrics.json").read_text(encoding="utf-8"))
    assert rep_u["smoke_test"] and "vs_each_annotator" in rep_u["test"]
    img = next((tmp_path / "ham").rglob("*.jpg"))
    pred = json.loads(run(["scripts/predict.py", str(img)], env)[run(["scripts/predict.py", str(img)], env).index("{"):])
    assert pred["predictions"]["unet"]["mask"] and pred["predictions"]["svm"]["smoke_test"]


def test_rag_ingest_cli_offline_local_docs_then_chat(tmp_path, env):
    kb = Path(env["DERMA_KB"]); (kb / "local").mkdir(parents=True)
    (kb / "local" / "note.txt").write_text("\n\n".join(["## Test document", "Dermoscopy magnifies the skin surface so that pigment structures can be examined without cutting the skin. " * 3]), encoding="utf-8")
    (kb / "local" / "note.meta.json").write_text(json.dumps({"title": "Test note", "publisher": "Test", "url": "http://example.test/n", "reviewed_for_ingestion": True, "license": "CC BY 4.0"}), encoding="utf-8")
    out = run(["scripts/rag_ingest.py", "--embedder", "hashing"], env)
    assert "index saved" in out
    from src.rag.assistant import RagAssistant
    os.environ.pop("ANTHROPIC_API_KEY", None)
    r = RagAssistant(kb / "index").ask("How does dermoscopy examine the skin surface?")
    assert r["mode"] == "extractive" and r["citations"][0]["title"] == "Test note"
    out2 = run(["scripts/rag_ingest.py", "--embedder", "hashing", "--resume"], env)  # explicit checkpoint resume must not duplicate
    assert "new this run: 0" in out2
    latest_report = json.loads((kb / "ingest_report.json").read_text(encoding="utf-8"))
    assert latest_report["sources"]["local-note"]["status"] == "skipped_resume"
    chunks = pd.read_json(kb / "index" / "chunks.jsonl", lines=True)
    assert len(chunks) == len(chunks.drop_duplicates("hash"))
