"""`.env` loading (Windows-safe) and secret hygiene."""
import os
import re
import subprocess
from pathlib import Path

import pytest

from config.env import load_env, parse_env

ROOT = Path(__file__).resolve().parents[1]


def test_parse_variants():
    txt = '\ufeff# c\r\nANTHROPIC_API_KEY="abc 123"\r\nexport LLM_MODEL=claude-x   # inline\r\nEMPTY=\r\nQ=\'single\'\r\nbad line\r\n1BAD=x\r\nURL=http://a/b?c=d#frag\r\n'
    d = parse_env(txt)
    assert d == {"ANTHROPIC_API_KEY": "abc 123", "LLM_MODEL": "claude-x", "Q": "single", "URL": "http://a/b?c=d#frag"}


def test_load_env_does_not_override_and_returns_names_only(tmp_path, monkeypatch):
    f = tmp_path / ".env"; f.write_text("A_KEY=from_file\nB_KEY=from_file\nC_KEY=\n", encoding="utf-8")
    monkeypatch.delenv("DERMA_NO_DOTENV", raising=False); monkeypatch.setenv("A_KEY", "real_env"); monkeypatch.delenv("B_KEY", raising=False); monkeypatch.delenv("C_KEY", raising=False)
    names = load_env(f)
    assert names == ["B_KEY"] and os.environ["A_KEY"] == "real_env" and os.environ["B_KEY"] == "from_file" and "C_KEY" not in os.environ
    monkeypatch.delenv("B_KEY")


def test_utf8_value_roundtrip(tmp_path, monkeypatch):
    f = tmp_path / ".env"; f.write_text("NAME_AR=مرحبا\n", encoding="utf-8")
    monkeypatch.delenv("DERMA_NO_DOTENV", raising=False); monkeypatch.delenv("NAME_AR", raising=False)
    load_env(f); assert os.environ["NAME_AR"] == "مرحبا"; monkeypatch.delenv("NAME_AR")


def test_settings_loads_dotenv_in_fresh_process(tmp_path):
    f = tmp_path / "x.env"; f.write_text("ZZ_TEST_VAR=hello\n", encoding="utf-8")
    code = "import os,sys; sys.path.insert(0,r'%s'); from config.env import load_env; print(load_env(r'%s'), os.environ['ZZ_TEST_VAR'])" % (ROOT, f)
    env = {k: v for k, v in os.environ.items() if k not in ("DERMA_NO_DOTENV", "ZZ_TEST_VAR")}
    out = subprocess.run(["python3", "-c", code], capture_output=True, text=True, env=env).stdout
    assert "['ZZ_TEST_VAR'] hello" in out


def test_gitignore_and_example_are_safe():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in gi and any("models" in l for l in gi) and any("data/raw" in l for l in gi)
    ex = parse_env((ROOT / ".env.example").read_text(encoding="utf-8"))
    assert ex == {"LLM_MODEL": "claude-sonnet-4-6"}, "secret keys in .env.example must stay empty"


def test_no_secrets_in_source_tree():
    pat = re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|AIza[0-9A-Za-z_-]{30,}")
    skip = {"node_modules", "__pycache__", ".pytest_cache", ".venv", "fonts"}
    hits = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and not (set(p.parts) & skip) and p.suffix in {".py", ".js", ".md", ".json", ".yaml", ".yml", ".sh", ".bat", ".html", ".css", ".txt", ".example", ""} and pat.search(p.read_text(encoding="utf-8", errors="ignore"))]
    assert not hits, hits
    assert not (ROOT / ".env").exists() or ".env" in (ROOT / ".gitignore").read_text(encoding="utf-8")


def test_status_never_exposes_key(monkeypatch):
    fake = "sk" + "-ant-" + "unit-test-value-123456"
    monkeypatch.setenv("ANTHROPIC_API_KEY", fake)
    from fastapi.testclient import TestClient
    from src.api import main
    body = TestClient(main.app).get("/api/status").text
    assert fake not in body and '"llm_configured":true' in body.replace(" ", "")
