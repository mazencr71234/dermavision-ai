"""Minimal, dependency-free `.env` loader. Works identically on Windows, Linux and macOS.

Rules: UTF-8 (BOM tolerated), CRLF tolerated, `#` comments, `export KEY=...`, single/double quotes, inline ` # comment`
for unquoted values. Variables that are already set in the real environment are NOT overridden, and empty values are
ignored (so `ANTHROPIC_API_KEY=` in .env.example never creates a fake "configured" state). Set DERMA_NO_DOTENV=1 to skip.
The file is never printed or logged."""
from __future__ import annotations
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def parse_env(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in text.lstrip("\ufeff").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if not _KEY.match(k):
            continue
        if len(v) >= 2 and v[0] in "\"'" and v[-1] == v[0]:
            v = v[1:-1]
        else:
            v = re.split(r"\s+#", v, maxsplit=1)[0].strip()
        if v:
            out[k] = v
    return out


def load_env(path: Path | None = None, override: bool = False) -> list[str]:
    """Load variables into os.environ. Returns the NAMES that were set (never the values)."""
    if os.getenv("DERMA_NO_DOTENV"):
        return []
    p = Path(path) if path else ROOT / ".env"
    if not p.is_file():
        return []
    set_names = []
    for k, v in parse_env(p.read_text(encoding="utf-8")).items():
        if override or not os.environ.get(k):
            os.environ[k] = v
            set_names.append(k)
    return set_names
