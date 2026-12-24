"""Central configuration: paths, constants, seeds."""
from __future__ import annotations
from dataclasses import dataclass
import os
import tempfile
from pathlib import Path

from config.env import load_env

ROOT = Path(__file__).resolve().parents[1]
load_env()   # reads <project>/.env if present (real environment variables win); see config/env.py
DATA = Path(os.getenv("DERMA_DATA", ROOT / "data"))
MODELS = Path(os.getenv("DERMA_MODELS", ROOT / "models"))
OUTPUTS = Path(os.getenv("DERMA_OUTPUTS", ROOT / "outputs"))
KB = Path(os.getenv("DERMA_KB", ROOT / "knowledge_base"))

# Large downloads and caches go to D: when the project's D: environment exists (C: is kept free). Setting DERMA_DATA or
# DERMA_OUTPUTS (as the tests do) keeps everything inside those folders instead. DERMA_RAW / DERMA_CACHE override both.
BIG_DRIVE = Path(os.getenv("DERMA_BIG_DIR", r"D:\DermaVision_Environment"))
_use_big = os.name == "nt" and BIG_DRIVE.is_dir() and not os.getenv("DERMA_DATA") and not os.getenv("DERMA_OUTPUTS")
RAW = Path(os.getenv("DERMA_RAW") or (BIG_DRIVE / "datasets" if _use_big else DATA / "raw"))
CACHE = Path(os.getenv("DERMA_CACHE") or (BIG_DRIVE / "cache" if _use_big else OUTPUTS / "cache"))
if _use_big:
    for _var, _sub in (("HF_HOME", "huggingface"), ("TORCH_HOME", "torch")):
        os.environ.setdefault(_var, str(CACHE / _sub))
    _tmp = CACHE / "tmp"
    _tmp.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = os.environ["TEMP"] = str(_tmp)
    tempfile.tempdir = None          # make Python re-read TMP/TEMP

SEED = 42
HAM_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD_MB = 15
# U-Net/IMA++ is enabled by default after checkpoint validation. Set DERMA_ENABLE_UNET=0 to disable.
ENABLE_UNET = os.getenv("DERMA_ENABLE_UNET", "1").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Brand:
    deep_teal: str = "#174C4F"
    medical_teal: str = "#2D7775"
    muted_coral: str = "#D98272"
    soft_gold: str = "#D6AE70"
    clinical_ivory: str = "#F6F7F4"
    charcoal: str = "#202E30"


BRAND = Brand()
DISCLAIMER_EN = ("Research and educational prototype. Not a medical device. It does not provide a diagnosis "
                 "and does not replace a dermatologist, clinical examination or histopathology. "
                 "Model confidence is not a clinical probability.")
DISCLAIMER_AR = ("نموذج بحثي وتعليمي وليس جهازًا طبيًا. لا يقدم تشخيصًا ولا يحل محل طبيب الجلدية أو الفحص السريري "
                 "أو الفحص النسيجي. درجة ثقة النموذج ليست احتمالًا سريريًا.")
