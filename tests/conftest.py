import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Isolate every test run from real models/outputs/knowledge base.
_tmp = Path(tempfile.mkdtemp(prefix="derma_test_"))
os.environ["DERMA_NO_DOTENV"] = "1"   # a developer's real .env must never leak into tests
os.environ["DERMA_MODELS"] = str(_tmp / "models")
os.environ["DERMA_OUTPUTS"] = str(_tmp / "outputs")
os.environ["DERMA_DATA"] = str(_tmp / "data")
os.environ["DERMA_KB"] = str(_tmp / "kb")
for _var in ("DERMA_RAW", "DERMA_CACHE", "DERMA_INFERENCE_URL", "DERMA_INFERENCE_KEY", "ANTHROPIC_API_KEY"):
    os.environ.pop(_var, None)
