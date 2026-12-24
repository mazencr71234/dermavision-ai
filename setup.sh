#!/usr/bin/env bash
# One-time setup: project-local virtual environment + dependencies.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ ! -x .venv/bin/python ]]; then
  "$PYTHON_BIN" -m venv .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip
if [[ "${1:-cpu}" == "cpu" ]]; then
  python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
elif [[ "${1:-cpu}" == "cuda" ]]; then
  python -m pip install torch torchvision
else
  echo "Usage: ./setup.sh [cpu|cuda]" >&2
  exit 2
fi
python -m pip install -r requirements.txt
[ -f .env ] || cp .env.example .env
mkdir -p models
[ -f models/README.md ] || cat > models/README.md <<'EOF'
Place verified SVM and EfficientNet checkpoints here. U-Net is disabled by default.
Expected files: svm_ham10000.joblib and efficientnet_b0_ham10000.pt.
The seven-class order is: akiec, bcc, bkl, df, mel, nv, vasc.
EOF
echo "Setup done. Start the app with ./run.sh"
