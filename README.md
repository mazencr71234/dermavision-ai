---
title: DermaVision AI
emoji: 🔬
colorFrom: teal
colorTo: green
sdk: docker
app_port: 8000
pinned: false
---

# DermaVision AI – Intelligent Skin Lesion Analysis System
Research and educational prototype for **dermoscopic** skin-lesion images. Not a medical device; no diagnosis; model confidence is not a clinical probability.

Pipeline: Welcome Page (`/`) → Dashboard (`/app`) → Upload → Validation → Pre-processing → Model inference (`EfficientNetB0`, `SVM`, `U-Net` enabled by default) → Results → Interactive Processing Journey → Evidence-grounded bilingual RAG assistant (no API key required). Arabic/English (RTL/LTR), light/dark themes.

## Quick start
```bash
./setup.sh cpu && ./run.sh        # http://localhost:8000   (Windows: setup.bat, run.bat)
```
Honest by design: missing model checkpoints produce **no prediction**, the RAG assistant returns `no_index` until a real licensed knowledge base is built, metrics pages read only real report files, and the assistant never answers without retrieved sources. The delivered archive does not currently contain trained SVM/EfficientNet weights or medical RAG documents/index.

## Guides
- `docs/LOCAL_GUIDE.md` – install, data, training, RAG, tests, troubleshooting
- `docs/FINAL_SETUP_GUIDE_AR.md` – Arabic launch instructions and current artifact status
- `notebooks/DermaVision_Colab_Finalizer.ipynb` – main resumable workflow: find/reuse datasets and valid checkpoints, conditionally acquire HAM10000, train only missing classifiers when resources allow, re-evaluate current checkpoints, build real licensed RAG, test API with a real held-out image, and package reports. It was syntax-validated here; it must be run in Colab.
- `notebooks/DermaVision_RAG_Colab.ipynb` – RAG-only workflow retained for focused ingestion and retrieval validation.
- `scripts/evaluate_existing_models.py` – evaluates stored non-smoke checkpoints on the untouched test split and binds metrics to checkpoint/test-file SHA-256 hashes.
- `docs/COLAB_TRAINING.md` + `notebooks/colab_training.ipynb` – legacy model-training workflow; do not run unless a separate training task is approved
- `PROJECT_IMPLEMENTATION_PLAN.md` – architecture and decisions
- `IMPLEMENTATION_STATUS.md` – exactly what is done, tested, run on real data, or still needed
- `docs/S5_PLACEHOLDER.md` – S5 is intentionally not invented

## Layout
`config/` settings · `src/{preprocessing,morphology,features,segmentation,classification,evaluation,rag,journey,data,api}` · `scripts/` CLIs · `ui/` frontend · `models/` checkpoints · `knowledge_base/` sources + index · `outputs/` reports and sessions · `tests/` (65 tests + real-browser audit) · `docs/` · `notebooks/`

Data licences: see `docs/DATASET_LICENSE_REVIEW_AR.md`. The downloader enforces per-image ISIC licence filtering; IMA++ masks are not auto-downloaded or used to train U-Net until the CC BY-NC-ND terms receive separate review.
