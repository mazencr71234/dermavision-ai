# Running DermaVision AI locally

## Requirements
Python 3.10+ (developed on 3.12), ~6 GB free disk for PyTorch, optional GPU. Node.js is only needed for the optional UI test.

## 1. Environment and dependencies
```bash
./setup.sh cpu        # or: ./setup.sh cuda   (Windows: setup.bat)
```
This creates `.venv`, installs PyTorch (CPU build) and `requirements.txt`, and copies `.env.example` to `.env`.

## 1b. API keys and `.env` (Windows, Linux, macOS)
`setup.bat` / `setup.sh` copy `.env.example` to `.env`. Open `.env` in any editor and fill only what you need, e.g. `ANTHROPIC_API_KEY=your-key` (no quotes or spaces required). The application loads `.env` itself at start-up (`config/env.py`: UTF-8, quotes, comments, Windows line endings), so `run.bat` and `run.sh` need no special handling. Variables already set in your real environment take precedence; empty values are ignored. `.env` is git-ignored; `.env.example` must stay free of secrets (a test enforces this, and also scans the tree for key-like strings).

## 2. Start the app
```bash
./run.sh              # Windows: run.bat       -> http://localhost:8000
```
The page works immediately. Until models are trained the UI says so and shows **no predictions**; the Processing Journey and Lab still run on your image.

## 3a. One-command data preparation (recommended)
```bash
python scripts/prepare_data.py            # tries every step for real and records the outcome in outputs/reports/data_preparation_status.json
python scripts/probe_sources.py           # shows which sources THIS machine can reach (outputs/reports/source_access.json)
```
Steps: official IMA++ metadata (GitHub, pinned commit, SHA-256 provenance) -> HAM10000 (Dataverse; `--source kaggle` alternative in `download_data.py`) -> IMA++ masks (Zenodo `segs.zip`, every mask verified against the official `mask_md5`) -> ISIC original images (14,967 ids from the official list, image size checked against metadata) -> catalog (`data/derma.db`: images, masks, annotators, QA flags, licences, provenance, audits, splits, leakage check). A failing step never stops the others and never creates substitute data.

## 3. Data, step by step (needs internet and, for some sources, accounts)
```bash
python scripts/download_data.py ham10000 [--source kaggle]
python scripts/download_data.py imapp
python scripts/download_data.py isic --ids-from data/raw/imapp/seg_metadata.csv
python scripts/download_data.py check
python scripts/audit_datasets.py ham10000
python scripts/audit_datasets.py imapp --masks data/raw/imapp --images data/raw/isic_images
```
Outputs: `outputs/reports/dataset/` (audit CSV, statistics, class chart, quality report, leakage check) and `data/metadata/splits/*.csv` (seed 42, grouped by `lesion_id`; near-duplicate images are merged into one group). The script exits with an error if leakage is detected.
Kaggle needs `KAGGLE_USERNAME`/`KAGGLE_KEY` in `.env` or `~/.kaggle/kaggle.json`. BCN20000 is not downloaded or used (postponed until audited).

## 4. Train (full runs need a GPU: see COLAB_TRAINING.md)
```bash
python scripts/train_svm.py --evaluate-test
python scripts/train_efficientnet.py --evaluate-test
python scripts/train_unet.py --evaluate-test
```
Local smoke test (any machine, a few minutes): add `--limit 64` (EfficientNet also `--no-pretrained --epochs-head 1 --epochs-ft 1`). Smoke results are flagged and shown as such in the UI.
Reports land in `outputs/reports/*.json|png`; checkpoints in `models/`.

## 5. RAG knowledge base
For the real multilingual RAG workflow, use the supplied Colab notebook:
`notebooks/DermaVision_RAG_Colab.ipynb`

It mounts Drive, installs/verifies real FAISS and Sentence Transformers without retraining models, discovers existing approved checkpoints, ingests only rights-cleared documents, saves resume checkpoints, and validates Arabic/English Retrieval plus citations and the API. RAG is not considered complete until `knowledge_base/index/` contains a non-empty FAISS index built with the multilingual Sentence Transformer.

For a local run after dependencies/model cache are available:
```bash
python scripts/rag_ingest.py --resume
```
The default embedder is `paraphrase-multilingual-MiniLM-L12-v2`. Do not use `--embedder hashing` as a substitute for bilingual semantic retrieval. The Anthropic answer-generation step is optional; without `ANTHROPIC_API_KEY`, the assistant can return retrieved passages in extractive mode.

## 6. Command-line prediction and tests
```bash
python scripts/predict.py image.jpg
python -m pytest -q                                   # 50 tests
cd tests/ui && npm install && cd ../.. && python -m pytest tests/test_ui.py   # headless UI test (jsdom)
# optional real-browser audit (Chrome/Edge): every page x en/ar x light/dark x desktop/mobile, text contrast, overflow, stray text
cd tests/ui && npm install puppeteer-core && CHROME_PATH="C:\Program Files\Google\Chrome\Application\chrome.exe" node visual_audit.js http://localhost:8000 <analysisId> shots --shots
```

## Troubleshooting
| Problem | Fix |
|---|---|
| `libcublasLt ... not found` when importing torch | install the full `torch` wheel or the CPU wheel (`./setup.sh cpu`) |
| Fonts look wrong | the two brand fonts are bundled in `ui/fonts` (SIL OFL) and need no internet; hard-refresh (Ctrl+F5) after updating |
| "Could not download ImageNet weights" | no network: use `--weights-file` or `--no-pretrained` (smoke only) |
| Assistant says knowledge base not built | run `python scripts/rag_ingest.py` |
| Leakage detected | open `outputs/reports/dataset/leakage_check.json`; never edit split files by hand |
| Out of memory in training | lower `--batch` (and `--size` for U-Net) |

## API (FastAPI, docs at /docs)
`GET /api/status` · `POST /api/analyze` · `GET /api/analyses[/id[/files/name]]` · `DELETE /api/analyses/id` · `POST /api/chat` · `GET /api/metrics`
