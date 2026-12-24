# Changes

## Modified files
| File | Why |
|---|---|
| config/settings.py | New RAW / CACHE folders; on your PC, datasets, model caches and temp files go to D:\DermaVision_Environment |
| scripts/download_data.py | Resumable, MD5-checked HAM10000 download; saves the metadata as CSV; skips the unused ISIC2018 test set; `--from-dir` manual install; validation report; one failed ISIC image no longer stops the run |
| scripts/audit_datasets.py | HAM10000 step also registers the data in the catalog (one-time `derma.db.bak`); uses the D: folders |
| scripts/prepare_data.py | Uses the D: folders |
| src/data/ham.py | Reads Dataverse `.tab` / extension-less metadata (the old code accepted `.csv` only) |
| src/classification/svm.py | Parallel feature extraction, faster search, progress output, same decision rule for evaluation and the app, class mapping and preprocessing files |
| src/features/selection.py | Probability estimates can be switched off during the search |
| scripts/train_svm.py | Clear message when splits are missing; per-class results; `--jobs` |
| scripts/train_efficientnet.py | Windows `__main__` guard; 0 workers on Windows; batch 16; (workers need the guard to start) |
| scripts/train_unet.py | Windows `__main__` guard; 0 workers on Windows; D: folders |
| scripts/rag_ingest.py | Runs default PubMed Central searches from sources.yaml; `--no-pmc` |
| knowledge_base/sources.yaml | More NCI / NCBI pages and dermoscopy searches |
| src/api/main.py | The assistant and embedding model are loaded once per index instead of on every question |
| ui/js/pages.js | Untrained models show a short muted note; load errors are shown separately; repeated modality warning removed |
| ui/js/i18n.js | Arabic and English text for the load error |
| notebooks/colab_training.ipynb | Fixed two commands that used wrong arguments or the wrong audit |

## New files
| File | Why |
|---|---|
| tests/test_ham_acquire.py | Tests for resume, Dataverse layout and manual install (synthetic files) |
| CHANGELOG.md | This list |


## Final integration preparation (24 December 2026)

| File / area | Change |
|---|---|
| `notebooks/DermaVision_RAG_Colab.ipynb` | Colab workflow for Drive authorization, project/archive discovery, existing checkpoint discovery (including known ZIP archives), real FAISS and multilingual SBERT validation, resumable license-aware ingestion, bilingual retrieval/Citations, API verification, and persistent artifact packaging. No model training or HAM10000 download. |
| `scripts/rag_ingest.py` | Resume/checkpoint ingestion and source fingerprinting retained and validated through a local CLI regression test. |
| `run.bat`, `run.sh` | Single-command startup; environment setup runs only on first launch; loopback-only server and port preflight. |
| `models/README.md` | Expected verified checkpoint names, seven-class order, and explicit U-Net disabled state. |
| `docs/FINAL_SETUP_GUIDE_AR.md` | Arabic instructions for setup, Colab RAG, model artifacts, and verified limitations. |
| `docs/LOCAL_GUIDE.md`, `docs/COLAB_TRAINING.md`, `README.md`, `SUBMISSION_STATUS.md` | Updated to distinguish RAG setup notebook from legacy training notebook and to state the actual missing artifacts. |
| `tests/test_scripts.py` | Ingestion CLI test now explicitly exercises `--resume` and verifies checkpoint skip without duplicate chunks. |

The frontend directory `ui/` was not modified. No models were retrained, no HAM10000/IMA++ data was downloaded, and U-Net remained disabled.


## 2026-12-24 — Finalizer and dataset-rights hardening

- Added `DermaVision_Colab_Finalizer.ipynb` with conditional HAM10000 acquisition, grouped-split audit, training only for missing models, checkpoint-bound held-out evaluation, RAG build/resume, real-image API validation when available, and durable Drive packaging.
- Added `scripts/evaluate_existing_models.py` to evaluate existing non-smoke checkpoints without retraining and bind metrics to checkpoint/test-split SHA-256 hashes.
- Filtered ISIC image downloads by explicit per-image licence metadata; unknown licence IDs are skipped. IMA++ mask downloads now require an explicit acknowledgement flag and are no longer part of the default preparation route.
- Updated provenance/catalog records for the IMA++ CC BY-NC-ND 4.0 mask licence; U-Net remains disabled.
- Added 20 passing regression tests for CV/image processing and licence-aware acquisition; broader current final batches recorded separately in `SUBMISSION_STATUS.md`.
