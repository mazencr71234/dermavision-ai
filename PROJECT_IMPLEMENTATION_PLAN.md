# DermaVision AI – Implementation Plan

Source of truth: `DermaVision_Project_Report.pdf` (63 pages, read in full). This plan only restates what the report decides, and records the technical decisions taken where the report leaves a choice open.

## 1. Understanding
A research/educational platform for **dermoscopic skin-lesion** images (not general dermatology: no eczema, psoriasis, fungal infection, acne). Nine-stage workflow: Upload → Validation → Pre-processing → U-Net segmentation → Feature extraction → Classification (SVM / EfficientNetB0) → Results → Interactive Processing Journey → RAG assistant. Not every technique runs on every image; the **Lab** (educational S1, S2, S4, S6) is separate from the **Final Pipeline** (RGB for EfficientNetB0, handcrafted features for SVM, mask from U-Net).

## 2. Components
| Component | Report ref. | Location |
|---|---|---|
| Validation | §4.3–4.4 | `src/preprocessing/validation.py` |
| S1 basics | §8.1 | `src/preprocessing/basic.py` |
| S2 morphology | §8.2 | `src/morphology/ops.py` |
| S3 features + SVM | §8.3, §9.1 | `src/features/extract.py`, `selection.py`, `src/classification/` |
| S4 edges/corners | §8.4 | `src/features/edges.py` |
| S5 | §8.5 | **Pending lecture material – intentionally not implemented, not invented** |
| S6 SURF | §8.6 | `src/features/surf.py` |
| EfficientNetB0 | §9.2 | `src/classification/` |
| U-Net | §9.3 | `src/segmentation/` |
| Evaluation | §10 | `src/evaluation/` |
| Processing Journey | §11 | `src/journey/recorder.py` |
| RAG | §12 | `src/rag/`, `knowledge_base/` |
| Data audit/splits | §6–7 | `scripts/` |
| UI | §13 | `ui/`, `src/api/` |

## 3. Architecture and stack
Python 3.12; OpenCV, NumPy, scikit-image, scikit-learn (SVM); PyTorch/torchvision (EfficientNetB0, U-Net); PyMuPDF, BeautifulSoup, Sentence-Transformers, FAISS (RAG); LLM via API (key in `.env`).
**Decision D1 – UI stack:** the report *recommends* Streamlit but explicitly says it is not final (§14.7, §22). The brief requires RTL/LTR switching, light/dark themes, an image slider, a stepper and a chat view, plus brand fonts. Chosen: **FastAPI backend + static HTML/CSS/JS frontend** with central i18n dictionaries (ar/en). The report allows React+FastAPI as an alternative.
**Decision D2 – SURF:** OpenCV SURF is patented and not present in this build (tested). A from-scratch SURF-style implementation of the report's seven SURF topics is provided and always labelled "SURF-style".
**Decision D3 – classes:** 7 HAM10000 classes. 9 classes (BCN20000) is not decided in the report; excluded until audited.
**Decision D4 – multi-annotator masks (IMA++):** use per-image consensus (majority vote) for training, and report metrics against both consensus and individual annotators.
**Decision D5 – splits:** group split by `lesion_id` (HAM10000), stratified, seed 42, saved as CSV.

**Decision D6 – SVM shape features:** use a classical Otsu+morphology mask at both train and inference time, so the SVM sees identical feature distributions; the U-Net mask is used for segmentation display and metrics.
**Decision D7 – RAG:** default embedder is multilingual sentence-transformers; a lexical hashing fallback exists for offline use. The LLM only sees retrieved passages; citations are verified; no-source questions are answered "insufficient".
**Decision D8 – selective prediction:** a simple max-probability threshold (0.5) marks results "uncertain". It is a heuristic, not a validated out-of-distribution detector.

## 4. Order of work
1 Analysis/architecture → 2 Setup + backend → 3 Dataset acquisition/audit → 4 Image-processing modules → 5 SVM + EfficientNetB0 → 6 U-Net → 7 RAG → 8 Frontend → 9 Integration → 10 Testing/delivery.

## 5. Risks
Class imbalance; leakage (lesion-level split); multi-annotator masks; compute (CPU-only environment); SURF availability; label compatibility with BCN20000; RAG quality; misinterpretation of confidence.

## 6. External requirements
- **Network access**: HAM10000 (Harvard Dataverse/Kaggle), IMA++ (Zenodo), ISIC images, NCBI/AAD/NCI pages, torchvision pretrained weights, the sentence-transformers model.
- **Kaggle token** or ISIC access if the direct download route is not used.
- **LLM API key** (`ANTHROPIC_API_KEY`) for RAG answer generation.
- **GPU** (Colab or local) for realistic EfficientNetB0 and U-Net training.
