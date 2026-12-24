# Implementation Status

## Phase 3 – real data foundation (current phase; order agreed: data -> database -> RAG -> image processing on real images -> training -> UI/Landing)
Executed on the build machine: outbound network reaches **only PyPI, npm, GitHub (raw / git) and Ubuntu mirrors**. `scripts/probe_sources.py` result (stored in `outputs/reports/source_access.json`):
Harvard Dataverse, Kaggle, Zenodo, ISIC API, ISIC challenge site, NCBI E-utilities, PMC, NCBI Bookshelf, AAD, NCI, Hugging Face and the PyTorch weight server are all **not reachable** (DNS blocked). No synthetic data was created to replace anything; the synthetic generator added at the start of this turn (`tools/synthetic_dermoscopy.py`) is **not used** by any dataset, evaluation or result.

### Dataset report
| | HAM10000 (classification) | IMA++ (segmentation) |
|---|---|---|
| Official metadata in the project | **no** (only the official list of 10,015 HAM10000 ids from the IMA++ repo; no labels) | **yes, real**: 7 official files, pinned commit, SHA-256 in `data/metadata/imapp/PROVENANCE.json` |
| Images on disk | **0** (Dataverse blocked) | **0 of 14,967** (ISIC API blocked) |
| Masks on disk | n/a | **0 of 22,472** (Zenodo blocked) |
| Metadata-level audit (real numbers) | not possible yet | 14,967 images; 22,472 mask rows = 17,684 human + 2,394 STAPLE + 2,394 majority-vote; 2,394 images with >=2 annotators; 16 annotators; ids consistent across files; all counts equal the authors' published numbers; QA file: 1,191 entries, 59 of them ('Empty mask') refer to masks removed before release, 3 released masks cover the whole image and are excluded as targets |
| Licences | CC BY-NC 4.0 per the Dataverse record (to be verified at download) | per image: CC-0 14,639 / CC-BY-NC 328 (official metadata). Zenodo mask terms must be read before redistributing |
| Lesion / patient ids | `lesion_id` comes with the HAM10000 metadata (needed for the split) | patient_id on 2,078 images, lesion_id on a subset; images without ids are separate groups (limitation: unknown relations cannot be merged) |
| Duplicates | exact (md5) + near (dhash) detection implemented; near-duplicates are merged into one split group | identical-mask check across different images implemented and reported |
| Splits | implemented (group-stratified, seed 42, leakage check) but **cannot run without the real data** | **real splits exist** (metadata-level): train 10,691 / val 2,136 / test 2,140, grouped by patient/lesion, stratified by "has multiple annotators", leakage-free, reproducible |
| Training targets | – | official STAPLE/MV consensus for the 2,394 multi-annotator images, the single usable human mask otherwise; per-annotator masks are kept for separate evaluation |
| Cross-dataset leakage | **verified on ids: IMA++ and HAM10000 share 0 images** (HAM ids 24306-34320; none of IMA++'s ids fall in that range), so U-Net training can never see classification test images |
| Integrity checks ready for the downloads | image readability, md5/dhash, completeness vs the official id list | every mask md5 vs `mask_md5`, image size vs `pixels_x/pixels_y`, mask size vs image size |
| Blocked by | network | network (masks + images) |

### Database
SQLite catalog `data/derma.db` (built by `scripts/build_catalog.py`, linked to the API `/api/datasets` and to the Model Performance page): tables datasets, images, masks, splits, audits, provenance. **Currently contains the real IMA++ metadata** (14,967 images, 22,472 masks, splits, 53 audit rows, 7 provenance rows). File-level flags (`file_present`, `md5_ok`) stay 0 until a real scan finds files. HAM10000 rows are created by `catalog.load_ham` after a real download. Training scripts read the exported split CSVs (`data/metadata/splits/`); `train_unet.py` attaches file paths to the official splits and refuses to start when no image+mask pairs exist.

### RAG
| Part | State |
|---|---|
| Sources (the agreed ones: AAD ABCDEs, NCI skin, NCBI Bookshelf NBK537131, PubMed Central) | configured; **0 documents fetched, knowledge base empty** (see `knowledge_base/ingest_report.json`: every source `fetch_failed`, DNS blocked) |
| Document acquisition | HTTP fetch with retries + per-source status; PMC open-access full text via the official NCBI E-utilities (`--pmc-query`), JATS XML parser (title, authors, journal, year, DOI, licence, sections; figures/tables/references skipped) |
| Cleaning, Metadata, Dedupe | implemented; a page returning < 150 words is reported `too_little_text` and not ingested |
| Chunking | structure (headings/paragraphs, as agreed) **plus** semantic chunking (sentence-embedding similarity dips, min/max size, headings kept); two chunking bugs found and fixed this turn |
| Embeddings / FAISS | multilingual SBERT (default) or lexical fallback; FAISS flat inner-product index; **no index exists yet** |
| LLM answers + citations | implemented and tested with a fake LLM; needs `ANTHROPIC_API_KEY` |
| Tested | 16 RAG tests (offline; JATS/PMC logic tested with a TEST-ONLY XML fixture and mocked HTTP) |

### Tests this phase
65 tests (was 50): + `test_catalog.py` (9, on the REAL official metadata), `test_rag_acquire.py` (6). Real-browser audit: 72 renders, 0 issues, with the UI reading the real catalog. Faults found and fixed: semantic-chunk boundary on ties, slow first `/api/datasets`, UI test used a fixed wait.

### What the next step needs from you / from a networked machine
`python scripts/prepare_data.py` then `python scripts/rag_ingest.py --pmc-query "dermoscopy" --pmc-max 20` on a machine with normal internet (add `NCBI_EMAIL`/`NCBI_API_KEY` to `.env` if you have them). Image processing on real images, training and evaluation follow only after those files exist. UI/Landing redesign was NOT started in this phase except the dataset panel.

---

Build environment: 1 CPU, 3 GB RAM, no GPU; outbound network = PyPI and npm only (dataset hosts, NCBI, Hugging Face and PyTorch weights are unreachable).
**Nothing in this project has been trained or evaluated on real data. No performance number exists anywhere.**

## Phase 2 – interface review and stability (this update)
| # | Request | Finding (root cause) | Fix | Verified by |
|---|---|---|---|---|
| 1 | `null` on the Assistant page | `pages.js` called `info.replaceChildren(a, cond ? node : null)`. DOM `replaceChildren(null)` inserts the text "null". It showed whenever the knowledge base was not built. My earlier UI test only searched for "undefined". | New `fill()` helper that drops null/false children; call site fixed; checks added so this class of bug is caught | real-browser audit (stray-text check, 144 page renders) + jsdom test |
| 2 | About / Technologies formatting | Technologies was one `.ltr` paragraph of "X و Y و Z": Arabic conjunctions and the full stop were reordered around the English names. The S5 notice mixed directions the same way. | Technologies are now a card of LTR-isolated chips; all Latin runs in Arabic strings are wrapped in Unicode isolates (`t()` in `i18n.js`); commands/paths render as `<code>`; S5 title is one LTR unit | screenshots + jsdom |
| 3 | All 9 pages × 2 languages × 2 themes | Found and fixed: stray hamburger button on desktop (CSS ordering bug); horizontal scroll on mobile Journey (grid min-width); not-executed Journey steps showed a before/after slider of two identical images; dark-mode language switch selector never matched; confusion matrix clipped in narrow cards; first segmentation table lost its header (one `<thead>` node reused); placeholder tables had no headers; "(R, G, B)" rendered reversed in Arabic; results page nested a card in a card; duplicated disclaimer on the Assistant page; reversed `[S1]` in source lines; contrast failures (brand coral as small text on light backgrounds 2.5:1, warn/gold pills 3.5:1) fixed with a darker text-only coral (`--coral-text`, ≥4.9:1) while keeping the brand coral for fills/borders/large text | see edits in `ui/` | real-browser audit |
| 3b | Fonts | Brand fonts came from Google Fonts only (no offline use, external request). Now self-hosted in `ui/fonts` (Plus Jakarta Sans, IBM Plex Sans Arabic; SIL OFL, licence file included) | – | audit checks the right font is actually loaded per language |
| 4 | Files outside `DermaVision-AI` | Only two: `DermaVision-AI.zip` (a byte-identical copy of the folder when checked, now regenerated from the current folder) and the original report PDF in the uploads folder (input, untouched). Inside the folder: Python caches and a half-installed `tests/ui/node_modules` (not referenced by any code: the UI test uses `NODE_PATH`/a complete install only) were removed. Nothing else was deleted. | – | grep for references before deletion |
| 5 | `.env` on Windows | `run.bat` parsed `.env` with a fragile `for /f` loop (breaks on `=`, `#`, quotes, BOM, spaces). Now the app loads `.env` itself (`config/env.py`: UTF-8, BOM, CRLF, quotes, comments, never overrides real env vars, ignores empty values, never logs values). `.env.example` has no secrets, `.env` is git-ignored; a test scans the tree for key-like strings; `/api/status` only returns whether a key exists. `setup.bat` falls back to `py -3`. Windows file I/O now uses explicit UTF-8 (earlier phase). | – | 7 tests in `tests/test_env.py`. **Not run on an actual Windows machine.** |
| 6 | SURF wording | UI/journey said "SURF-style" but the Home status could read as if OpenCV SURF were used when it is installed. | Heading "SURF (S6)", explicit text in both cases; Journey step note says it is the app's own re-implementation even when OpenCV SURF exists; module docstring lists the simplifications vs. the original; report/plan/status already said "SURF-style" | grep of ui/docs/src + audit |
| 7 | Model/RAG states | Verified with no models/no index and with smoke models/QA index: "not trained" cards with no prediction, smoke-test badges + warnings everywhere, "not evaluated" tables with "—", "knowledge base not built" notice, "no API key" extractive mode, LLM-error notice added | – | audit in both environments |
| + | Bugs found while testing the RAG pages | (a) A heading directly followed by text (very common in .md/.txt) swallowed its body, so such documents produced no passages. (b) The last short section of a document could be dropped. | Chunker rewritten with an explicit "has new content" flag; 2 regression tests | `tests/test_rag.py` |

## Verification results
- **Automated tests: 50 passed** (`python -m pytest`; includes API, CLI end-to-end, env, RAG, models smoke tests, jsdom UI test).
- **Real-browser audit** (headless Chromium 158): 9 pages × en/ar × light/dark × desktop(1280)/mobile(390) = 72 renders, run twice (no models/no index, and smoke models + QA index): **0 issues** – no stray "null/undefined", no horizontal overflow, all text ≥ WCAG AA contrast (text nodes and `::before/::after` content), correct brand font loaded, no JS errors or failed requests. Screenshots reviewed by eye for About, Assistant, Results, Performance, Journey (mobile).
- Limits of that audit: Chromium only (not Safari/Firefox/Edge or real phones); contrast is not computed for text over images/gradients; visual review covered a subset of the screenshots, the rest were checked programmatically.

## Component status (unchanged unless noted)
| Component | Implemented | Tested | Run on real data | Needs |
|---|---|---|---|---|
| Validation, S1–S4, SURF-style (S6), Journey, features | yes | yes | no | – |
| S5 | not implemented on purpose | – | – | lecture file |
| Dataset downloaders / audit / split / leakage / consensus masks | yes | helpers + CLI on synthetic data | **no** | internet; downloaders never run against live services |
| SVM, EfficientNetB0, U-Net (train, evaluate, infer, checkpoints) | yes | smoke on synthetic data | **no** | data, GPU, ImageNet weights |
| RAG pipeline + grounded assistant | yes | offline corpus + fake LLM; QA fixture index in browser | **no** | internet for sources and embedding model; `ANTHROPIC_API_KEY` |
| FastAPI backend, 9-page UI (ar/en, RTL/LTR, light/dark) | yes | yes (API, jsdom, real browser) | n/a | – |
| Windows scripts (`setup.bat`, `run.bat`), Colab notebook | yes | notebook and `.bat` files **not executed** | – | a Windows PC / Colab |

## Not done / not verified
- No real dataset downloaded, no real training, no metrics, empty knowledge base, original SURF unavailable.
- Embedding model and LLM never called for real; pretrained weights never loaded.
- `.bat` scripts and Windows behaviour inferred, not run. Real devices and non-Chromium browsers not tested.
- QA environments (smoke models, QA knowledge-base fixture) lived in temporary folders and are **not** part of the delivery.

## Next (data and training phase, as agreed – not started)
1. Run on your machine: `setup.bat`, `run.bat`, check visually.
2. Data scripts → audit (leakage check must pass) → Colab training → copy `models/` and `outputs/reports/` back.
3. `python scripts/rag_ingest.py`, add `ANTHROPIC_API_KEY` to `.env`, review each source's terms.
4. Provide S5 lecture material.
