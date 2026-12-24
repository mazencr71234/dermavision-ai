> **IMPORTANT — LEGACY TRAINING NOTE**
> This notebook is a model-training workflow. It may download HAM10000/IMA++ data and train models. Do not run it for the current RAG completion task and do not rerun training if you already have valid SVM/EfficientNet checkpoints. For RAG setup and discovery of existing checkpoints, use `notebooks/DermaVision_RAG_Colab.ipynb`. U-Net/IMA++ remain disabled unless separately approved and supplied with real, verified assets.

# Training on Google Colab (GPU)

Why Colab: EfficientNetB0 and U-Net need a GPU for a realistic run. The local smoke tests only prove the code works.

## Steps
1. Zip this project folder, upload it to Google Drive as `DermaVision-AI/`.
2. Open `notebooks/colab_training.ipynb` in Colab and select **Runtime → GPU**.
3. Run the cells in order. The notebook sets `DERMA_DATA`, `DERMA_OUTPUTS`, `DERMA_MODELS` to Drive folders so downloads, checkpoints and reports survive session resets.
4. Data access:
   - HAM10000: Harvard Dataverse (default) or Kaggle (`kmader/skin-cancer-mnist-ham10000`, needs a Kaggle token).
   - IMA++: its official Zenodo record states CC BY-NC-ND 4.0 for the dataset. Do not download/train U-Net from these masks automatically; review whether the intended training/derivative use is permitted first. The `download_data.py imapp` command is gated by an explicit licence acknowledgement.
   - ISIC original images have per-image contributor licences; the downloader now filters against the official IMA++ image metadata and excludes unknown/missing licences. CC-BY-NC items are non-commercial only.
   - Read each dataset's licence/terms first. HAM10000 on Dataverse is CC BY-NC 4.0.
5. Audit (`audit_datasets.py`) creates the split CSVs and **fails if leakage is found**.
6. Train: SVM (CPU) → EfficientNetB0. `--evaluate-test` scores the held-out test set only once, after model selection on validation. Do not start U-Net training unless the IMA++ mask terms have been reviewed and the use is allowed; U-Net stays disabled by default.
7. Copy `DermaVision-models/*` into the local `models/` folder and `DermaVision-outputs/reports/*` into `outputs/reports/`. The web app then shows the real metrics automatically.

## Useful options
| Script | Option | Meaning |
|---|---|---|
| train_efficientnet.py | `--epochs-head 3 --epochs-ft 12` | stage 1 trains the new head; stage 2 fine-tunes the last blocks at a lower LR |
| train_efficientnet.py | `--weighted-sampler` | balance classes by sampling instead of loss weights |
| train_efficientnet.py | `--weights-file f.pth` | use local ImageNet weights (offline) |
| train_unet.py | `--size 256 --base 32 --epochs 40` | resolution, width, epochs |
| any | `--limit N` | tiny SMOKE TEST; results are flagged `smoke_test: true` everywhere |

Colab free tier: reduce `--batch` if you hit out-of-memory, and keep checkpoints on Drive.
