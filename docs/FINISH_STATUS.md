# DermaVision AI: status, 24 December 2026 (replaces the "no models" statements in FINAL_EXECUTION_REPORT_AR.md)

| Item | State |
|---|---|
| SVM | Trained on real HAM10000 (ISIC 2018 Task 3). Included in models/. Test metrics reproduced from the cached real test features: macro-F1 0.3795, identical confusion matrix. It never predicts DF correctly (recall 0). |
| EfficientNetB0 | Trained. Weights are in Google Drive (DermaVision/models). Report: macro-F1 0.7164, balanced accuracy 0.7134. Not yet re-run outside training. |
| RAG index | Not built yet |
| End-to-end test on real images | Not run yet |
| U-Net | Disabled; no weights, and IMA++ mask licence (CC BY-NC-ND) is unresolved |
| Tests | 92 passed, 1 skipped (synthetic fixtures; code checks only) |

To finish: open DermaVision_Finish.ipynb in Colab and Run all. It writes DermaVision/final_report.json and DermaVision/DermaVision_AI_Final.zip
(DermaVision_AI_INCOMPLETE.zip if any stage fails).

Run locally: activate the venv, then `pip install -r requirements.txt` and `pip install -r requirements-models.txt`, then `run.bat`.
Research and education only; not a medical diagnosis. Model and data are CC BY-NC (non-commercial).
