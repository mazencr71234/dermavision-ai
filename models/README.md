# Model checkpoints

The application recognizes these optional, verified checkpoints:

- `svm_ham10000.joblib`
- `efficientnet_b0_ham10000.pt`

The exact seven-class order is:

`akiec, bcc, bkl, df, mel, nv, vasc`

The current delivered project archive did not contain either trained checkpoint. The application therefore reports the corresponding classifier as `not_trained` and does not invent predictions. Place only the original, previously trained, non-smoke checkpoints in this directory after verifying their class mapping and provenance.

U-Net is intentionally disabled by default (`DERMA_ENABLE_UNET=0`). Do not enable it unless a genuine, compatible IMA++ checkpoint and verified image/mask dataset are available.

No model is trained by the setup scripts or by `notebooks/DermaVision_RAG_Colab.ipynb`.
