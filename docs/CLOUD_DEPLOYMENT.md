# Cloud training and deployment (free tiers only)

## Cost audit (checked 23 December 2026)
| Service | Use | Cost / card | Limit |
|---|---|---|---|
| Harvard Dataverse | HAM10000 | free | CC BY-NC 4.0: non-commercial only |
| Colab free | training | free, no card | GPU not guaranteed; 12 h maximum |
| Google Drive | models, checkpoints | 15 GB free | shared with Gmail and Photos |
| GitHub private repo | deploy bundle | free | 25 MB per file in the browser |
| Render free web service | inference API | free, no card reported | 512 MB, 0.1 CPU, sleeps after 15 min idle, 750 h/month |
| Hugging Face Spaces | not used | Docker/Gradio need PRO | |

If any page asks for a payment method or upgrade, stop and do not continue.

## What you do
1. On your PC, in the project folder: `python scripts\make_colab_zip.py`
2. Upload `DermaVision-code.zip` to the top of My Drive (under 2 MB; no images, no `.env`).
3. Open `notebooks/colab_training.ipynb` in Colab (File > Upload notebook), then Runtime > Run all. Approve the Google Drive access prompt.
4. When it finishes, download `My Drive/DermaVision/export/dermavision-inference.zip` and extract it.
5. Create a **private** GitHub repository and upload the extracted contents (`render.yaml` at the top level).
6. In Render: New > Web Service > connect that repository. Choose instance type **Free**.
   Build: `pip install -r requirements.txt`. Start: `uvicorn cloud.app:app --host 0.0.0.0 --port $PORT`.
   Environment variables: `PYTHON_VERSION` (copy the value in `render.yaml`) and `DERMA_INFERENCE_KEY` (a long random text you choose).
7. Open `https://<your-service>.onrender.com/health`. Expect `"status": "ready"`.
8. In your project's `.env`:
   ```
   DERMA_INFERENCE_URL=https://<your-service>.onrender.com
   DERMA_INFERENCE_KEY=<the same key>
   ```
9. Start the app with `run.bat` and analyse an image. The SVM card shows the cloud model version.

## Good to know
- The first request after idle takes about a minute. If it fails, try again.
- In cloud mode, uploaded images are sent to your Render service (processed in memory, not saved). Do not upload identifiable patient data.
- EfficientNetB0 and U-Net are not deployed: the free 512 MB server is sized for the SVM. To use a trained `.pt` file, copy it into `models/` on your PC.
- The app's website runs on your PC. This setup does not publish a public website.
- Interrupted training: run the notebook again. EfficientNet continues from the last finished epoch; SVM reuses saved features.
- The model is derived from non-commercial data. Keep the repository private.
- Research and education only. Predictions are not a medical diagnosis.

## If the download is refused
The notebook stops and prints the HTTP status and response. Keep that message. It does not switch to another data source.
