# Brain Tumor MRI Classifier

Student project. **Not a medical device.** Classifies a brain MRI slice as
glioma, meningioma, notumor or pituitary using a Swin-Tiny transformer (PyTorch),
with Grad-CAM heatmaps, a FastAPI backend and a React frontend.

Dataset: [Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).

## Structure
```
ml/        data.py models.py train.py evaluate.py gradcam.py predict.py
backend/   main.py (FastAPI), explain.py (Gemini, Grok fallback)
frontend/  React + Vite app
tests/     API tests
split.csv  the train/val/test split (kept in git so everyone uses the same one)
outputs/   models, logs, results (not in git)
```

## Setup
```powershell
pip install -r requirements.txt
```
Kaggle credentials are needed once for the download (`~/.kaggle/kaggle.json`, or the
`KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables). A GPU is strongly advised for training.

## Run
```powershell
python -m ml.data                         # download, find duplicates, create split.csv (never overwritten)
python -m ml.train --model swin_t         # add --resume after an interruption, --smoke-test for a quick check
python -m ml.train --model resnet50       # optional baseline
python -m ml.evaluate --model swin_t      # TEST SET, once per model (refuses to rerun without --force)
```
Outputs go to `outputs/<model>/`: `best.pt`, `last.pt`, `history.json`, `metrics.json`,
`predictions_<model>.csv`, `confusion_matrix.png`, `training_curves.png`, `gradcam_examples.png`.
When both models have predictions, `outputs/comparison.csv` is written.

### Backend
```powershell
copy .env.example .env                    # add GEMINI_API_KEY (and optionally XAI_API_KEY)
uvicorn backend.main:app --port 8000
pytest -q                                 # API tests (use an untrained model; they test plumbing, not accuracy)
```
- `GET /health`
- `GET /metrics`: the measured test results of the loaded model (used by the web page, no numbers are hard-coded)
- `POST /predict` (multipart field `file`): class, confidence, all probabilities, Grad-CAM PNG (base64), `not_sure` (confidence below 70%), disclaimer. Rejects non-images (415) and files over 10 MB (413). Uploads are never saved.
- `POST /explain`: plain-language text from Gemini, falling back to Grok. The AI never sees the image; it gets the class, probabilities, a computed description of the heatmap and the measured test results from `metrics.json`. Optional age, sex and symptoms are sent to the AI service as context only. **They do not affect the classification**, and the image is never sent.

### Frontend
```powershell
cd frontend
npm install
npm run dev                               # http://localhost:5173 (backend must be running)
```
`VITE_USE_MOCK=true` in `frontend/.env` previews the interface with clearly labelled fake data. Set `CORS_ORIGINS` in `.env` if you serve the page from another address.

## Method
- Duplicate and near-duplicate images (perceptual hash, distance <= 4) are grouped and kept in one split.
- Split 70/15/15 by class, seed 42, in `split.csv`.
- 224x224 RGB, ImageNet normalisation. Training augmentation: horizontal flip, rotation up to 10 degrees, brightness/contrast +-10%.
- Stage 1: only the new final layer, 3 epochs, lr 1e-3. Stage 2: all layers, up to 20 epochs, 2 warmup epochs then cosine, backbone 3e-5, head 3e-4.
- AdamW (weight decay 0.05), cross-entropy, mixed precision, gradient clipping 1.0, batch 32, early stopping (patience 5) on validation macro-F1.

## Results: swin_t (test set, 1085 images, evaluated once)
Accuracy 0.9862, macro-F1 0.9862, ROC-AUC (macro, one-vs-rest) 0.9996. Best epoch 15 of a run that early-stopped after epoch 20.

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| glioma | 1.000 | 0.975 | 0.987 | 279 |
| meningioma | 0.963 | 0.989 | 0.975 | 261 |
| notumor | 0.996 | 0.992 | 0.994 | 245 |
| pituitary | 0.987 | 0.990 | 0.988 | 300 |

Confusion matrix (rows true, columns predicted): see `outputs/swin_t/confusion_matrix.png`.

| | glioma | meningioma | notumor | pituitary |
|---|---|---|---|---|
| glioma | 272 | 6 | 1 | 0 |
| meningioma | 0 | 258 | 0 | 3 |
| notumor | 0 | 1 | 243 | 1 |
| pituitary | 0 | 3 | 0 | 297 |

Model: 27.5 M parameters, 110.4 MB, 9.4 ms per image (batch of 1, on the GPU used for this run).

ResNet-50 comparison: _not run yet. Fill in from `outputs/comparison.csv` after both models are evaluated._

## Limitations
- One public dataset with a random split. It has no patient IDs, so slices of the same patient may appear in both train and test, which can make the scores optimistic. No external validation on other scanners or hospitals.
- 15 errors in 1085 images is a small sample; treat the accuracy as roughly +-0.7 points.
- Some wrong predictions have 100% confidence, so the "not sure" threshold will not catch them.
- Heatmaps are not tumor outlines. Grad-CAM on the last Swin block (7x7, `model.features[-1][-1].norm1`) put 39% of its heat on the black background in 150 correctly classified test images (background is about 41% of the image), so it does not localise well. The app therefore uses occlusion sensitivity by default (`ml/occlusion.py`, smoothed, with the main region outlined; about 1-2 s per image on a GPU, slower on CPU). On a few validation images it landed on the lesion for meningioma cases but only near it for pituitary cases. Set `HEATMAP_METHOD=gradcam` for the fast Grad-CAM. These checks used a rough brightness-based background mask, so treat the percentages as approximate. The model may also rely on cues outside the brain.
- The classifier sees one 2D slice only, with no clinical information. The AI-written explanation can be wrong.
- Not a medical device. Do not use it for diagnosis or treatment decisions.
