"""FastAPI backend.

Run from the project root:
  uvicorn backend.main:app --port 8000

Environment variables:
  BRAIN_MODEL     swin_t (default) or resnet50
  MODEL_PATH      optional path to a weights file (default outputs/<model>/best.pt)
  CORS_ORIGINS    comma-separated allowed web origins (default http://localhost:5173)
  GEMINI_API_KEY / XAI_API_KEY   for /explain (see backend/explain.py)
"""
import io
import json
import os
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Dict, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field

from backend.explain import explain
from ml.predict import Predictor

load_dotenv()
MAX_BYTES = 10 * 1024 * 1024  # 10 MB
OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"


def load_predictor() -> Predictor:
    return Predictor(os.getenv("BRAIN_MODEL", "swin_t"), os.getenv("MODEL_PATH") or None)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = load_predictor()  # loaded once at startup
    yield


app = FastAPI(title="Brain Tumor MRI Classifier", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","),
                   allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok", "model": app.state.predictor.model_name}


@app.get("/metrics")
def metrics():
    """The measured test-set results of the loaded model (written by `python -m ml.evaluate`)."""
    f = OUTPUTS_DIR / app.state.predictor.model_name / "metrics.json"
    if not f.exists():
        raise HTTPException(404, "No evaluation results found for this model yet.")
    return json.loads(f.read_text())


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    # Read at most 10 MB + 1 byte, so huge uploads are refused without filling memory
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is too large. The limit is 10 MB.")
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()  # fully decode, so broken images fail here
    except Exception:
        raise HTTPException(415, "The file is not a valid image. Please upload a JPG or PNG.")
    # The image only lives in memory. It is never written to disk.
    return app.state.predictor.predict(image)


class ExplainRequest(BaseModel):
    predicted_class: str
    confidence: float = Field(ge=0, le=1)
    probabilities: Dict[str, float]
    not_sure: bool = False
    # Optional context. It is NOT used by the classifier, only given to the AI explanation.
    age: Optional[int] = Field(default=None, ge=0, le=120)
    sex: Optional[Literal["female", "male", "other"]] = None
    symptoms: Optional[str] = Field(default=None, max_length=300)
    # Computed by /predict from the heatmap; helps the AI describe where the model focused
    heatmap_summary: Optional[str] = Field(default=None, max_length=600)


@app.post("/explain")
def explain_result(req: ExplainRequest):
    try:
        text, provider = explain(req, app.state.predictor.model_name)
    except RuntimeError as e:
        raise HTTPException(503, f"AI explanation is unavailable. {e}")
    return {"explanation": text, "provider": provider}
