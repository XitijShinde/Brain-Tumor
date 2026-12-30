"""Load a trained model once and predict a single image (used by the backend)."""
import base64
import io
import os
import threading
from pathlib import Path

import torch
from PIL import Image

from ml.data import CLASSES, PROJECT_ROOT, get_transforms
from ml.gradcam import GradCAM, describe_heat, heat_layer, overlay_soft
from ml.occlusion import occlusion_map
from ml.models import load_trained

NOT_SURE_BELOW = 0.70  # confidence under this -> "not sure"


class Predictor:
    def __init__(self, model_name: str = "swin_t", weights_path=None, heatmap_method=None):
        self.model_name = model_name
        # "occlusion" (default, more trustworthy) or "gradcam" (fast). Env HEATMAP_METHOD also works.
        self.heatmap_method = heatmap_method or os.getenv("HEATMAP_METHOD", "occlusion")
        weights = Path(weights_path) if weights_path else PROJECT_ROOT / "outputs" / model_name / "best.pt"
        if not weights.exists():
            raise FileNotFoundError(f"Model weights not found: {weights}. Train the model first.")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_trained(model_name, weights, self.device)
        self.cam = GradCAM(self.model, model_name) if self.heatmap_method == "gradcam" else None
        self.tf = get_transforms(train=False)
        self.lock = threading.Lock()  # Grad-CAM hooks keep state, so one image at a time

    def predict(self, image: Image.Image) -> dict:
        image = image.convert("RGB")
        x = self.tf(image).unsqueeze(0).to(self.device)
        with self.lock:
            if self.heatmap_method == "gradcam":
                cam, idx, probs = self.cam(x)
            else:
                cam, idx, probs = occlusion_map(self.model, x)
        heat = overlay_soft(image, cam)
        buf = io.BytesIO()
        heat.save(buf, format="PNG")
        layer = io.BytesIO()
        heat_layer(cam).save(layer, format="PNG")
        confidence = float(probs[idx])
        return {
            "predicted_class": CLASSES[idx],
            "confidence": confidence,
            "probabilities": {c: float(p) for c, p in zip(CLASSES, probs)},
            "heatmap_png_base64": base64.b64encode(buf.getvalue()).decode(),
            "not_sure": confidence < NOT_SURE_BELOW,
            "heatmap_overlay_png_base64": base64.b64encode(layer.getvalue()).decode(),
            "heatmap_summary": describe_heat(image, cam),
            "model": self.model_name,
            "heatmap_method": self.heatmap_method,
            "disclaimer": "Student project. Not a medical device.",
        }
