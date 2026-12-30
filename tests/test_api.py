"""API tests. They use an untrained model, so they check the plumbing, not accuracy.
Run:  pytest -q"""
import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import backend.explain as explain_mod
import backend.main as main
from ml.models import build_model
from ml.predict import Predictor


@pytest.fixture(scope="module")
def client():
    # Replace the real loader with a small untrained resnet50 (no weights file needed)
    def fake_loader():
        p = Predictor.__new__(Predictor)
        import threading
        import torch
        from ml.data import get_transforms
        from ml.gradcam import GradCAM
        p.model_name, p.device, p.lock = "resnet50", torch.device("cpu"), threading.Lock()
        p.heatmap_method = "gradcam"
        p.model = build_model("resnet50", pretrained=False).eval()
        p.cam, p.tf = GradCAM(p.model, "resnet50"), get_transforms(False)
        return p
    main.load_predictor = fake_loader
    with TestClient(main.app) as c:
        yield c


def png_bytes(size=(64, 64)):
    buf = io.BytesIO()
    Image.new("L", size, 120).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_returns_expected_fields(client):
    r = client.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert set(body["probabilities"]) == {"glioma", "meningioma", "notumor", "pituitary"}
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-4
    assert body["disclaimer"] == "Student project. Not a medical device."
    assert isinstance(body["not_sure"], bool)
    heat = base64.b64decode(body["heatmap_png_base64"])
    assert heat.startswith(b"\x89PNG")
    assert body["heatmap_method"] == "gradcam"
    assert "strongest-influence region" in body["heatmap_summary"]


def test_not_sure_flag_follows_confidence(client):
    body = client.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")}).json()
    assert body["not_sure"] == (body["confidence"] < 0.70)


def test_rejects_non_image(client):
    r = client.post("/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_empty_file(client):
    assert client.post("/predict", files={"file": ("a.png", b"", "image/png")}).status_code == 400


def test_rejects_file_over_10mb(client):
    big = b"0" * (10 * 1024 * 1024 + 10)
    assert client.post("/predict", files={"file": ("a.png", big, "image/png")}).status_code == 413


def test_cors_allows_frontend(client):
    r = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


EXPLAIN_BODY = {"predicted_class": "notumor", "confidence": 0.9,
                "probabilities": {"glioma": 0.03, "meningioma": 0.03, "notumor": 0.9, "pituitary": 0.04},
                "age": 40, "sex": "female", "symptoms": "headache"}


def test_explain_uses_gemini_first(client, monkeypatch):
    monkeypatch.setattr(explain_mod, "call_gemini", lambda p: "gemini text")
    r = client.post("/explain", json=EXPLAIN_BODY)
    assert r.json() == {"explanation": "gemini text", "provider": "gemini"}


def test_explain_falls_back_to_grok(client, monkeypatch):
    def boom(p):
        raise RuntimeError("down")
    monkeypatch.setattr(explain_mod, "call_gemini", boom)
    monkeypatch.setattr(explain_mod, "call_grok", lambda p: "grok text")
    assert client.post("/explain", json=EXPLAIN_BODY).json()["provider"] == "grok"


def test_explain_503_when_no_provider(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    assert client.post("/explain", json=EXPLAIN_BODY).status_code == 503


def test_explain_validates_input(client):
    assert client.post("/explain", json={**EXPLAIN_BODY, "age": 500}).status_code == 422


def test_prompt_contains_patient_details_as_data():
    req = main.ExplainRequest(**EXPLAIN_BODY)
    prompt = explain_mod.build_prompt(req)
    assert "<patient_details>" in prompt and "age: 40" in prompt


def test_prompt_includes_heatmap_and_real_test_facts():
    req = main.ExplainRequest(**EXPLAIN_BODY, heatmap_summary="The strongest-influence region is in the upper left.")
    prompt = explain_mod.build_prompt(req, "accuracy was 98.6%")
    assert "upper left" in prompt and "98.6%" in prompt


def test_occlusion_map_shape_and_range():
    import torch
    from ml.occlusion import occlusion_map
    model = build_model("resnet50", pretrained=False).eval()
    cam, idx, probs = occlusion_map(model, torch.randn(1, 3, 224, 224), patch=64, stride=80)
    assert cam.shape == (224, 224) and 0 <= cam.min() and cam.max() <= 1 and 0 <= idx < 4


def test_predict_returns_transparent_overlay_layer(client):
    body = client.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")}).json()
    layer = Image.open(io.BytesIO(base64.b64decode(body["heatmap_overlay_png_base64"])))
    assert layer.mode == "RGBA" and layer.size == (224, 224)


def test_metrics_endpoint(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "OUTPUTS_DIR", tmp_path)
    assert client.get("/metrics").status_code == 404
    (tmp_path / "resnet50").mkdir()
    (tmp_path / "resnet50" / "metrics.json").write_text('{"accuracy": 0.5}')
    assert client.get("/metrics").json() == {"accuracy": 0.5}
