// Fake responses so the interface can be tried without the backend.
// Everything here is DEMO DATA: it is NOT produced by the model and must never be
// shown as a result. The UI displays a visible "DEMO DATA" banner when this is used.

const CLASSES = ["glioma", "meningioma", "notumor", "pituitary"];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

// Draw a simple coloured blob as a stand-in heatmap
function fakeHeatmap() {
  const c = document.createElement("canvas");
  c.width = c.height = 224;
  const g = c.getContext("2d");
  g.fillStyle = "#1c2b6b";
  g.fillRect(0, 0, 224, 224);
  const grad = g.createRadialGradient(130, 100, 5, 130, 100, 80);
  grad.addColorStop(0, "#ff2d2d");
  grad.addColorStop(0.5, "#ffd23f");
  grad.addColorStop(1, "rgba(28,43,107,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 224, 224);
  return c.toDataURL("image/png").split(",")[1];
}

// Transparent blob layer (demo only)
function fakeOverlay() {
  const c = document.createElement("canvas");
  c.width = c.height = 224;
  const g = c.getContext("2d");
  const grad = g.createRadialGradient(130, 100, 4, 130, 100, 60);
  grad.addColorStop(0, "rgba(255,40,30,0.85)");
  grad.addColorStop(0.5, "rgba(255,210,60,0.55)");
  grad.addColorStop(1, "rgba(255,210,60,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 224, 224);
  return c.toDataURL("image/png").split(",")[1];
}

export async function mockPredict() {
  await wait(900);
  const probs = [0.12, 0.08, 0.7, 0.1];
  return {
    predicted_class: "notumor",
    confidence: 0.7,
    probabilities: Object.fromEntries(CLASSES.map((c, i) => [c, probs[i]])),
    heatmap_png_base64: fakeHeatmap(),
    heatmap_overlay_png_base64: fakeOverlay(),
    not_sure: false,
    disclaimer: "Student project. Not a medical device.",
  };
}

export async function mockExplain() {
  await wait(700);
  return {
    explanation: "DEMO TEXT. This is placeholder text, not a real AI answer.",
    provider: "demo",
  };
}

// Layout preview only (/?preview in demo mode): a drawn stand-in image and a fake result.
export function mockImageUrl() {
  const c = document.createElement("canvas");
  c.width = c.height = 224;
  const g = c.getContext("2d");
  g.fillStyle = "#050505";
  g.fillRect(0, 0, 224, 224);
  g.strokeStyle = "#cfcfcf";
  g.lineWidth = 6;
  g.fillStyle = "#4a4a4a";
  g.beginPath(); g.ellipse(112, 112, 78, 92, 0, 0, Math.PI * 2); g.fill(); g.stroke();
  return c.toDataURL("image/png");
}

export function mockResult() {
  const probs = { glioma: 0.02, meningioma: 0.94, notumor: 0.01, pituitary: 0.03 };
  return {
    predicted_class: "meningioma", confidence: 0.94, probabilities: probs,
    heatmap_png_base64: fakeHeatmap(), heatmap_overlay_png_base64: fakeOverlay(), heatmap_method: "occlusion", not_sure: false,
    model: "demo", disclaimer: "Student project. Not a medical device.",
  };
}
