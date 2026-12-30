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

export async function mockPredict() {
  await wait(900);
  const probs = [0.12, 0.08, 0.7, 0.1];
  return {
    predicted_class: "notumor",
    confidence: 0.7,
    probabilities: Object.fromEntries(CLASSES.map((c, i) => [c, probs[i]])),
    heatmap_png_base64: fakeHeatmap(),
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
