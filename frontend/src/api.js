// All calls to the backend live here, so the rest of the app never needs to know URLs.
//
//   POST /predict  (multipart field "file")
//     -> { predicted_class, confidence, probabilities: {class: p},
//          heatmap_png_base64, not_sure, disclaimer }
//   POST /explain  (JSON: predicted_class, confidence, probabilities, not_sure,
//                    optional age, sex, symptoms)
//     -> { explanation, provider }      (planned: the backend will call Gemini or Grok,
//                                        so the API key never reaches the browser)
import { mockPredict, mockExplain } from "./mock.js";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";
export const USE_MOCK = import.meta.env.VITE_USE_MOCK === "true";

export const MAX_MB = 10;

// Turn a failed response into a readable message
async function readError(res) {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
  } catch {
    /* not JSON */
  }
  return `Request failed (HTTP ${res.status})`;
}

export async function predict(file) {
  if (USE_MOCK) return mockPredict(file);
  const form = new FormData();
  form.append("file", file);
  let res;
  try {
    res = await fetch(`${API_URL}/predict`, { method: "POST", body: form });
  } catch {
    throw new Error(`Cannot reach the backend at ${API_URL}. Is it running?`);
  }
  if (!res.ok) throw new Error(await readError(res));
  return res.json();
}

// Measured test-set results of the loaded model (null if not available)
export async function fetchMetrics() {
  if (USE_MOCK) return null;
  try {
    const res = await fetch(`${API_URL}/metrics`);
    return res.ok ? await res.json() : null;
  } catch {
    return null;
  }
}

export async function explain(result, patient = {}) {
  if (USE_MOCK) return mockExplain(result);
  let res;
  try {
    res = await fetch(`${API_URL}/explain`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        predicted_class: result.predicted_class,
        confidence: result.confidence,
        probabilities: result.probabilities,
        not_sure: result.not_sure,
        heatmap_summary: result.heatmap_summary || null,
        // Optional context for the AI text only. The classifier never sees these.
        age: patient.age === "" || patient.age == null ? null : Number(patient.age),
        sex: patient.sex || null,
        symptoms: patient.symptoms?.trim() || null,
      }),
    });
  } catch {
    throw new Error(`Cannot reach the backend at ${API_URL}. Is it running?`);
  }
  if (res.status === 404 || res.status === 501) {
    throw new Error("AI explanations are not set up on the backend yet.");
  }
  if (!res.ok) throw new Error(await readError(res));
  return res.json();
}
