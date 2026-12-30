import { useEffect, useState } from "react";
import { predict, explain, USE_MOCK, MAX_MB } from "./api.js";
import UploadCard from "./components/UploadCard.jsx";
import ResultCard from "./components/ResultCard.jsx";
import HeatmapView from "./components/HeatmapView.jsx";
import PatientForm from "./components/PatientForm.jsx";
import ExplainPanel from "./components/ExplainPanel.jsx";

const DISCLAIMER = "Student project. Not a medical device.";

export default function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [patient, setPatient] = useState({ age: "", sex: "", symptoms: "" });
  // AI explanation state: idle | loading | done | error
  const [ai, setAi] = useState({ status: "idle", text: "", provider: "", error: "" });

  // Keep a preview URL for the chosen file and free it when it changes
  useEffect(() => {
    if (!file) return setPreviewUrl(null);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function reset() {
    setFile(null);
    setResult(null);
    setError("");
    setAi({ status: "idle", text: "", provider: "", error: "" });
  }

  // Check the file in the browser first, for a fast and clear message
  function chooseFile(f) {
    setResult(null);
    setAi({ status: "idle", text: "", provider: "", error: "" });
    if (!f.type.startsWith("image/")) return setError("That file is not an image. Please choose a JPG or PNG.");
    if (f.size > MAX_MB * 1024 * 1024) return setError(`That file is larger than ${MAX_MB} MB.`);
    setError("");
    setFile(f);
  }

  async function analyse() {
    setLoading(true);
    setError("");
    setResult(null);
    setAi({ status: "idle", text: "", provider: "", error: "" });
    try {
      setResult(await predict(file));
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  async function askAi() {
    setAi({ status: "loading", text: "", provider: "", error: "" });
    try {
      const r = await explain(result, patient);
      setAi({ status: "done", text: r.explanation, provider: r.provider, error: "" });
    } catch (e) {
      setAi({ status: "error", text: "", provider: "", error: e.message });
    }
  }

  return (
    <div className="page">
      {USE_MOCK && (
        <div className="banner demo">DEMO DATA: the backend is not used. Nothing below is a real model result.</div>
      )}

      <header className="header">
        <h1>Brain Tumor MRI Classifier</h1>
        <p>Upload a brain MRI slice. The model predicts one of four classes and shows where it looked.</p>
      </header>

      <main className="grid">
        <section className="col">
          <UploadCard
            previewUrl={previewUrl}
            file={file}
            loading={loading}
            onFile={chooseFile}
            onAnalyse={analyse}
            onReset={reset}
          />
          <PatientForm value={patient} onChange={setPatient} />
          {error && <div className="alert error" role="alert">{error}</div>}
        </section>

        <section className="col">
          {!result && !loading && (
            <div className="card placeholder">Results will appear here after you analyse an image.</div>
          )}
          {loading && <div className="card placeholder">Analysing the image…</div>}
          {result && (
            <>
              <ResultCard result={result} />
              <HeatmapView originalUrl={previewUrl} heatmapBase64={result.heatmap_png_base64} method={result.heatmap_method} />
              <ExplainPanel state={ai} onAsk={askAi} />
            </>
          )}
        </section>
      </main>

      <footer className="footer">{DISCLAIMER}</footer>
    </div>
  );
}
