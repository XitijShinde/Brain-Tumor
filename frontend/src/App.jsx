import { useEffect, useState } from "react";
import { predict, explain, USE_MOCK, MAX_MB } from "./api.js";
import { mockImageUrl, mockResult } from "./mock.js";
import Viewer from "./components/Viewer.jsx";
import Report from "./components/Report.jsx";
import Notes from "./components/Notes.jsx";
import Details from "./components/Details.jsx";

const NOTES_IDLE = { status: "idle", text: "", provider: "", error: "" };

export default function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [patient, setPatient] = useState({ age: "", sex: "", symptoms: "" });
  const [notes, setNotes] = useState(NOTES_IDLE);

  // Keep a preview URL for the chosen file and free it when it changes
  useEffect(() => {
    if (!file) return setPreviewUrl(null);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  // Demo mode only: /?preview shows a sample layout. Never used with the real backend.
  useEffect(() => {
    if (USE_MOCK && location.search.includes("preview")) {
      setPreviewUrl(mockImageUrl());
      setResult(mockResult());
    }
  }, []);

  function reset() {
    setFile(null);
    setResult(null);
    setError("");
    setNotes(NOTES_IDLE);
  }

  // Check the file in the browser first, for a fast and clear message
  function chooseFile(f) {
    setResult(null);
    setNotes(NOTES_IDLE);
    if (!f.type.startsWith("image/")) return setError("That file is not an image. Please choose a JPG or PNG.");
    if (f.size > MAX_MB * 1024 * 1024) return setError(`That file is larger than ${MAX_MB} MB.`);
    setError("");
    setFile(f);
  }

  async function analyse() {
    setLoading(true);
    setError("");
    setResult(null);
    setNotes(NOTES_IDLE);
    try {
      setResult(await predict(file));
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  async function writeNotes() {
    setNotes({ ...NOTES_IDLE, status: "loading" });
    try {
      const r = await explain(result, patient);
      setNotes({ status: "done", text: r.explanation, provider: r.provider, error: "" });
    } catch (e) {
      setNotes({ ...NOTES_IDLE, status: "error", error: e.message });
    }
  }

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <strong>Brain MRI Classifier</strong>
          <span>Swin-Tiny &middot; glioma, meningioma, pituitary, no tumor</span>
        </div>
        <div className="disclaimer">Student project. Not a medical device.</div>
      </header>
      {USE_MOCK && (
        <div className="demo">DEMO DATA. The backend is not used and nothing shown is a real model result.</div>
      )}

      <main className="layout">
        <Viewer previewUrl={previewUrl} fileName={file?.name} result={result} loading={loading} onFile={chooseFile} />

        <div className="side">
          <section className="block">
            <h2 className="label">Study</h2>
            <p className="fine lead">
              Load one brain MRI slice. The model returns one of four classes and shows which parts of
              the image it relied on.
            </p>
            <div className="actions">
              <button className="btn" disabled={!file || loading} onClick={analyse}>
                {loading ? "Analysing" : "Analyse image"}
              </button>
              <button className="btn ghost" disabled={(!file && !result) || loading} onClick={reset}>Clear</button>
            </div>
            {error && <p className="note err" role="alert">{error}</p>}
            <Details value={patient} onChange={setPatient} />
          </section>

          {result && <Report result={result} />}
          {result && <Notes state={notes} onAsk={writeNotes} />}
        </div>
      </main>

      <footer className="foot">
        Results come from one model trained on a public Kaggle dataset and have not been validated on outside
        hospitals. Do not use them for diagnosis or treatment decisions.
      </footer>
    </div>
  );
}
