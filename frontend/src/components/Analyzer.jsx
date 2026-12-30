import { useEffect, useRef, useState } from "react";
import { predict, explain, USE_MOCK, MAX_MB } from "../api.js";
import { mockImageUrl, mockResult } from "../mock.js";
import Stage from "./Stage.jsx";
import Results from "./Results.jsx";
import Notes from "./Notes.jsx";
import Details from "./Details.jsx";

const NOTES_IDLE = { status: "idle", text: "", provider: "", error: "" };

export default function Analyzer() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [patient, setPatient] = useState({ age: "", sex: "", symptoms: "" });
  const [notes, setNotes] = useState(NOTES_IDLE);
  const input = useRef(null);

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

  // Paste an image straight from the clipboard
  useEffect(() => {
    function onPaste(e) {
      const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
      if (item) chooseFile(item.getAsFile());
    }
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  });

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
    <section className="section analyzer" id="analyze">
      <div className="section-head">
        <p className="kicker mono">01 &middot; ANALYZE</p>
        <h2>Try it on a scan</h2>
      </div>

      <div className="workbench">
        <div className="left">
          <Stage previewUrl={previewUrl} result={result} loading={loading} onFile={chooseFile} onBrowse={() => input.current.click()} />
          <input ref={input} type="file" accept="image/*" hidden
                 onChange={(e) => e.target.files[0] && chooseFile(e.target.files[0])} />
          <div className="actions">
            <button className="btn primary" disabled={!file || loading} onClick={analyse}>
              {loading ? "Analysing…" : result ? "Analyse again" : "Analyse image"}
            </button>
            {previewUrl && <button className="btn quiet" disabled={loading} onClick={() => input.current.click()}>Choose another</button>}
            {(file || result) && <button className="btn quiet" disabled={loading} onClick={reset}>Clear</button>}
          </div>
          {error && <p className="alert err" role="alert">{error}</p>}
        </div>

        <div className="right">
          {!result && (
            <div className="panel idle">
              <p className="kicker mono">RESULT</p>
              <p className="dim lead">
                The finding, the model's confidence in each class and the heatmap appear here after you analyse an image.
              </p>
              <Details value={patient} onChange={setPatient} />
            </div>
          )}
          {result && <Results result={result} />}
          {result && <Notes state={notes} onAsk={writeNotes} />}
          {result && <Details value={patient} onChange={setPatient} />}
        </div>
      </div>
    </section>
  );
}
