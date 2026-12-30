import { useRef, useState } from "react";

// The image area, styled like a radiology viewer: dark surround, small mono labels.
// Before analysis it is the drop zone; afterwards it can show the original, the heatmap, or both.
const MODES = [["original", "Original"], ["heatmap", "Heatmap"], ["both", "Side by side"]];

const METHOD_NOTE = {
  occlusion: "Colour appears only where hiding that part of the image lowered the model's score. Red is the largest drop. The white line outlines the main region.",
  gradcam: "Grad-CAM: a coarse map of regions that influenced the prediction. The white line outlines the main region.",
};

export default function Viewer({ previewUrl, fileName, result, loading, onFile }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [mode, setMode] = useState("both");
  const heat = result ? `data:image/png;base64,${result.heatmap_png_base64}` : null;

  function onDrop(e) {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]);
  }
  const shown = !result ? "original" : mode;

  return (
    <div className="viewer-wrap">
      <div className="viewer-bar">
        <span className="mono">{fileName || "No image loaded"}</span>
        {result && (
          <div className="seg" role="tablist">
            {MODES.map(([key, label]) => (
              <button key={key} className={mode === key ? "on" : ""} onClick={() => setMode(key)}>{label}</button>
            ))}
          </div>
        )}
      </div>

      <div
        className={`viewer ${dragging ? "dragging" : ""} ${previewUrl ? "" : "empty"}`}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        {!previewUrl && (
          <button className="drop" onClick={() => inputRef.current.click()}>
            <span className="drop-title">Load an MRI slice</span>
            <span className="drop-sub">Drop a JPG or PNG here, or click to browse. Up to 10 MB.</span>
          </button>
        )}
        {previewUrl && (
          <div className={`frames ${shown === "both" ? "two" : ""}`}>
            {shown !== "heatmap" && (
              <figure><img src={previewUrl} alt="MRI slice" /><figcaption className="mono">ORIGINAL</figcaption></figure>
            )}
            {shown !== "original" && result && (
              <figure><img src={heat} alt="Heatmap overlay" /><figcaption className="mono">HEATMAP</figcaption></figure>
            )}
          </div>
        )}
        {loading && (
          <div className="busy">
            <span className="mono">ANALYSING</span>
            <div className="bar-indeterminate" />
          </div>
        )}
        <input ref={inputRef} type="file" accept="image/*" hidden
               onChange={(e) => e.target.files[0] && onFile(e.target.files[0])} />
      </div>

      {result && shown !== "original" && (
        <div className="viewer-foot">
          <div className="legend"><span className="mono">LOW</span><i /><span className="mono">HIGH INFLUENCE</span></div>
          <p>
            {METHOD_NOTE[result.heatmap_method] ?? "Regions that influenced the prediction."} This is not a
            tumor outline, and the model can rely on areas that a clinician would not.
          </p>
        </div>
      )}
      {previewUrl && !loading && (
        <button className="link" onClick={() => inputRef.current.click()}>Choose a different image</button>
      )}
    </div>
  );
}
