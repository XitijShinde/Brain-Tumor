import { useRef, useState } from "react";

// Drag-and-drop area plus a file picker
export default function UploadCard({ previewUrl, file, loading, onFile, onAnalyse, onReset }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  function onDrop(e) {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]);
  }

  return (
    <div className="card">
      <h2>1. Upload an MRI image</h2>
      <div
        className={`drop ${dragging ? "dragging" : ""}`}
        onClick={() => inputRef.current.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => e.key === "Enter" && inputRef.current.click()}
      >
        {previewUrl ? (
          <img src={previewUrl} alt="Selected MRI" className="preview" />
        ) : (
          <div className="drop-text">
            <strong>Drag and drop</strong> an image here
            <br />or click to choose a file (JPG or PNG, up to 10 MB)
          </div>
        )}
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => e.target.files[0] && onFile(e.target.files[0])}
        />
      </div>
      {file && <div className="filename">{file.name}</div>}
      <div className="actions">
        <button className="primary" disabled={!file || loading} onClick={onAnalyse}>
          {loading ? "Analysing…" : "Analyse"}
        </button>
        <button className="ghost" disabled={!file || loading} onClick={onReset}>Clear</button>
      </div>
    </div>
  );
}
