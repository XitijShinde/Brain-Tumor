import { useRef, useState } from "react";

// The image stage. Three ways to look at a result:
//   overlay  - heatmap laid over the scan, strength set by a slider
//   compare  - drag the divider: original on the left, heatmap on the right
//   original - just the scan
export default function Stage({ previewUrl, result, loading, onFile, onBrowse }) {
  const [mode, setMode] = useState("overlay");
  const [strength, setStrength] = useState(100);
  const [split, setSplit] = useState(50);
  const [ratio, setRatio] = useState(1);
  const [dragging, setDragging] = useState(false);
  const box = useRef(null);

  const layer = result && result.heatmap_overlay_png_base64
    ? `data:image/png;base64,${result.heatmap_overlay_png_base64}` : null;
  const blended = result ? `data:image/png;base64,${result.heatmap_png_base64}` : null;

  function moveSplit(e) {
    const r = box.current.getBoundingClientRect();
    setSplit(Math.min(100, Math.max(0, ((e.clientX - r.left) / r.width) * 100)));
  }

  function onDrop(e) {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]);
  }

  if (!previewUrl) {
    return (
      <div
        className={`drop ${dragging ? "over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={onBrowse}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && onBrowse()}
      >
        <span className="corner tl" /><span className="corner tr" /><span className="corner bl" /><span className="corner br" />
        <div className="drop-inner">
          <div className="drop-icon" aria-hidden="true"><i /></div>
          <strong>Drop an MRI slice here</strong>
          <span>or click to browse. You can also paste an image with Ctrl+V. JPG or PNG, up to 10 MB.</span>
        </div>
      </div>
    );
  }

  const showHeat = result && mode !== "original";
  return (
    <div className="stage-wrap">
      {result && (
        <div className="stage-tools">
          <div className="seg" role="tablist" aria-label="View mode">
            {[["overlay", "Overlay"], ["compare", "Compare"], ["original", "Original"]].map(([k, label]) => (
              <button key={k} role="tab" aria-selected={mode === k} className={mode === k ? "on" : ""} onClick={() => setMode(k)}>
                {label}
              </button>
            ))}
          </div>
          {mode === "overlay" && layer && (
            <label className="slider mono">
              HEAT {strength}%
              <input type="range" min="0" max="100" value={strength} onChange={(e) => setStrength(+e.target.value)} />
            </label>
          )}
        </div>
      )}

      <div
        className={`stage ${mode === "compare" && result ? "comparing" : ""}`}
        ref={box}
        style={{ aspectRatio: ratio, width: `min(100%, calc(66vh * ${ratio}))` }}
        onPointerMove={(e) => mode === "compare" && e.buttons === 1 && moveSplit(e)}
        onPointerDown={(e) => mode === "compare" && result && moveSplit(e)}
      >
        <img src={previewUrl} alt="MRI slice" className="base" draggable="false"
             onLoad={(e) => setRatio(e.target.naturalWidth / e.target.naturalHeight || 1)} />

        {showHeat && mode === "overlay" && (layer
          ? <img src={layer} alt="Heatmap" className="heat" style={{ opacity: strength / 100 }} draggable="false" />
          : <img src={blended} alt="Heatmap" className="heat" style={{ opacity: strength / 100 }} draggable="false" />)}

        {showHeat && mode === "compare" && (
          <>
            <div className="reveal-clip" style={{ clipPath: `inset(0 0 0 ${split}%)` }}>
              <img src={previewUrl} alt="" className="base" draggable="false" />
              <img src={layer || blended} alt="Heatmap" className="heat" draggable="false" />
            </div>
            <div className="divider" style={{ left: `${split}%` }}>
              <span className="grip" />
            </div>
            <span className="tag mono left">ORIGINAL</span>
            <span className="tag mono right">HEATMAP</span>
          </>
        )}

        {loading && (
          <div className="scan">
            <span className="corner tl" /><span className="corner tr" /><span className="corner bl" /><span className="corner br" />
            <div className="scanline" />
            <span className="mono scan-text">ANALYSING</span>
          </div>
        )}
      </div>

      {showHeat && (
        <div className="stage-foot">
          <div className="legend"><span className="mono">LOW</span><i /><span className="mono">HIGH INFLUENCE</span></div>
          <p>
            Colour appears only where hiding that part of the image lowered the model's score. The white line
            outlines the main region. This is not a tumor outline, and the model can rely on areas a clinician would not.
          </p>
        </div>
      )}
    </div>
  );
}
