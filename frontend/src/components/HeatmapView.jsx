// Original image next to the Grad-CAM heatmap
const EXPLAIN = {
  occlusion: "Colour is drawn only where hiding that part of the image lowered the model's score; red is where it dropped the most.",
  gradcam: "Grad-CAM: a coarse map of regions that influenced the prediction.",
};

export default function HeatmapView({ originalUrl, heatmapBase64, method }) {
  return (
    <div className="card">
      <h2>3. What the model relied on</h2>
      <div className="pair">
        <figure>
          <img src={originalUrl} alt="Original MRI" />
          <figcaption>Original</figcaption>
        </figure>
        <figure>
          {heatmapBase64 ? (
            <img src={`data:image/png;base64,${heatmapBase64}`} alt="Grad-CAM heatmap" />
          ) : (
            <div className="no-img">No heatmap returned</div>
          )}
          <figcaption>Heatmap</figcaption>
        </figure>
      </div>
      <div className="legend">
        <span>little influence</span>
        <div className="legend-bar" />
        <span>strong influence</span>
      </div>
      <p className="muted">
        {EXPLAIN[method] ?? "The heatmap shows which regions influenced the prediction."} It is
        not a tumor outline, and the model can rely on areas that a doctor would not.
      </p>
    </div>
  );
}
