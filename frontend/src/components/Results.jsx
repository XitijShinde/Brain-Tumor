import { useEffect, useState } from "react";

export const LABELS = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  notumor: "No tumor pattern",
  pituitary: "Pituitary tumor",
};

// Circular confidence gauge that fills up when the result appears
function Gauge({ value, uncertain }) {
  const [shown, setShown] = useState(0);
  useEffect(() => {
    const t = setTimeout(() => setShown(value), 60);
    return () => clearTimeout(t);
  }, [value]);
  const R = 52, C = 2 * Math.PI * R;
  return (
    <div className={`gauge ${uncertain ? "warn" : ""}`}>
      <svg viewBox="0 0 120 120">
        <circle className="g-bg" cx="60" cy="60" r={R} />
        <circle className="g-fg" cx="60" cy="60" r={R} strokeDasharray={C} strokeDashoffset={C * (1 - shown)} />
      </svg>
      <div className="g-text"><b className="mono">{(value * 100).toFixed(1)}</b><span>% sure</span></div>
    </div>
  );
}

export default function Results({ result }) {
  const [on, setOn] = useState(false);
  useEffect(() => { setOn(false); const t = setTimeout(() => setOn(true), 60); return () => clearTimeout(t); }, [result]);
  const rows = Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]);

  return (
    <div className="panel results">
      <div className="finding-row">
        <Gauge value={result.confidence} uncertain={result.not_sure} />
        <div>
          <p className="kicker mono">FINDING</p>
          <h3 className="finding">{LABELS[result.predicted_class] ?? result.predicted_class}</h3>
          <p className="dim">Model: {result.model ?? "n/a"}. One 2D slice, no clinical data.</p>
        </div>
      </div>

      {result.not_sure && <p className="alert warn" role="alert">Not sure, please consult a specialist</p>}

      <ul className="probs">
        {rows.map(([name, p], i) => (
          <li key={name} className={i === 0 ? "top" : ""}>
            <span>{LABELS[name] ?? name}</span>
            <span className="mono">{(p * 100).toFixed(1)}%</span>
            <div className="track"><div style={{ width: on ? `${Math.max(p * 100, 0.5)}%` : 0 }} /></div>
          </li>
        ))}
      </ul>
    </div>
  );
}
