// Predicted class, confidence and a bar for each of the four classes
export const LABELS = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  notumor: "No tumor",
  pituitary: "Pituitary tumor",
};

export default function ResultCard({ result }) {
  const pct = (p) => `${(p * 100).toFixed(1)}%`;
  const rows = Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]);

  return (
    <div className="card">
      <h2>2. Prediction</h2>
      {result.not_sure ? (
        <div className="alert warn">Not sure, please consult a specialist</div>
      ) : null}
      <div className="top">
        <span className="top-label">{LABELS[result.predicted_class] ?? result.predicted_class}</span>
        <span className="top-conf">{pct(result.confidence)} confidence</span>
      </div>
      <div className="bars">
        {rows.map(([name, p]) => (
          <div className="bar-row" key={name}>
            <span className="bar-name">{LABELS[name] ?? name}</span>
            <div className="bar-track">
              <div
                className={`bar-fill ${name === result.predicted_class ? "top-bar" : ""}`}
                style={{ width: `${p * 100}%` }}
              />
            </div>
            <span className="bar-val">{pct(p)}</span>
          </div>
        ))}
      </div>
      <p className="muted">{result.disclaimer}</p>
    </div>
  );
}
