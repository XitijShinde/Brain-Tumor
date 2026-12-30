export const LABELS = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  notumor: "No tumor pattern",
  pituitary: "Pituitary tumor",
};

// The finding, set out like a lab report: one headline, then a ruled table of probabilities
export default function Report({ result }) {
  const pct = (p) => `${(p * 100).toFixed(1)}%`;
  const rows = Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]);

  return (
    <section className="block">
      <h2 className="label">Finding</h2>
      <div className="finding">{LABELS[result.predicted_class] ?? result.predicted_class}</div>
      <div className="confidence"><span className="mono big">{pct(result.confidence)}</span> model confidence</div>

      {result.not_sure && (
        <p className="note warn" role="alert">Not sure, please consult a specialist</p>
      )}

      <table className="probs">
        <tbody>
          {rows.map(([name, p], i) => (
            <tr key={name} className={i === 0 ? "top" : ""}>
              <td>{LABELS[name] ?? name}</td>
              <td className="mono num">{pct(p)}</td>
              <td className="track"><span style={{ width: `${Math.max(p * 100, 0.4)}%` }} /></td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="fine">Model: {result.model ?? "n/a"}. Reads one 2D slice only; no clinical data is used for this result.</p>
    </section>
  );
}
