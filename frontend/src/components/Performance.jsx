import { useState } from "react";
import useReveal from "../hooks/useReveal.js";
import { LABELS } from "./Results.jsx";

const CLASSES = ["glioma", "meningioma", "notumor", "pituitary"];

// Everything here is read from the model's evaluation file (metrics.json): no hard-coded results
export default function Performance({ metrics }) {
  const [hover, setHover] = useState(null);
  const ref = useReveal();

  if (!metrics) {
    return (
      <section className="section reveal" id="performance" ref={ref}>
        <div className="section-head">
          <p className="kicker mono">04 &middot; PERFORMANCE</p>
          <h2>How well does it work?</h2>
        </div>
        <p className="dim">Results appear here when the backend is running and the model has been evaluated.</p>
      </section>
    );
  }

  const cm = metrics.confusion_matrix;
  const total = cm.flat().reduce((a, b) => a + b, 0);
  const errors = total - cm.reduce((a, row, i) => a + row[i], 0);
  const cell = hover ? cm[hover[0]][hover[1]] : null;

  return (
    <section className="section reveal" id="performance" ref={ref}>
      <div className="section-head">
        <p className="kicker mono">04 &middot; PERFORMANCE</p>
        <h2>How well does it work?</h2>
        <p className="dim">
          Measured once on a held-out test set of {total.toLocaleString()} images from the same public dataset the
          model was trained on. Not an outside hospital.
        </p>
      </div>

      <div className="perf">
        <div className="cm-wrap">
          <div className="cm">
            <div className="cm-corner mono">TRUE ↓ / PREDICTED →</div>
            {CLASSES.map((c) => <div key={c} className="cm-h mono">{c}</div>)}
            {cm.map((row, i) => (
              <div className="cm-row" key={i}>
                <div className="cm-h mono">{CLASSES[i]}</div>
                {row.map((v, j) => {
                  const share = v / row.reduce((a, b) => a + b, 0);
                  return (
                    <button
                      key={j}
                      className={`cm-cell ${i === j ? "ok" : v ? "bad" : "zero"}`}
                      style={{ "--v": i === j ? share : Math.min(1, 0.35 + share * 8) }}
                      onMouseEnter={() => setHover([i, j])} onFocus={() => setHover([i, j])}
                      onMouseLeave={() => setHover(null)} onBlur={() => setHover(null)}
                    >{v}</button>
                  );
                })}
              </div>
            ))}
          </div>
          <p className="cm-read dim" aria-live="polite">
            {hover
              ? `${cell} image${cell === 1 ? "" : "s"} that were really ${LABELS[CLASSES[hover[0]]]} were called ${LABELS[CLASSES[hover[1]]]}.`
              : "Hover a cell to read it. Green diagonal = correct. Orange = mistakes."}
          </p>
        </div>

        <div className="perf-side">
          <div className="kpis">
            <div><span className="mono">ACCURACY</span><b>{(metrics.accuracy * 100).toFixed(2)}%</b></div>
            <div><span className="mono">MACRO-F1</span><b>{metrics.macro_f1.toFixed(3)}</b></div>
            <div><span className="mono">ROC-AUC</span><b>{metrics.roc_auc_macro_ovr.toFixed(4)}</b></div>
            <div><span className="mono">MISTAKES</span><b>{errors} / {total.toLocaleString()}</b></div>
          </div>
          <table className="pc">
            <thead><tr><th></th><th className="mono">PREC</th><th className="mono">RECALL</th><th className="mono">F1</th></tr></thead>
            <tbody>
              {CLASSES.map((c) => {
                const m = metrics.per_class[c];
                return (
                  <tr key={c}>
                    <td>{LABELS[c]}</td>
                    <td className="mono">{(m.precision * 100).toFixed(1)}</td>
                    <td className="mono">{(m.recall * 100).toFixed(1)}</td>
                    <td className="mono">{(m.f1 * 100).toFixed(1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="dim small">
            {metrics.params_millions} M parameters, {metrics.file_size_mb} MB file, {metrics.ms_per_image} ms per image
            on the {metrics.speed_device === "cuda" ? "GPU" : "CPU"} used for evaluation.
          </p>
        </div>
      </div>
    </section>
  );
}
