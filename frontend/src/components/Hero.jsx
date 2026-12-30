import { useRef } from "react";

// Decorative scanner artwork. It is not data: it only sets the mood.
const TICKS = Array.from({ length: 72 }, (_, i) => i);

export default function Hero({ metrics }) {
  const ref = useRef(null);

  // Tilt the artwork slightly towards the mouse
  function onMove(e) {
    const r = ref.current.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width - 0.5;
    const y = (e.clientY - r.top) / r.height - 0.5;
    ref.current.style.setProperty("--ry", `${x * 10}deg`);
    ref.current.style.setProperty("--rx", `${-y * 10}deg`);
  }

  return (
    <section className="hero" id="top" onMouseMove={onMove}>
      <div className="hero-copy">
        <p className="kicker mono">BRAIN MRI &middot; SWIN TRANSFORMER &middot; EXPLAINABLE</p>
        <h1>See what the <em>model</em> sees.</h1>
        <p className="sub">
          Load a brain MRI slice. A Swin transformer sorts it into glioma, meningioma, pituitary tumor or no
          tumor, and a heatmap shows which parts of the image it relied on. A research demo, never a diagnosis.
        </p>
        <div className="cta">
          <a className="btn primary" href="#analyze">Analyze a scan</a>
          <a className="btn quiet" href="#how">How it works</a>
        </div>
        {metrics && (
          <dl className="stats">
            <div><dt className="mono">TEST ACCURACY</dt><dd>{(metrics.accuracy * 100).toFixed(1)}%</dd></div>
            <div><dt className="mono">TEST IMAGES</dt><dd>{metrics.n_test_images.toLocaleString()}</dd></div>
            <div><dt className="mono">ROC-AUC</dt><dd>{metrics.roc_auc_macro_ovr.toFixed(4)}</dd></div>
          </dl>
        )}
      </div>

      <div className="scanner" ref={ref} aria-hidden="true">
        <svg viewBox="0 0 520 520">
          <g className="ring spin-slow">
            <circle cx="260" cy="260" r="246" />
            {TICKS.map((i) => {
              const a = (i / TICKS.length) * Math.PI * 2;
              const r1 = i % 6 === 0 ? 226 : 234;
              return <line key={i} x1={260 + Math.cos(a) * r1} y1={260 + Math.sin(a) * r1}
                           x2={260 + Math.cos(a) * 246} y2={260 + Math.sin(a) * 246} />;
            })}
          </g>
          <circle className="ring2 spin-rev" cx="260" cy="260" r="196" />
          <circle className="ring3" cx="260" cy="260" r="150" />
          {/* head outline with a few inner contours */}
          <g className="head">
            <ellipse cx="260" cy="262" rx="104" ry="128" />
            <ellipse cx="260" cy="262" rx="84" ry="108" />
            <path d="M260 154 V370 M176 262 H344" />
            <path d="M205 214 Q260 190 315 214 M205 310 Q260 334 315 310" />
          </g>
        </svg>
        <div className="beam" />
        <div className="hud mono h1">AXIAL 224 &times; 224</div>
        <div className="hud mono h2">CLASSES 4</div>
      </div>
    </section>
  );
}
