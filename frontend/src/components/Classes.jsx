import { useState } from "react";
import useReveal from "../hooks/useReveal.js";

// General background only. Kept cautious on purpose.
const INFO = {
  glioma: {
    name: "Glioma",
    what: "A tumor that starts in glial cells, the supporting cells inside brain tissue itself.",
    where: "Within the brain tissue. Behaviour ranges from slow-growing to aggressive.",
  },
  meningioma: {
    name: "Meningioma",
    what: "A tumor of the meninges, the protective membranes that wrap the brain.",
    where: "Usually against the brain's surface or the skull. Many grow slowly and are benign.",
  },
  pituitary: {
    name: "Pituitary tumor",
    what: "A tumor of the pituitary gland, a small gland that controls many hormones.",
    where: "At the base of the brain, behind the nose. It can cause hormone or vision problems.",
  },
  notumor: {
    name: "No tumor pattern",
    what: "The model found none of the three tumor patterns it was trained on.",
    where: "This does not prove a scan is healthy. Other conditions can exist.",
  },
};

export default function Classes({ metrics }) {
  const [active, setActive] = useState("meningioma");
  const ref = useReveal();
  const info = INFO[active];
  const m = metrics?.per_class?.[active];

  return (
    <section className="section reveal" id="classes" ref={ref}>
      <div className="section-head">
        <p className="kicker mono">03 &middot; THE FOUR CLASSES</p>
        <h2>What the model can say</h2>
      </div>
      <div className="classes">
        <div className="tabs" role="tablist">
          {Object.entries(INFO).map(([k, v]) => (
            <button key={k} role="tab" aria-selected={active === k} className={active === k ? "on" : ""} onClick={() => setActive(k)}>
              {v.name}
            </button>
          ))}
        </div>
        <div className="class-card" key={active}>
          <h3>{info.name}</h3>
          <p>{info.what}</p>
          <p className="dim">{info.where}</p>
          {m && (
            <div className="mini">
              <div><span className="mono">RECALL</span><b>{(m.recall * 100).toFixed(1)}%</b></div>
              <div><span className="mono">PRECISION</span><b>{(m.precision * 100).toFixed(1)}%</b></div>
              <div><span className="mono">TEST IMAGES</span><b>{m.support}</b></div>
            </div>
          )}
          <p className="dim small">General background only. Numbers are this model's measured results on its test set.</p>
        </div>
      </div>
    </section>
  );
}
