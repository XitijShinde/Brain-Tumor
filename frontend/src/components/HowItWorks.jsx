import useReveal from "../hooks/useReveal.js";

const STEPS = [
  ["Load", "Your slice is resized to 224 × 224 pixels, converted to 3 channels and normalised the same way as the training images."],
  ["Classify", "A Swin-Tiny transformer, pre-trained on ImageNet and fine-tuned on about 5,000 training slices, scores four classes."],
  ["Explain", "To build the heatmap, small patches of the image are hidden one at a time. Where hiding a patch lowers the score most, the map turns red."],
  ["Describe", "On request, an AI assistant turns the numbers into plain language. It never sees the image, and it is told not to diagnose."],
];

export default function HowItWorks() {
  const ref = useReveal();
  return (
    <section className="section reveal" id="how" ref={ref}>
      <div className="section-head">
        <p className="kicker mono">02 &middot; HOW IT WORKS</p>
        <h2>From pixels to a reason</h2>
      </div>
      <ol className="steps">
        {STEPS.map(([title, text], i) => (
          <li key={title} style={{ transitionDelay: `${i * 80}ms` }}>
            <span className="num mono">{String(i + 1).padStart(2, "0")}</span>
            <h3>{title}</h3>
            <p>{text}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}
