// Plain-language notes written by an AI model from the model's numbers (never the image).
// The AI answers in short paragraphs that start with a heading and a colon.
function Sections({ text }) {
  return text.split(/\n\s*\n|\n(?=[A-Z][^:\n]{3,45}:)/).filter(Boolean).map((para, i) => {
    const m = para.match(/^([^:\n]{3,45}):\s*([\s\S]*)$/);
    return (
      <div className="sec" key={i}>
        {m ? <><h3>{m[1]}</h3><p>{m[2]}</p></> : <p>{para}</p>}
      </div>
    );
  });
}

export default function Notes({ state, onAsk }) {
  return (
    <section className="block">
      <h2 className="label">Plain-language notes</h2>

      {state.status === "idle" && (
        <>
          <p className="fine lead">
            An AI assistant can explain this result: what was detected, what the condition is, where the
            model focused and how far to trust it. It sees the class, the probabilities and a short
            description of the heatmap, never the image.
          </p>
          <button className="btn" onClick={onAsk}>Write the notes</button>
        </>
      )}

      {state.status === "loading" && (
        <div><span className="mono">WRITING</span><div className="bar-indeterminate dark" /></div>
      )}

      {state.status === "error" && (
        <>
          <p className="note err">{state.error}</p>
          <button className="btn ghost" onClick={onAsk}>Try again</button>
        </>
      )}

      {state.status === "done" && (
        <>
          <div className="notes"><Sections text={state.text} /></div>
          <p className="fine">Written by an AI model ({state.provider}). It can be wrong and is not medical advice.</p>
        </>
      )}
    </section>
  );
}
