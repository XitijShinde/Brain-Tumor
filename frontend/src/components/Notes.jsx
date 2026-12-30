// Plain-language notes written by an AI model from the model's numbers (never the image).
// The AI answers in short paragraphs that start with a heading and a colon.
function Sections({ text }) {
  return text.split(/\n\s*\n|\n(?=[A-Z][^:\n]{3,45}:)/).filter(Boolean).map((para, i) => {
    const m = para.match(/^([^:\n]{3,45}):\s*([\s\S]*)$/);
    return (
      <div className="sec" key={i} style={{ animationDelay: `${i * 90}ms` }}>
        {m ? <><h4>{m[1]}</h4><p>{m[2]}</p></> : <p>{para}</p>}
      </div>
    );
  });
}

export default function Notes({ state, onAsk }) {
  return (
    <div className="panel">
      <p className="kicker mono">PLAIN-LANGUAGE NOTES</p>
      {state.status === "idle" && (
        <>
          <p className="dim lead">
            An AI assistant can explain this result: what was detected, what the condition is, where the model
            focused and how far to trust it. It sees the class, the probabilities and a short description of
            the heatmap, never the image.
          </p>
          <button className="btn primary" onClick={onAsk}>Write the notes</button>
        </>
      )}
      {state.status === "loading" && (
        <div className="writing"><span className="mono">WRITING</span><div className="shimmer" /><div className="shimmer s2" /><div className="shimmer s3" /></div>
      )}
      {state.status === "error" && (
        <>
          <p className="alert err">{state.error}</p>
          <button className="btn quiet" onClick={onAsk}>Try again</button>
        </>
      )}
      {state.status === "done" && (
        <>
          <div className="notes"><Sections text={state.text} /></div>
          <p className="dim small">Written by an AI model ({state.provider}). It can be wrong and is not medical advice.</p>
        </>
      )}
    </div>
  );
}
