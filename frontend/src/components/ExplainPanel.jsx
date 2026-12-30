// Space for a plain-language explanation written by an AI model (Gemini or Grok).
// The browser only calls our own backend (/explain); the AI key stays on the server.
// The AI answers in short paragraphs that start with a heading and a colon.
// Show the heading in bold so the text is easy to scan.
function Sections({ text }) {
  return text.split(/\n\s*\n|\n(?=[A-Z][^:\n]{3,45}:)/).filter(Boolean).map((para, i) => {
    const m = para.match(/^([^:\n]{3,45}):\s*([\s\S]*)$/);
    return (
      <p key={i} className="ai-para">
        {m ? <><strong>{m[1]}</strong><br />{m[2]}</> : para}
      </p>
    );
  });
}

export default function ExplainPanel({ state, onAsk }) {
  return (
    <div className="card">
      <h2>4. AI explanation</h2>

      {state.status === "idle" && (
        <>
          <p className="muted">
            Ask an AI assistant to explain this result in plain language. It sees the
            predicted class, the probabilities and a short description of the heatmap, never your image.
          </p>
          <button className="primary" onClick={onAsk}>Explain with AI</button>
        </>
      )}

      {state.status === "loading" && <p className="muted">Writing an explanation…</p>}

      {state.status === "error" && (
        <>
          <div className="alert error">{state.error}</div>
          <button className="ghost" onClick={onAsk}>Try again</button>
        </>
      )}

      {state.status === "done" && (
        <>
          <div className="ai-text"><Sections text={state.text} /></div>
          <p className="muted">
            Written by an AI model ({state.provider}). It can be wrong and is not medical advice.
          </p>
        </>
      )}
    </div>
  );
}
