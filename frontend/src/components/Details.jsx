// Optional details. They are NOT used by the image classifier; they only give the
// AI notes some context, and are sent only if you ask for the notes.
export default function Details({ value, onChange }) {
  const set = (key) => (e) => onChange({ ...value, [key]: e.target.value });
  return (
    <details className="details">
      <summary>Optional patient details</summary>
      <p className="dim small">
        These do not change the image result. If you ask for notes, they are sent with the result to an AI
        service (Google Gemini, or xAI Grok as backup). The image is never sent.
      </p>
      <div className="row">
        <label>Age
          <input type="number" min="0" max="120" value={value.age} onChange={set("age")} />
        </label>
        <label>Sex
          <select value={value.sex} onChange={set("sex")}>
            <option value="">Not stated</option>
            <option value="female">Female</option>
            <option value="male">Male</option>
            <option value="other">Other</option>
          </select>
        </label>
      </div>
      <label>Symptoms (max 300 characters)
        <textarea rows="2" maxLength={300} value={value.symptoms} onChange={set("symptoms")} />
      </label>
    </details>
  );
}
