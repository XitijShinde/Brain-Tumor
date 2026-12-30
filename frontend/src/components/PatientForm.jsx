// Optional details. They are NOT used by the image classifier.
// They are only sent (together with the result) to the AI that writes the explanation.
export default function PatientForm({ value, onChange }) {
  const set = (key) => (e) => onChange({ ...value, [key]: e.target.value });
  return (
    <div className="card">
      <h2>Optional details</h2>
      <p className="muted" style={{ marginTop: 0 }}>
        These do not change the image prediction. If you click "Explain with AI", they are
        sent with the result to an AI service (Google Gemini, or xAI Grok as a backup) to
        give context. The image itself is never sent. Leave them empty if you prefer.
      </p>
      <div className="form-row">
        <label>
          Age
          <input type="number" min="0" max="120" value={value.age} onChange={set("age")} placeholder="e.g. 45" />
        </label>
        <label>
          Sex
          <select value={value.sex} onChange={set("sex")}>
            <option value="">Prefer not to say</option>
            <option value="female">Female</option>
            <option value="male">Male</option>
            <option value="other">Other</option>
          </select>
        </label>
      </div>
      <label className="full">
        Symptoms (optional, max 300 characters)
        <textarea
          rows="3"
          maxLength={300}
          value={value.symptoms}
          onChange={set("symptoms")}
          placeholder="e.g. headaches for 3 weeks"
        />
      </label>
    </div>
  );
}
