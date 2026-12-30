export default function Nav() {
  return (
    <header className="nav">
      <a className="logo" href="#top"><span className="dot" />Brain MRI Classifier</a>
      <nav>
        <a href="#analyze">Analyze</a>
        <a href="#how">How it works</a>
        <a href="#classes">Classes</a>
        <a href="#performance">Performance</a>
        <a href="#limits">Limits</a>
      </nav>
      <div className="disclaimer">Student project. Not a medical device.</div>
    </header>
  );
}
