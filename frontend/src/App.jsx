import { useEffect, useState } from "react";
import { fetchMetrics, USE_MOCK } from "./api.js";
import Nav from "./components/Nav.jsx";
import Hero from "./components/Hero.jsx";
import Analyzer from "./components/Analyzer.jsx";
import HowItWorks from "./components/HowItWorks.jsx";
import Classes from "./components/Classes.jsx";
import Performance from "./components/Performance.jsx";
import Limits from "./components/Limits.jsx";

export default function App() {
  const [metrics, setMetrics] = useState(null);
  useEffect(() => { fetchMetrics().then(setMetrics); }, []);

  return (
    <>
      <Nav />
      {USE_MOCK && <div className="demo mono">DEMO DATA. The backend is not used and nothing shown is a real model result.</div>}
      <main>
        <Hero metrics={metrics} />
        <Analyzer />
        <HowItWorks />
        <Classes metrics={metrics} />
        <Performance metrics={metrics} />
        <Limits />
      </main>
      <footer className="foot">
        <strong>Student project. Not a medical device.</strong>
        <span>
          Built with PyTorch, FastAPI and React. Trained on the Kaggle Brain Tumor MRI Dataset. Do not use any
          output for diagnosis or treatment decisions.
        </span>
      </footer>
    </>
  );
}
