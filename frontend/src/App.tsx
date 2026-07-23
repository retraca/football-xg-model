import { useEffect, useState } from "react";
import { Pitch, type Shot } from "./Pitch";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8010";

type Performance = {
  n_shots: number;
  n_goals: number;
  conversion_rate: number;
  auc_logreg: number;
  auc_mlp: number;
  auc_statsbomb_reference: number;
  note: string;
};

function App() {
  const [shots, setShots] = useState<Shot[]>([]);
  const [performance, setPerformance] = useState<Performance | null>(null);
  const [clickMarker, setClickMarker] = useState<{ x: number; y: number; xg: number } | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([
      fetch(`${API_BASE}/shots`).then((r) => r.json()),
      fetch(`${API_BASE}/model-performance`).then((r) => r.json()),
    ])
      .then(([shotsData, perfData]) => {
        setShots(shotsData);
        setPerformance(perfData);
        setLoading(false);
      })
      .catch(() => {
        setError(
          `Couldn't reach the API at ${API_BASE}. Run the backend first: ` +
            "cd backend/app && uvicorn main:app --port 8010"
        );
        setLoading(false);
      });
  }, []);

  async function handlePitchClick(x: number, y: number) {
    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ x, y, body_part: "Right Foot", shot_type: "Open Play" }),
    });
    const data = await res.json();
    setClickMarker({ x, y, xg: data.xg_mlp });
  }

  return (
    <div style={{ maxWidth: 900, margin: "0 auto", padding: 24, fontFamily: "system-ui, sans-serif" }}>
      <h1 style={{ marginBottom: 4 }}>⚽ Expected Goals (xG) Model</h1>
      <p style={{ color: "#666", marginTop: 0 }}>
        Trained on real 2022 FIFA World Cup shot data (
        <a href="https://github.com/statsbomb/open-data" target="_blank" rel="noreferrer">
          StatsBomb open data
        </a>
        ) — logistic regression and a PyTorch MLP, from scratch, no pretrained xG used as input.
      </p>

      {error && <p style={{ color: "crimson" }}>{error}</p>}

      {performance && (
        <div style={{ display: "flex", gap: 16, margin: "16px 0", flexWrap: "wrap" }}>
          <Stat label="Shots analyzed" value={performance.n_shots.toString()} />
          <Stat label="Goals" value={performance.n_goals.toString()} />
          <Stat label="Conversion rate" value={`${(performance.conversion_rate * 100).toFixed(1)}%`} />
          <Stat label="Logistic reg. AUC" value={performance.auc_logreg.toFixed(3)} />
          <Stat label="MLP AUC" value={performance.auc_mlp.toFixed(3)} />
          <Stat label="StatsBomb ref. AUC" value={performance.auc_statsbomb_reference.toFixed(3)} />
        </div>
      )}

      {loading ? (
        <p>Loading real shot data…</p>
      ) : (
        <>
          <p style={{ fontSize: 14 }}>
            Click anywhere on the pitch to get a live xG prediction for a right-footed open-play shot from that spot.
            {clickMarker && (
              <b>
                {" "}
                → predicted xG: {clickMarker.xg.toFixed(3)}
              </b>
            )}
          </p>
          <Pitch shots={shots} onPitchClick={handlePitchClick} clickMarker={clickMarker} />
        </>
      )}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div style={{ background: "#f4f4f4", padding: "8px 14px", borderRadius: 6 }}>
      <div style={{ fontSize: 11, color: "#888", textTransform: "uppercase" }}>{label}</div>
      <div style={{ fontSize: 18, fontWeight: 600 }}>{value}</div>
    </div>
  );
}

export default App;
