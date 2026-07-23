import { useState } from "react";

// StatsBomb pitch coordinate system: 120 (length) x 80 (width) yards,
// attacking goal at x=120. We only ever plot the attacking third here.
const PITCH_LENGTH = 120;
const PITCH_WIDTH = 80;

export type Shot = {
  match_id: number;
  player: string;
  team: string;
  minute: number;
  x: number;
  y: number;
  body_part: string;
  shot_type: string;
  outcome: string;
  goal: number;
  statsbomb_xg: number | null;
  our_xg_logreg: number;
  our_xg_mlp: number;
};

function xgColor(xg: number): string {
  // low xG = cool blue, high xG = warm red
  const clamped = Math.max(0, Math.min(1, xg));
  const hue = 220 - clamped * 220; // 220 (blue) -> 0 (red)
  return `hsl(${hue}, 80%, 50%)`;
}

export function Pitch({
  shots,
  onPitchClick,
  clickMarker,
}: {
  shots: Shot[];
  onPitchClick: (x: number, y: number) => void;
  clickMarker: { x: number; y: number; xg: number } | null;
}) {
  const [hovered, setHovered] = useState<Shot | null>(null);

  // only render the attacking third (x from 80 to 120) since that's where
  // essentially all shots happen -- keeps the visualization readable
  const viewX0 = 78;

  function handleClick(e: React.MouseEvent<SVGSVGElement>) {
    const svg = e.currentTarget;
    const rect = svg.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width;
    const py = (e.clientY - rect.top) / rect.height;
    const pitchX = viewX0 + px * (PITCH_LENGTH - viewX0);
    const pitchY = py * PITCH_WIDTH;
    onPitchClick(Math.round(pitchX * 10) / 10, Math.round(pitchY * 10) / 10);
  }

  return (
    <div style={{ position: "relative" }}>
      <svg
        viewBox={`${viewX0} 0 ${PITCH_LENGTH - viewX0} ${PITCH_WIDTH}`}
        style={{ width: "100%", height: "auto", background: "#1b3a2b", cursor: "crosshair" }}
        onClick={handleClick}
      >
        {/* pitch markings */}
        <rect x={viewX0} y={0} width={PITCH_LENGTH - viewX0} height={PITCH_WIDTH} fill="none" stroke="#ffffff55" strokeWidth={0.3} />
        {/* penalty box */}
        <rect x={102} y={18} width={18} height={44} fill="none" stroke="#ffffff88" strokeWidth={0.3} />
        {/* six-yard box */}
        <rect x={114} y={30} width={6} height={20} fill="none" stroke="#ffffff88" strokeWidth={0.3} />
        {/* penalty spot */}
        <circle cx={108} cy={40} r={0.4} fill="#ffffff88" />
        {/* goal */}
        <line x1={120} y1={36} x2={120} y2={44} stroke="#ffffff" strokeWidth={0.8} />

        {shots.map((s, i) => (
          <circle
            key={i}
            cx={s.x}
            cy={s.y}
            r={s.goal ? 1.1 : 0.7}
            fill={xgColor(s.our_xg_mlp)}
            stroke={s.goal ? "#fff" : "none"}
            strokeWidth={s.goal ? 0.3 : 0}
            opacity={0.85}
            onMouseEnter={() => setHovered(s)}
            onMouseLeave={() => setHovered(null)}
          />
        ))}

        {clickMarker && (
          <g>
            <circle cx={clickMarker.x} cy={clickMarker.y} r={1.3} fill="none" stroke="#fff" strokeWidth={0.4} />
            <circle cx={clickMarker.x} cy={clickMarker.y} r={0.4} fill="#fff" />
          </g>
        )}
      </svg>

      {hovered && (
        <div
          style={{
            position: "absolute", top: 8, left: 8, background: "#0008", color: "#fff",
            padding: "6px 10px", fontSize: 12, borderRadius: 4, pointerEvents: "none",
          }}
        >
          <b>{hovered.player}</b> ({hovered.team}), {hovered.minute}'<br />
          {hovered.outcome} · our xG {hovered.our_xg_mlp.toFixed(2)} · StatsBomb xG{" "}
          {hovered.statsbomb_xg?.toFixed(2) ?? "n/a"}
        </div>
      )}
    </div>
  );
}
