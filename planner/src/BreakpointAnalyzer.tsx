// Breakpoint analyzer (T45) — UI piece.
//
// Lives inside the Recommend tab as a secondary section under the
// accepted/rejected lists. The user picks an axis (n_ctx, min users,
// max PPL, max decode ms); the component sweeps that axis across a
// default range, recomputes the top recommendation per point, and
// renders:
//   1. A step-plot showing the winner at each sweep value (color-coded
//      by (model, scheme) pair).
//   2. A compact table of breakpoints — points where the winner
//      actually changes identity.

import { useMemo, useState } from "react";

import {
  axisLabel,
  candidateLabel,
  defaultSweepRange,
  sweepRecommendation,
  type Breakpoint,
  type SweepAxis,
  type SweepPoint,
  type SweepResult,
} from "./breakpoints";
import { formatInt } from "./format";
import type { Measurement } from "./measurements";
import type { Requirements } from "./recommend";

const AXIS_OPTIONS: Array<{ id: SweepAxis; label: string }> = [
  { id: "n_ctx", label: "Context length" },
  { id: "min_users", label: "Min users" },
  { id: "max_ppl", label: "Max perplexity" },
  { id: "max_decode_ms", label: "Max decode ms/token" },
];

export function BreakpointAnalyzer({
  baseReq,
  measurements,
}: {
  baseReq: Requirements;
  measurements: Measurement[];
}) {
  const [axis, setAxis] = useState<SweepAxis>("n_ctx");

  const result = useMemo<SweepResult>(() => {
    return sweepRecommendation(baseReq, axis, defaultSweepRange(axis), measurements);
  }, [baseReq, axis, measurements]);

  return (
    <section className="breakpoint-analyzer">
      <h2 className="ranked-title">Breakpoint analyzer</h2>
      <p className="muted">
        Sweep one axis over a default range and watch how the top
        recommendation flips. The breakpoint list below highlights
        exactly where identity changes — model, scheme, GPU, or
        feasibility.
      </p>

      <div className="breakpoint-axis-picker">
        <label>
          Sweep axis
          <select value={axis} onChange={(e) => setAxis(e.target.value as SweepAxis)}>
            {AXIS_OPTIONS.map((o) => (
              <option key={o.id} value={o.id}>
                {o.label}
              </option>
            ))}
          </select>
        </label>
      </div>

      <StepPlot result={result} />
      <BreakpointList breakpoints={result.breakpoints} axis={axis} />
    </section>
  );
}

const PLOT_COLORS = [
  "#2563EB",
  "#D97706",
  "#059669",
  "#DC2626",
  "#7C3AED",
  "#DB2777",
  "#0891B2",
  "#CA8A04",
];

function StepPlot({ result }: { result: SweepResult }) {
  // Assign a color per unique (model_id, scheme) winner identity.
  const colorForKey = useMemo(() => {
    const m = new Map<string, string>();
    for (const p of result.points) {
      if (!p.winner) continue;
      const key = `${p.winner.model.id}::${p.winner.scheme}`;
      if (!m.has(key)) m.set(key, PLOT_COLORS[m.size % PLOT_COLORS.length]!);
    }
    return m;
  }, [result]);

  const uniqueWinners = [...colorForKey.keys()];
  const rowHeight = 18;
  const leftPad = 8;
  const rightPad = 8;
  const topPad = 10;
  const bottomPad = 24;
  const width = 760;
  const plotHeight = Math.max(uniqueWinners.length, 1) * rowHeight;
  const totalHeight = topPad + plotHeight + bottomPad;
  const xWidth = width - leftPad - rightPad;

  const xFor = (i: number) =>
    leftPad + (result.points.length <= 1 ? 0 : (i / (result.points.length - 1)) * xWidth);

  // Place each unique winner on its own row.
  const rowFor = (p: SweepPoint): number | null => {
    if (!p.winner) return null;
    const key = `${p.winner.model.id}::${p.winner.scheme}`;
    const idx = uniqueWinners.indexOf(key);
    return idx < 0 ? null : topPad + idx * rowHeight + rowHeight / 2;
  };

  return (
    <div className="breakpoint-plot">
      <svg className="chart-svg" viewBox={`0 0 ${width} ${totalHeight}`} role="img" aria-label="Breakpoint step plot">
        {/* row backgrounds */}
        {uniqueWinners.map((key, i) => (
          <g key={key}>
            <rect
              x={leftPad}
              y={topPad + i * rowHeight}
              width={xWidth}
              height={rowHeight}
              fill={i % 2 ? "#FAFAFB" : "#F4F4F5"}
            />
            <text
              x={leftPad + 4}
              y={topPad + i * rowHeight + rowHeight / 2 + 4}
              className="legend-text"
            >
              {key.split("::")[1]}
            </text>
          </g>
        ))}
        {/* points + connectors */}
        {result.points.map((p, i) => {
          const y = rowFor(p);
          if (y === null) {
            // infeasible — plot a cross at the bottom
            return (
              <g key={`inf-${i}`}>
                <text x={xFor(i)} y={totalHeight - bottomPad + 2} textAnchor="middle" fill="#B91C1C">✗</text>
              </g>
            );
          }
          const key = `${p.winner!.model.id}::${p.winner!.scheme}`;
          const color = colorForKey.get(key) ?? "#555";
          const prev = i > 0 ? result.points[i - 1]! : null;
          const prevY = prev ? rowFor(prev) : null;
          return (
            <g key={`pt-${i}`}>
              {prev && prevY !== null && (
                <line
                  x1={xFor(i - 1)}
                  y1={prevY}
                  x2={xFor(i)}
                  y2={y}
                  stroke={color}
                  strokeWidth={2}
                  opacity={0.6}
                />
              )}
              <circle cx={xFor(i)} cy={y} r={5} fill={color}>
                <title>
                  {p.value} → {candidateLabel(p.winner)}
                </title>
              </circle>
            </g>
          );
        })}
        {/* x-axis labels */}
        {result.points.map((p, i) => (
          <text
            key={`xl-${i}`}
            x={xFor(i)}
            y={totalHeight - 4}
            textAnchor="middle"
            className="legend-text"
          >
            {formatInt(p.value)}
          </text>
        ))}
      </svg>
    </div>
  );
}

function BreakpointList({
  breakpoints,
  axis,
}: {
  breakpoints: Breakpoint[];
  axis: SweepAxis;
}) {
  if (breakpoints.length === 0) {
    return (
      <p className="muted">
        No breakpoints across this sweep — the top recommendation is
        stable for every value of {axisLabel(axis).toLowerCase()}.
      </p>
    );
  }
  return (
    <table className="breakpoint-table">
      <thead>
        <tr>
          <th>At {axisLabel(axis).toLowerCase()}</th>
          <th>From</th>
          <th>To</th>
          <th>Reason</th>
        </tr>
      </thead>
      <tbody>
        {breakpoints.map((b, i) => (
          <tr key={i}>
            <td>
              {formatInt(b.from.value)} → <strong>{formatInt(b.to.value)}</strong>
            </td>
            <td><code>{candidateLabel(b.from.winner)}</code></td>
            <td><code>{candidateLabel(b.to.winner)}</code></td>
            <td className="breakpoint-reason">{b.reason}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
