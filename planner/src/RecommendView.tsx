// Recommend tab (T40) — prescriptive planner. User states requirements;
// the view enumerates the full (model × scheme × gpu) grid and ranks
// the feasible candidates by $/user/month.
//
// The view intentionally shows BOTH accepted and rejected lists —
// rejection is the educational signal. "Why didn't int4-fakequant
// make the cut?" is more useful than "here's the winner".

import { useMemo, useState } from "react";

import { BreakpointAnalyzer } from "./BreakpointAnalyzer";
import { ALL_SCHEMES, type Scheme } from "./capacity";
import { DEFAULT_UTILISATION } from "./economics";
import { formatInt } from "./format";
import { type Dataset, type Measurement } from "./measurements";
import { KNOWN_MODELS } from "./models";
import { RECOMMEND_PRESETS, type RecommendPreset } from "./presets";
import { recommend, type Candidate, type Requirements } from "./recommend";

const N_CTX_CHOICES = [256, 512, 1024, 2048, 4096, 8192];
const DEFAULT_MIN_USERS = 500;
const DEFAULT_N_CTX = 1024;
const DEFAULT_OVERHEAD_MB = 650;

export function RecommendView({ dataset }: { dataset: Dataset | null }) {
  const [minUsers, setMinUsers] = useState(DEFAULT_MIN_USERS);
  const [nCtx, setNCtx] = useState(DEFAULT_N_CTX);
  const [overheadMb, setOverheadMb] = useState(DEFAULT_OVERHEAD_MB);
  const [utilisation, setUtilisation] = useState(DEFAULT_UTILISATION);
  const [maxPpl, setMaxPpl] = useState<number | "">("");
  const [maxDecodeMs, setMaxDecodeMs] = useState<number | "">("");
  const [modelFilter, setModelFilter] = useState<Set<string>>(
    new Set(KNOWN_MODELS.map((m) => m.id)),
  );
  const [schemeFilter, setSchemeFilter] = useState<Set<Scheme>>(
    new Set(ALL_SCHEMES),
  );
  const [activePreset, setActivePreset] = useState<string | null>(null);

  function applyPreset(p: RecommendPreset) {
    const v = p.values;
    if (v.minUsers !== undefined) setMinUsers(v.minUsers);
    if (v.nCtx !== undefined) setNCtx(v.nCtx);
    if (v.overheadMb !== undefined) setOverheadMb(v.overheadMb);
    if (v.utilisation !== undefined) setUtilisation(v.utilisation);
    if (v.maxPpl !== undefined) setMaxPpl(v.maxPpl);
    if (v.maxDecodeMs !== undefined) setMaxDecodeMs(v.maxDecodeMs);
    if (v.modelFilter !== undefined) setModelFilter(new Set(v.modelFilter));
    if (v.schemeFilter !== undefined) setSchemeFilter(new Set(v.schemeFilter));
    setActivePreset(p.id);
  }

  // Clear the active-preset highlight whenever the reader touches any
  // control — the state no longer matches the preset.
  function clearPreset() {
    if (activePreset !== null) setActivePreset(null);
  }

  // Pull measurements out of the loaded dataset so the quality gates
  // can actually do work. If the dataset hasn't loaded yet we pass an
  // empty list — every row then gets the "unmeasured" tag.
  const measurements: Measurement[] = useMemo(
    () => dataset?.measurements ?? [],
    [dataset],
  );

  const result = useMemo(() => {
    try {
      return recommend(
        {
          minConcurrentUsers: minUsers,
          nCtx,
          modelCandidates: [...modelFilter],
          schemeCandidates: [...schemeFilter],
          overheadBytes: Math.round(overheadMb * 1024 * 1024),
          utilisation,
          maxPerplexity: maxPpl === "" ? undefined : maxPpl,
          maxDecodeMsPerToken: maxDecodeMs === "" ? undefined : maxDecodeMs,
        },
        measurements,
      );
    } catch {
      return null;
    }
  }, [
    minUsers,
    nCtx,
    overheadMb,
    utilisation,
    maxPpl,
    maxDecodeMs,
    modelFilter,
    schemeFilter,
    measurements,
  ]);

  return (
    <>
      <p className="lede">
        Say what you need and the planner ranks the whole{" "}
        <code>(model × scheme × GPU)</code> grid by $/user/month. Quality
        constraints are enforced only against cells that have a committed
        measurement — unmeasured rows pass the gate and get the{" "}
        <code>unmeasured</code> tag so you can treat them with the right
        amount of suspicion.
      </p>

      <PresetBar active={activePreset} onPick={applyPreset} />

      <RequirementsForm
        minUsers={minUsers}
        setMinUsers={(v) => { setMinUsers(v); clearPreset(); }}
        nCtx={nCtx}
        setNCtx={(v) => { setNCtx(v); clearPreset(); }}
        overheadMb={overheadMb}
        setOverheadMb={(v) => { setOverheadMb(v); clearPreset(); }}
        utilisation={utilisation}
        setUtilisation={(v) => { setUtilisation(v); clearPreset(); }}
        maxPpl={maxPpl}
        setMaxPpl={(v) => { setMaxPpl(v); clearPreset(); }}
        maxDecodeMs={maxDecodeMs}
        setMaxDecodeMs={(v) => { setMaxDecodeMs(v); clearPreset(); }}
        modelFilter={modelFilter}
        setModelFilter={(v) => { setModelFilter(v); clearPreset(); }}
        schemeFilter={schemeFilter}
        setSchemeFilter={(v) => { setSchemeFilter(v); clearPreset(); }}
      />

      {!result ? (
        <section className="placeholder">Enter requirements to begin.</section>
      ) : result.accepted.length === 0 ? (
        <section className="placeholder">
          <strong>No feasible configuration at these constraints.</strong>{" "}
          {result.rejected.length > 0 ? (
            <>See the rejected list below — tighten budget, pick a smaller
              model, or raise the quality floor to let something pass.</>
          ) : (
            <>No candidates were enumerated — did you deselect all models or
              schemes?</>
          )}
        </section>
      ) : (
        <>
          <WinnerCard top={result.accepted[0]!} />
          <RankedList title="Accepted" rows={result.accepted.slice(0, 12)} showCost />
        </>
      )}

      {result && result.rejected.length > 0 && (
        <RankedList
          title={`Rejected (${result.rejected.length})`}
          rows={result.rejected.slice(0, 12)}
          showCost
          showReason
        />
      )}

      <BreakpointAnalyzer
        baseReq={
          {
            minConcurrentUsers: minUsers,
            nCtx,
            modelCandidates: [...modelFilter],
            schemeCandidates: [...schemeFilter],
            overheadBytes: Math.round(overheadMb * 1024 * 1024),
            utilisation,
            maxPerplexity: maxPpl === "" ? undefined : maxPpl,
            maxDecodeMsPerToken: maxDecodeMs === "" ? undefined : maxDecodeMs,
          } satisfies Requirements
        }
        measurements={measurements}
      />
    </>
  );
}

interface RequirementsFormProps {
  minUsers: number;
  setMinUsers: (v: number) => void;
  nCtx: number;
  setNCtx: (v: number) => void;
  overheadMb: number;
  setOverheadMb: (v: number) => void;
  utilisation: number;
  setUtilisation: (v: number) => void;
  maxPpl: number | "";
  setMaxPpl: (v: number | "") => void;
  maxDecodeMs: number | "";
  setMaxDecodeMs: (v: number | "") => void;
  modelFilter: Set<string>;
  setModelFilter: (v: Set<string>) => void;
  schemeFilter: Set<Scheme>;
  setSchemeFilter: (v: Set<Scheme>) => void;
}

function RequirementsForm(p: RequirementsFormProps) {
  const toggleModel = (id: string) => {
    const next = new Set(p.modelFilter);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    p.setModelFilter(next);
  };
  const toggleScheme = (s: Scheme) => {
    const next = new Set(p.schemeFilter);
    if (next.has(s)) next.delete(s);
    else next.add(s);
    p.setSchemeFilter(next);
  };
  return (
    <section className="controls recommend-form">
      <label>
        Min concurrent users
        <input
          type="number"
          min={0}
          step={10}
          value={p.minUsers}
          onChange={(e) => p.setMinUsers(Math.max(0, Number(e.target.value) || 0))}
        />
      </label>

      <label>
        Context length (tokens)
        <select value={p.nCtx} onChange={(e) => p.setNCtx(Number(e.target.value))}>
          {N_CTX_CHOICES.map((n) => (
            <option key={n} value={n}>
              {n.toLocaleString()}
            </option>
          ))}
        </select>
      </label>

      <label>
        Max perplexity (optional)
        <input
          type="number"
          min={0}
          step={0.1}
          value={p.maxPpl}
          placeholder="no floor"
          onChange={(e) => {
            const v = e.target.value;
            p.setMaxPpl(v === "" ? "" : Math.max(0, Number(v) || 0));
          }}
        />
      </label>

      <label>
        Max decode ms/token (optional)
        <input
          type="number"
          min={0}
          step={1}
          value={p.maxDecodeMs}
          placeholder="no ceiling"
          onChange={(e) => {
            const v = e.target.value;
            p.setMaxDecodeMs(v === "" ? "" : Math.max(0, Number(v) || 0));
          }}
        />
      </label>

      <label>
        Runtime overhead (MiB)
        <input
          type="number"
          min={0}
          max={100_000}
          step={50}
          value={p.overheadMb}
          onChange={(e) =>
            p.setOverheadMb(Math.max(0, Number(e.target.value) || 0))
          }
        />
      </label>

      <label>
        Utilisation (0..1)
        <input
          type="number"
          min={0}
          max={1}
          step={0.05}
          value={p.utilisation}
          onChange={(e) =>
            p.setUtilisation(
              Math.min(1, Math.max(0, Number(e.target.value) || 0)),
            )
          }
        />
      </label>

      <fieldset className="compare-models">
        <legend>Candidate models</legend>
        {KNOWN_MODELS.map((m) => (
          <label key={m.id} className="compare-model-check">
            <input
              type="checkbox"
              checked={p.modelFilter.has(m.id)}
              onChange={() => toggleModel(m.id)}
            />
            <code>{m.id}</code>
          </label>
        ))}
      </fieldset>

      <fieldset className="compare-models">
        <legend>Candidate schemes</legend>
        {ALL_SCHEMES.map((s) => (
          <label key={s} className="compare-model-check">
            <input
              type="checkbox"
              checked={p.schemeFilter.has(s)}
              onChange={() => toggleScheme(s)}
            />
            <code>{s}</code>
          </label>
        ))}
      </fieldset>
    </section>
  );
}

function WinnerCard({ top }: { top: Candidate }) {
  return (
    <section className="winner-card">
      <div className="winner-headline">
        <code>{top.model.id}</code> · <code>{top.scheme}</code> ·{" "}
        <code>{top.gpu.id}</code>
      </div>
      <div className="winner-stats">
        <span>
          <strong>${top.usdPerUserPerMonth.toFixed(3)}</strong>/user/mo
        </span>
        <span>{formatInt(top.users)} concurrent users</span>
        <span className="muted">
          ${top.monthlyCostUsd.toFixed(0)}/mo instance ·{" "}
          {top.gpu.name}
        </span>
      </div>
      {top.qualityGate && (
        <div className="muted">
          Quality gate: <code>{top.qualityGate}</code>
        </div>
      )}
    </section>
  );
}

function RankedList({
  title,
  rows,
  showCost,
  showReason,
}: {
  title: string;
  rows: Candidate[];
  showCost?: boolean;
  showReason?: boolean;
}) {
  return (
    <section className="results">
      <h2 className="ranked-title">{title}</h2>
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Model</th>
            <th>Scheme</th>
            <th>GPU</th>
            <th className="num">Users</th>
            {showCost && <th className="num">$/user/mo</th>}
            {showReason && <th>Reason</th>}
            <th>Gate</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((c, i) => (
            <tr key={`${c.model.id}-${c.scheme}-${c.gpu.id}`}>
              <td>{i + 1}</td>
              <td>
                <code>{c.model.id}</code>
              </td>
              <td>
                <code>{c.scheme}</code>
              </td>
              <td>
                <code>{c.gpu.id}</code>
              </td>
              <td className="num">{formatInt(c.users)}</td>
              {showCost && (
                <td className="num">
                  {Number.isFinite(c.usdPerUserPerMonth)
                    ? `$${c.usdPerUserPerMonth.toFixed(3)}`
                    : "∞"}
                </td>
              )}
              {showReason && <td>{c.rejectedBy ?? ""}</td>}
              <td>{c.qualityGate ?? "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

function PresetBar({
  active,
  onPick,
}: {
  active: string | null;
  onPick: (p: RecommendPreset) => void;
}) {
  const [hovered, setHovered] = useState<string | null>(null);
  const shown =
    (hovered && RECOMMEND_PRESETS.find((p) => p.id === hovered)) ||
    (active && RECOMMEND_PRESETS.find((p) => p.id === active)) ||
    null;
  return (
    <section className="preset-bar" aria-label="Recommendation presets">
      <div className="preset-buttons">
        {RECOMMEND_PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            className={active === p.id ? "preset-btn active" : "preset-btn"}
            onClick={() => onPick(p)}
            onMouseEnter={() => setHovered(p.id)}
            onMouseLeave={() => setHovered(null)}
          >
            {p.label}
          </button>
        ))}
      </div>
      {shown && <p className="preset-description muted">{shown.description}</p>}
    </section>
  );
}
