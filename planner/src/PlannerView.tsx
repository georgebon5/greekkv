// The planner tab — live capacity table + memory breakdown.
// T35 adds an optional GPU price selector that fills a $/user/month
// column. When no GPU is picked the pricing column shows "—" and
// the numbers behave exactly as they did before.

import { useMemo, useState } from "react";

import { capacityGrid, type CapacityRow, type Scheme } from "./capacity";
import {
  DEFAULT_UTILISATION,
  GPU_PRICES,
  monthlyCostUsd,
} from "./economics";
import { formatBytes, formatInt, formatNumber } from "./format";
import { MemoryBreakdown } from "./MemoryBreakdown";
import { type Dataset, pickMeasurement } from "./measurements";
import { KNOWN_MODELS, findModel } from "./models";

const N_CTX_CHOICES = [256, 512, 1024, 2048, 4096, 8192];
const DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B";
const DEFAULT_VRAM_GB = 16;
const DEFAULT_GPU_COUNT = 1;
const DEFAULT_N_CTX = 1024;
const DEFAULT_OVERHEAD_MB = 650;
const NO_GPU = "" as const;

export function PlannerView({ dataset }: { dataset: Dataset | null }) {
  const [modelId, setModelId] = useState(DEFAULT_MODEL);
  const [vramGb, setVramGb] = useState(DEFAULT_VRAM_GB);
  const [gpuCount, setGpuCount] = useState(DEFAULT_GPU_COUNT);
  const [nCtx, setNCtx] = useState(DEFAULT_N_CTX);
  const [overheadMb, setOverheadMb] = useState(DEFAULT_OVERHEAD_MB);
  const [gpuId, setGpuId] = useState<string>(NO_GPU);
  const [utilisation, setUtilisation] = useState(DEFAULT_UTILISATION);

  const cfg = useMemo(() => findModel(modelId), [modelId]);
  const gpu = gpuId ? GPU_PRICES[gpuId] : null;

  // When a GPU is picked, its VRAM overrides the manual slider so the
  // cost column reads from the same number as the capacity number.
  const effectiveVramGb = gpu ? gpu.vram_gib : vramGb;
  const totalVramBytes = useMemo(
    () => Math.round(effectiveVramGb * gpuCount * 1024 ** 3),
    [effectiveVramGb, gpuCount],
  );

  const rows = useMemo(() => {
    const overheadBytes = Math.round(overheadMb * 1024 * 1024);
    return capacityGrid(cfg, totalVramBytes, nCtx, overheadBytes);
  }, [cfg, totalVramBytes, nCtx, overheadMb]);

  const monthlyCost = gpu ? monthlyCostUsd(gpu, utilisation) * gpuCount : null;

  return (
    <>
      <p className="lede">
        Translate a GPU memory budget into max concurrent users per KV cache
        scheme. Hardware math is live; quality (PPL) and latency (ms/token)
        columns come from the committed <code>results/</code> JSONL. Pick a
        GPU to see the $/user/month column — prices are snapshots, not live
        quotes.
      </p>

      <Controls
        modelId={modelId}
        setModelId={setModelId}
        vramGb={vramGb}
        setVramGb={setVramGb}
        gpuCount={gpuCount}
        setGpuCount={setGpuCount}
        nCtx={nCtx}
        setNCtx={setNCtx}
        overheadMb={overheadMb}
        setOverheadMb={setOverheadMb}
        gpuId={gpuId}
        setGpuId={setGpuId}
        utilisation={utilisation}
        setUtilisation={setUtilisation}
        gpuLockedVram={Boolean(gpu)}
      />

      <ResultsTable
        rows={rows}
        modelId={modelId}
        nCtx={nCtx}
        dataset={dataset}
        monthlyCost={monthlyCost}
      />

      <MemoryBreakdown rows={rows} vramBytes={totalVramBytes} />
    </>
  );
}

interface ControlsProps {
  modelId: string;
  setModelId: (v: string) => void;
  vramGb: number;
  setVramGb: (v: number) => void;
  gpuCount: number;
  setGpuCount: (v: number) => void;
  nCtx: number;
  setNCtx: (v: number) => void;
  overheadMb: number;
  setOverheadMb: (v: number) => void;
  gpuId: string;
  setGpuId: (v: string) => void;
  utilisation: number;
  setUtilisation: (v: number) => void;
  gpuLockedVram: boolean;
}

function Controls(p: ControlsProps) {
  const gpuIds = Object.keys(GPU_PRICES).sort();
  return (
    <section className="controls">
      <label>
        Model
        <select value={p.modelId} onChange={(e) => p.setModelId(e.target.value)}>
          {KNOWN_MODELS.map((m) => (
            <option key={m.id} value={m.id}>
              {m.id}
            </option>
          ))}
        </select>
      </label>

      <label>
        GPU (optional)
        <select value={p.gpuId} onChange={(e) => p.setGpuId(e.target.value)}>
          <option value="">— choose VRAM manually —</option>
          {gpuIds.map((id) => {
            const g = GPU_PRICES[id]!;
            return (
              <option key={id} value={id}>
                {g.name} · ${g.usd_per_hour.toFixed(2)}/h
              </option>
            );
          })}
        </select>
      </label>

      <label>
        VRAM per GPU (GiB)
        <input
          type="number"
          min={1}
          max={1024}
          step={1}
          value={p.vramGb}
          disabled={p.gpuLockedVram}
          onChange={(e) => p.setVramGb(Math.max(1, Number(e.target.value) || 0))}
        />
      </label>

      <label>
        GPU count
        <input
          type="number"
          min={1}
          max={64}
          step={1}
          value={p.gpuCount}
          onChange={(e) => p.setGpuCount(Math.max(1, Number(e.target.value) || 0))}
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
          disabled={!p.gpuLockedVram}
          onChange={(e) =>
            p.setUtilisation(
              Math.min(1, Math.max(0, Number(e.target.value) || 0)),
            )
          }
        />
      </label>
    </section>
  );
}

interface ResultsTableProps {
  rows: CapacityRow[];
  modelId: string;
  nCtx: number;
  dataset: Dataset | null;
  monthlyCost: number | null;
}

function ResultsTable({ rows, modelId, nCtx, dataset, monthlyCost }: ResultsTableProps) {
  return (
    <section className="results">
      <table>
        <thead>
          <tr>
            <th>Scheme</th>
            <th className="num">Users</th>
            <th className="num">KV / user</th>
            <th className="num">Weights</th>
            <th className="num">PPL</th>
            <th className="num">ms / token</th>
            <th className="num">$/user/mo</th>
            <th>Source</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const m = pickMeasurement(dataset, modelId, r.scheme as Scheme, nCtx);
            const hasAny =
              m && (m.perplexity !== undefined || m.decode_ms_per_token !== undefined);
            return (
              <tr key={r.scheme}>
                <td>
                  <code>{r.scheme}</code>
                </td>
                <td className="num">{formatInt(r.max_concurrent_users)}</td>
                <td className="num">{formatBytes(r.kv_bytes_per_user)}</td>
                <td className="num">{formatBytes(r.weight_bytes)}</td>
                <td className="num">{formatNumber(m?.perplexity)}</td>
                <td className="num">{formatNumber(m?.decode_ms_per_token)}</td>
                <td className="num">{formatCostCell(monthlyCost, r.max_concurrent_users)}</td>
                <td>{hasAny ? "measured" : "estimated"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}

function formatCostCell(monthly: number | null, users: number): string {
  if (monthly === null) return "—";
  if (users === 0) return "∞";
  return `$${(monthly / users).toFixed(3)}`;
}
