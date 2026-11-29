// Compare tab (T37) — pick 2+ models, see them side by side under the
// same VRAM / n_ctx / GPU. The point of this view is to make the
// tokenizer tax visible: Krikri and Meltemi are Greek-aware, Qwen is
// English-centric, so even at the same raw byte budget they serve very
// different user counts.

import { useMemo, useState } from "react";

import {
  compareCapacity,
  int8KiviSavings,
  type CompareCell,
} from "./compare";
import {
  DEFAULT_UTILISATION,
  GPU_PRICES,
  type GPUPrice,
} from "./economics";
import { compareAsCsv, compareAsJson } from "./exportRows";
import { formatBytes, formatInt } from "./format";
import { KNOWN_MODELS, findModel, type KnownModel } from "./models";
import { ShareBar } from "./ShareBar";
import type { SharedState } from "./shareState";
import { useHashSync } from "./useSharedState";

const N_CTX_CHOICES = [256, 512, 1024, 2048, 4096, 8192];
const DEFAULT_VRAM_GB = 16;
const DEFAULT_GPU_COUNT = 1;
const DEFAULT_N_CTX = 1024;
const DEFAULT_OVERHEAD_MB = 650;
const DEFAULT_SELECTION = [
  "Qwen/Qwen2.5-7B",
  "ilsp/Llama-Krikri-8B-Instruct",
  "ilsp/Meltemi-7B-Instruct-v1.5",
];

export function CompareView({ initial }: { initial: SharedState }) {
  const [selectedIds, setSelectedIds] = useState<string[]>(
    initial.modelIds && initial.modelIds.length > 0
      ? initial.modelIds
      : DEFAULT_SELECTION,
  );
  const [vramGb, setVramGb] = useState(initial.vramGb ?? DEFAULT_VRAM_GB);
  const [gpuCount, setGpuCount] = useState(initial.gpuCount ?? DEFAULT_GPU_COUNT);
  const [nCtx, setNCtx] = useState(initial.nCtx ?? DEFAULT_N_CTX);
  const [overheadMb, setOverheadMb] = useState(
    initial.overheadMb ?? DEFAULT_OVERHEAD_MB,
  );
  const [gpuId, setGpuId] = useState(initial.gpuId ?? "");
  const [utilisation, setUtilisation] = useState(
    initial.utilisation ?? DEFAULT_UTILISATION,
  );

  const gpu = gpuId ? GPU_PRICES[gpuId] : null;
  const effectiveVramGb = gpu ? gpu.vram_gib : vramGb;
  const vramBytes = useMemo(
    () => Math.round(effectiveVramGb * gpuCount * 1024 ** 3),
    [effectiveVramGb, gpuCount],
  );

  const selected = useMemo<KnownModel[]>(
    () => selectedIds.map((id) => findModel(id)),
    [selectedIds],
  );

  const grid = useMemo(() => {
    if (selected.length === 0) return null;
    const overheadBytes = Math.round(overheadMb * 1024 * 1024);
    return compareCapacity(
      selected,
      vramBytes,
      nCtx,
      overheadBytes,
      gpu ?? null,
      utilisation,
    );
  }, [selected, vramBytes, nCtx, overheadMb, gpu, utilisation]);

  const savings = useMemo(() => (grid ? int8KiviSavings(grid) : []), [grid]);

  const shareState: Partial<SharedState> = {
    tab: "compare",
    modelIds: selectedIds,
    vramGb,
    gpuCount,
    nCtx,
    overheadMb,
    gpuId: gpuId || null,
    utilisation,
  };
  useHashSync(shareState);

  function handleExport(fmt: "csv" | "json") {
    if (!grid) return null;
    const stem = `greekkv-compare-${selectedIds.length}models-nctx${nCtx}${gpu ? "-" + slug(gpuId) : ""}`;
    if (fmt === "csv") {
      return { filename: `${stem}.csv`, text: compareAsCsv(grid) };
    }
    return { filename: `${stem}.json`, text: compareAsJson(grid) };
  }

  return (
    <>
      <p className="lede">
        Pick 2 or more models and see how they rank against each other under
        the same GPU budget. The Greek-aware tokenizers (Krikri, Meltemi)
        spend fewer tokens per Greek word than Qwen's English-centric BPE —
        this is the view where that difference turns into user counts.
      </p>

      <ShareBar state={shareState} onExport={grid ? handleExport : undefined} />

      <CompareControls
        allModels={KNOWN_MODELS}
        selectedIds={selectedIds}
        setSelectedIds={setSelectedIds}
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
        gpuLocked={Boolean(gpu)}
      />

      {selected.length === 0 && (
        <section className="placeholder">
          <p>Pick at least one model to compare.</p>
        </section>
      )}

      {grid && (
        <>
          <SavingsStrip savings={savings} gpu={gpu} />
          <CompareTable grid={grid} />
        </>
      )}
    </>
  );
}

interface CompareControlsProps {
  allModels: KnownModel[];
  selectedIds: string[];
  setSelectedIds: (ids: string[]) => void;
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
  gpuLocked: boolean;
}

function slug(s: string): string {
  return s.replace(/[^a-zA-Z0-9.-]/g, "_").toLowerCase();
}

function CompareControls(p: CompareControlsProps) {
  const toggle = (id: string) => {
    p.setSelectedIds(
      p.selectedIds.includes(id)
        ? p.selectedIds.filter((x) => x !== id)
        : [...p.selectedIds, id],
    );
  };
  const gpuIds = Object.keys(GPU_PRICES).sort();
  return (
    <section className="controls compare-controls">
      <fieldset className="compare-models">
        <legend>Models</legend>
        {p.allModels.map((m) => (
          <label key={m.id} className="compare-model-check">
            <input
              type="checkbox"
              checked={p.selectedIds.includes(m.id)}
              onChange={() => toggle(m.id)}
            />
            <code>{m.id}</code>
          </label>
        ))}
      </fieldset>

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
          disabled={p.gpuLocked}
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
          disabled={!p.gpuLocked}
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

interface SavingsStripProps {
  savings: ReturnType<typeof int8KiviSavings>;
  gpu: GPUPrice | null;
}

function SavingsStrip({ savings, gpu }: SavingsStripProps) {
  if (!gpu) {
    return (
      <section className="savings-strip muted">
        Pick a GPU to see $/user/month and fp16 → int8-kivi savings per model.
      </section>
    );
  }
  return (
    <section className="savings-strip">
      <h2>fp16 → int8-kivi savings on {gpu.name}</h2>
      <ul>
        {savings.map((s) => (
          <li key={s.model.id}>
            <code>{s.model.id}</code>
            <span className="savings-num">
              {s.deltaFraction === null
                ? "—"
                : `${(s.deltaFraction * 100).toFixed(0)}% cheaper`}
            </span>
            <span className="muted">
              {s.fp16Cost !== null && Number.isFinite(s.fp16Cost)
                ? `(fp16 $${s.fp16Cost.toFixed(3)} → int8-kivi $${(s.int8KiviCost as number).toFixed(3)})`
                : "(fp16 doesn't fit at this budget)"}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function formatCostCell(c: number | null, users: number): string {
  if (c === null) return "—";
  if (users === 0 || !Number.isFinite(c)) return "∞";
  return `$${c.toFixed(3)}`;
}

function CompareTable({ grid }: { grid: ReturnType<typeof compareCapacity> }) {
  return (
    <section className="results compare-results">
      <table>
        <thead>
          <tr>
            <th>Scheme</th>
            {grid.models.map((m) => (
              <th key={m.id} colSpan={grid.gpu ? 2 : 1} className="num">
                <code>{m.id}</code>
              </th>
            ))}
          </tr>
          <tr>
            <th></th>
            {grid.models.map((m) => (
              <SubHeader key={m.id} showCost={Boolean(grid.gpu)} />
            ))}
          </tr>
        </thead>
        <tbody>
          {grid.rows.map((row) => (
            <tr key={row.scheme}>
              <td>
                <code>{row.scheme}</code>
              </td>
              {row.cells.map((c) => (
                <ModelCell key={c.model.id + row.scheme} cell={c} showCost={Boolean(grid.gpu)} />
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

function SubHeader({ showCost }: { showCost: boolean }) {
  return (
    <>
      <th className="num">users</th>
      {showCost && <th className="num">$/user/mo</th>}
    </>
  );
}

function ModelCell({ cell, showCost }: { cell: CompareCell; showCost: boolean }) {
  return (
    <>
      <td className="num" title={`${formatBytes(cell.capacity.kv_bytes_per_user)} / user`}>
        {formatInt(cell.capacity.max_concurrent_users)}
      </td>
      {showCost && (
        <td className="num">{formatCostCell(cell.usdPerUserPerMonth, cell.capacity.max_concurrent_users)}</td>
      )}
    </>
  );
}

