// CSV/JSON serialisers για τα δύο views που έχουν rows worth exporting.
// Keep the output stable: column order mirrors the UI, numbers are
// written as numbers (no $ prefix, no '×' suffix) so downstream
// spreadsheet software can aggregate them.

import type { CapacityRow } from "./capacity";
import type { CompareGrid } from "./compare";
import type { Measurement } from "./measurements";

export interface PlannerExportInput {
  model: string;
  gpuId: string | null;
  utilisation: number;
  vramGb: number;
  nCtx: number;
  overheadMb: number;
  monthlyCostUsd: number | null; // null when no GPU picked
  rows: CapacityRow[];
  measurements: Record<string, Measurement | null>; // scheme → measurement or null
}

export function plannerAsCsv(inp: PlannerExportInput): string {
  const lines: string[] = [];
  const header = [
    "model",
    "scheme",
    "n_ctx",
    "max_concurrent_users",
    "kv_bytes_per_user",
    "weight_bytes",
    "measured_perplexity",
    "measured_decode_ms_per_token",
    "gpu_id",
    "utilisation",
    "usd_per_user_per_month",
    "source",
  ];
  lines.push(header.join(","));
  for (const r of inp.rows) {
    const m = inp.measurements[r.scheme] ?? null;
    const costPerUser =
      inp.monthlyCostUsd === null || r.max_concurrent_users === 0
        ? ""
        : (inp.monthlyCostUsd / r.max_concurrent_users).toFixed(4);
    const hasMeasured =
      m && (m.perplexity !== undefined || m.decode_ms_per_token !== undefined);
    lines.push(
      [
        inp.model,
        r.scheme,
        inp.nCtx,
        r.max_concurrent_users,
        r.kv_bytes_per_user,
        r.weight_bytes,
        m?.perplexity ?? "",
        m?.decode_ms_per_token ?? "",
        inp.gpuId ?? "",
        inp.gpuId ? inp.utilisation : "",
        costPerUser,
        hasMeasured ? "measured" : "estimated",
      ].map(csvField).join(","),
    );
  }
  return lines.join("\n") + "\n";
}

export function plannerAsJson(inp: PlannerExportInput): string {
  const payload = {
    model: inp.model,
    n_ctx: inp.nCtx,
    vram_gb: inp.vramGb,
    overhead_mb: inp.overheadMb,
    gpu_id: inp.gpuId,
    utilisation: inp.gpuId ? inp.utilisation : null,
    monthly_cost_usd: inp.monthlyCostUsd,
    rows: inp.rows.map((r) => {
      const m = inp.measurements[r.scheme] ?? null;
      return {
        scheme: r.scheme,
        max_concurrent_users: r.max_concurrent_users,
        kv_bytes_per_user: r.kv_bytes_per_user,
        weight_bytes: r.weight_bytes,
        measured_perplexity: m?.perplexity ?? null,
        measured_decode_ms_per_token: m?.decode_ms_per_token ?? null,
        usd_per_user_per_month:
          inp.monthlyCostUsd === null || r.max_concurrent_users === 0
            ? null
            : inp.monthlyCostUsd / r.max_concurrent_users,
      };
    }),
  };
  return JSON.stringify(payload, null, 2);
}

export function compareAsCsv(grid: CompareGrid): string {
  const lines: string[] = [];
  const header = [
    "scheme",
    "model",
    "n_ctx",
    "max_concurrent_users",
    "kv_bytes_per_user",
    "weight_bytes",
    "gpu_id",
    "utilisation",
    "usd_per_user_per_month",
  ];
  lines.push(header.join(","));
  for (const row of grid.rows) {
    for (const cell of row.cells) {
      lines.push(
        [
          row.scheme,
          cell.model.id,
          grid.nCtx,
          cell.capacity.max_concurrent_users,
          cell.capacity.kv_bytes_per_user,
          cell.capacity.weight_bytes,
          grid.gpu?.id ?? "",
          grid.gpu ? grid.utilisation : "",
          cell.usdPerUserPerMonth === null ||
          !Number.isFinite(cell.usdPerUserPerMonth)
            ? ""
            : cell.usdPerUserPerMonth.toFixed(4),
        ].map(csvField).join(","),
      );
    }
  }
  return lines.join("\n") + "\n";
}

export function compareAsJson(grid: CompareGrid): string {
  const payload = {
    n_ctx: grid.nCtx,
    vram_bytes: grid.vramBytes,
    gpu_id: grid.gpu?.id ?? null,
    utilisation: grid.gpu ? grid.utilisation : null,
    models: grid.models.map((m) => m.id),
    rows: grid.rows.map((row) => ({
      scheme: row.scheme,
      cells: row.cells.map((cell) => ({
        model: cell.model.id,
        max_concurrent_users: cell.capacity.max_concurrent_users,
        kv_bytes_per_user: cell.capacity.kv_bytes_per_user,
        weight_bytes: cell.capacity.weight_bytes,
        usd_per_user_per_month:
          cell.usdPerUserPerMonth === null ||
          !Number.isFinite(cell.usdPerUserPerMonth)
            ? null
            : cell.usdPerUserPerMonth,
      })),
    })),
  };
  return JSON.stringify(payload, null, 2);
}

// RFC 4180-ish CSV escaping: wrap in quotes + double any internal quotes
// only when the field contains comma, quote, or newline.
function csvField(value: string | number): string {
  const s = String(value);
  if (/[",\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}
