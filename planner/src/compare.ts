// Multi-model capacity comparison.
//
// The planner tab answers "how many users fit for THIS model"; the
// compare tab answers "how do N models rank against each other on the
// SAME budget". It's a thin wrapper around capacityGrid + the
// economics layer — no new byte arithmetic lives here.
//
// The output is laid out row = scheme, column = model (matching the
// shape of the UI table). Downstream code can then iterate schemes
// or models depending on what question it wants to ask.

import {
  ALL_SCHEMES,
  capacityGrid,
  DEFAULT_OVERHEAD_BYTES,
  type CapacityRow,
  type Scheme,
} from "./capacity";
import {
  DEFAULT_UTILISATION,
  monthlyCostUsd,
  type GPUPrice,
} from "./economics";
import type { KnownModel } from "./models";

export interface CompareCell {
  model: KnownModel;
  scheme: Scheme;
  capacity: CapacityRow;
  usdPerUserPerMonth: number | null;
}

export interface CompareRow {
  scheme: Scheme;
  cells: CompareCell[]; // one per model, in the input order
}

export interface CompareGrid {
  models: KnownModel[];
  vramBytes: number;
  nCtx: number;
  gpu: GPUPrice | null;
  utilisation: number;
  rows: CompareRow[]; // ALL_SCHEMES, in canonical order
}

export function compareCapacity(
  models: KnownModel[],
  vramBytes: number,
  nCtx: number,
  overheadBytes: number = DEFAULT_OVERHEAD_BYTES,
  gpu: GPUPrice | null = null,
  utilisation: number = DEFAULT_UTILISATION,
): CompareGrid {
  if (models.length === 0) {
    throw new Error("compareCapacity: at least one model is required");
  }
  const perModelGrids: CapacityRow[][] = models.map((m) =>
    capacityGrid(m, vramBytes, nCtx, overheadBytes),
  );
  const monthly = gpu ? monthlyCostUsd(gpu, utilisation) : null;

  const rows: CompareRow[] = ALL_SCHEMES.map((scheme, schemeIdx) => ({
    scheme,
    cells: models.map((model, modelIdx) => {
      const cap = perModelGrids[modelIdx]![schemeIdx]!;
      const cost =
        monthly === null
          ? null
          : cap.max_concurrent_users === 0
            ? Number.POSITIVE_INFINITY
            : monthly / cap.max_concurrent_users;
      return { model, scheme, capacity: cap, usdPerUserPerMonth: cost };
    }),
  }));

  return {
    models,
    vramBytes,
    nCtx,
    gpu,
    utilisation,
    rows,
  };
}

// Convenience: for each model, how much does flipping fp16 → int8-kivi
// save in $/user/month? This is the number the summary bar shows.
export interface SavingsCell {
  model: KnownModel;
  fp16Cost: number | null;
  int8KiviCost: number | null;
  deltaUsd: number | null;       // positive = savings
  deltaFraction: number | null;  // 0..1 (null when no cost basis)
}

export function int8KiviSavings(grid: CompareGrid): SavingsCell[] {
  const fp16Row = grid.rows.find((r) => r.scheme === "fp16")!;
  const int8Row = grid.rows.find((r) => r.scheme === "int8-kivi")!;

  return grid.models.map((_, i) => {
    const fp16 = fp16Row.cells[i]!.usdPerUserPerMonth;
    const int8 = int8Row.cells[i]!.usdPerUserPerMonth;
    const fp16Finite = fp16 !== null && Number.isFinite(fp16);
    const int8Finite = int8 !== null && Number.isFinite(int8);
    const canCompare = fp16Finite && int8Finite && (fp16 as number) > 0;
    return {
      model: fp16Row.cells[i]!.model,
      fp16Cost: fp16,
      int8KiviCost: int8,
      deltaUsd: canCompare ? (fp16 as number) - (int8 as number) : null,
      deltaFraction: canCompare
        ? ((fp16 as number) - (int8 as number)) / (fp16 as number)
        : null,
    };
  });
}
