// Tests for the T37 multi-model compare core.
//
// What's under test:
// - grid shape (row=scheme, cell=model) matches ALL_SCHEMES order.
// - Byte numbers in each cell reproduce the standalone capacityGrid
//   call for the same model (no divergent arithmetic path).
// - Cost cells carry a real number when GPU is set, null without GPU,
//   Infinity when capacity is zero.
// - int8KiviSavings returns the expected delta vs fp16 per model.

import { describe, expect, test } from "vitest";
import {
  ALL_SCHEMES,
  capacityGrid,
  DEFAULT_OVERHEAD_BYTES,
} from "./capacity";
import {
  compareCapacity,
  int8KiviSavings,
} from "./compare";
import { GPU_PRICES } from "./economics";
import { KNOWN_MODELS, findModel } from "./models";

const QWEN = findModel("Qwen/Qwen2.5-0.5B");
const KRIKRI = findModel("ilsp/Llama-Krikri-8B-Instruct");
const MELTEMI = findModel("ilsp/Meltemi-7B-Instruct-v1.5");
const VRAM = 16 * 1024 ** 3;

// ---------------------------------------------------------------------------
// Shape
// ---------------------------------------------------------------------------

describe("compareCapacity shape", () => {
  test("empty models raises", () => {
    expect(() => compareCapacity([], VRAM, 1024)).toThrow(/at least one/);
  });

  test("one row per canonical scheme, cells aligned to input order", () => {
    const g = compareCapacity([QWEN, KRIKRI, MELTEMI], VRAM, 1024);
    expect(g.rows.map((r) => r.scheme)).toEqual([...ALL_SCHEMES]);
    for (const r of g.rows) {
      expect(r.cells.map((c) => c.model.id)).toEqual([
        QWEN.id,
        KRIKRI.id,
        MELTEMI.id,
      ]);
    }
  });

  test("single-model grid still has all schemes", () => {
    const g = compareCapacity([QWEN], VRAM, 1024);
    expect(g.rows.length).toBe(ALL_SCHEMES.length);
    for (const r of g.rows) expect(r.cells.length).toBe(1);
  });
});

// ---------------------------------------------------------------------------
// Capacity cells agree with standalone capacityGrid
// ---------------------------------------------------------------------------

describe("compare cells reproduce capacityGrid byte-for-byte", () => {
  test("Qwen cells match standalone grid", () => {
    const g = compareCapacity([QWEN, KRIKRI], VRAM, 1024);
    const qwenStandalone = capacityGrid(QWEN, VRAM, 1024, DEFAULT_OVERHEAD_BYTES);
    const krikriStandalone = capacityGrid(KRIKRI, VRAM, 1024, DEFAULT_OVERHEAD_BYTES);
    g.rows.forEach((r, i) => {
      expect(r.cells[0]!.capacity).toEqual(qwenStandalone[i]);
      expect(r.cells[1]!.capacity).toEqual(krikriStandalone[i]);
    });
  });

  test("overhead override flows through", () => {
    const biggerOverhead = 1000 * 1024 * 1024;
    const g = compareCapacity([QWEN], VRAM, 1024, biggerOverhead);
    const standalone = capacityGrid(QWEN, VRAM, 1024, biggerOverhead);
    g.rows.forEach((r, i) => {
      expect(r.cells[0]!.capacity).toEqual(standalone[i]);
    });
  });
});

// ---------------------------------------------------------------------------
// Cost cells
// ---------------------------------------------------------------------------

describe("cost cells", () => {
  test("no gpu: every cost is null", () => {
    const g = compareCapacity([QWEN, KRIKRI], VRAM, 1024);
    for (const r of g.rows) {
      for (const c of r.cells) {
        expect(c.usdPerUserPerMonth).toBeNull();
      }
    }
  });

  test("gpu picked: every cost is positive finite for non-zero capacity", () => {
    const g = compareCapacity(
      [QWEN],
      GPU_PRICES["aws.g6.xlarge"]!.vram_gib * 1024 ** 3,
      1024,
      DEFAULT_OVERHEAD_BYTES,
      GPU_PRICES["aws.g6.xlarge"]!,
    );
    for (const r of g.rows) {
      for (const c of r.cells) {
        if (c.capacity.max_concurrent_users > 0) {
          expect(c.usdPerUserPerMonth).toBeGreaterThan(0);
          expect(Number.isFinite(c.usdPerUserPerMonth as number)).toBe(true);
        }
      }
    }
  });

  test("zero-capacity cell: cost is Infinity, not null", () => {
    // Tiny VRAM — nothing fits.
    const g = compareCapacity(
      [KRIKRI],
      1 * 1024 ** 3, // 1 GiB, not enough for 8B weights
      1024,
      DEFAULT_OVERHEAD_BYTES,
      GPU_PRICES["aws.g6.xlarge"]!,
    );
    const fp16Cell = g.rows.find((r) => r.scheme === "fp16")!.cells[0]!;
    expect(fp16Cell.capacity.max_concurrent_users).toBe(0);
    expect(fp16Cell.usdPerUserPerMonth).toBe(Number.POSITIVE_INFINITY);
  });
});

// ---------------------------------------------------------------------------
// int8KiviSavings
// ---------------------------------------------------------------------------

describe("int8KiviSavings", () => {
  test("no gpu: every delta is null", () => {
    const g = compareCapacity([QWEN, KRIKRI], VRAM, 1024);
    const s = int8KiviSavings(g);
    for (const cell of s) {
      expect(cell.fp16Cost).toBeNull();
      expect(cell.int8KiviCost).toBeNull();
      expect(cell.deltaUsd).toBeNull();
      expect(cell.deltaFraction).toBeNull();
    }
  });

  test("gpu picked: int8-kivi is strictly cheaper than fp16 per model", () => {
    const gpu = GPU_PRICES["aws.g6.xlarge"]!;
    const g = compareCapacity(
      [QWEN],
      gpu.vram_gib * 1024 ** 3,
      1024,
      DEFAULT_OVERHEAD_BYTES,
      gpu,
    );
    const [qwen] = int8KiviSavings(g);
    expect(qwen!.fp16Cost!).toBeGreaterThan(qwen!.int8KiviCost!);
    expect(qwen!.deltaUsd!).toBeGreaterThan(0);
    expect(qwen!.deltaFraction!).toBeGreaterThan(0);
    expect(qwen!.deltaFraction!).toBeLessThanOrEqual(1);
    // Previously documented: Qwen savings on g6.xlarge ≈ 47%.
    expect(qwen!.deltaFraction!).toBeCloseTo(0.47, 1);
  });

  test("savings cells are in input model order", () => {
    const gpu = GPU_PRICES["lambda.h100"]!;
    const g = compareCapacity(
      [MELTEMI, QWEN, KRIKRI],
      gpu.vram_gib * 1024 ** 3,
      1024,
      DEFAULT_OVERHEAD_BYTES,
      gpu,
    );
    const s = int8KiviSavings(g);
    expect(s.map((c) => c.model.id)).toEqual([
      MELTEMI.id,
      QWEN.id,
      KRIKRI.id,
    ]);
  });
});

// ---------------------------------------------------------------------------
// Registry sanity — KNOWN_MODELS has the four we expect
// ---------------------------------------------------------------------------

test("compare sanity: KNOWN_MODELS has the four canonical entries", () => {
  const ids = KNOWN_MODELS.map((m) => m.id);
  expect(ids).toContain("Qwen/Qwen2.5-0.5B");
  expect(ids).toContain("Qwen/Qwen2.5-7B");
  expect(ids).toContain("ilsp/Llama-Krikri-8B-Instruct");
  expect(ids).toContain("ilsp/Meltemi-7B-Instruct-v1.5");
});
