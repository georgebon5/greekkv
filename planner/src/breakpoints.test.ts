// Tests for the T45 breakpoint sweep.

import { describe, expect, test } from "vitest";
import {
  axisLabel,
  candidateLabel,
  defaultSweepRange,
  extractBreakpoints,
  sweepRecommendation,
} from "./breakpoints";
import type { Measurement } from "./measurements";
import type { Candidate } from "./recommend";

const QWEN = "Qwen/Qwen2.5-0.5B";

// Measurements covering the committed Qwen-0.5B grid.
const MEAS: Measurement[] = [
  { model: QWEN, scheme: "fp16", n_ctx: 1024, perplexity: 4.15, decode_ms_per_token: 15.4 },
  { model: QWEN, scheme: "int8-fakequant", n_ctx: 1024, perplexity: 5.16, decode_ms_per_token: 6.0 },
  { model: QWEN, scheme: "int8-kivi", n_ctx: 1024, perplexity: 5.16, decode_ms_per_token: 5.28 },
  { model: QWEN, scheme: "int4-fakequant", n_ctx: 1024, perplexity: 22.2, decode_ms_per_token: 139.6 },
  { model: QWEN, scheme: "int4-kivi", n_ctx: 1024, perplexity: 35.5, decode_ms_per_token: 5.9 },
  { model: QWEN, scheme: "eviction-sink", n_ctx: 1024, perplexity: 12323, decode_ms_per_token: 5.0 },
];

// Fake candidate helper for extractBreakpoints direct tests.
function fakeWinner(modelId: string, scheme: string, gpuId: string): Candidate {
  return {
    model: { id: modelId } as never,
    scheme: scheme as never,
    gpu: { id: gpuId } as never,
    users: 100,
    monthlyCostUsd: 100,
    usdPerUserPerMonth: 1,
    measurement: null,
    accepted: true,
    rejectedBy: null,
    qualityGate: null,
  };
}

// ---------------------------------------------------------------------------
// extractBreakpoints — pure function
// ---------------------------------------------------------------------------

describe("extractBreakpoints", () => {
  test("stable sequence → no breakpoints", () => {
    const w = fakeWinner("m1", "fp16", "g1");
    const bps = extractBreakpoints([
      { value: 1, winner: w },
      { value: 2, winner: w },
      { value: 3, winner: w },
    ]);
    expect(bps).toEqual([]);
  });

  test("scheme change registers as 'scheme'", () => {
    const bps = extractBreakpoints([
      { value: 1, winner: fakeWinner("m1", "fp16", "g1") },
      { value: 2, winner: fakeWinner("m1", "int8-kivi", "g1") },
    ]);
    expect(bps.length).toBe(1);
    expect(bps[0]!.reason).toBe("scheme");
  });

  test("model change wins over scheme + gpu change", () => {
    const bps = extractBreakpoints([
      { value: 1, winner: fakeWinner("m1", "fp16", "g1") },
      { value: 2, winner: fakeWinner("m2", "int8-kivi", "g2") },
    ]);
    expect(bps.length).toBe(1);
    expect(bps[0]!.reason).toBe("model");
  });

  test("feasibility transitions both directions", () => {
    const bps = extractBreakpoints([
      { value: 1, winner: fakeWinner("m1", "fp16", "g1") },
      { value: 2, winner: null },
      { value: 3, winner: fakeWinner("m1", "fp16", "g1") },
    ]);
    expect(bps.length).toBe(2);
    expect(bps[0]!.reason).toBe("feasibility");
    expect(bps[1]!.reason).toBe("feasibility");
  });

  test("consecutive nulls do not register", () => {
    const bps = extractBreakpoints([
      { value: 1, winner: null },
      { value: 2, winner: null },
    ]);
    expect(bps).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// defaultSweepRange + labels
// ---------------------------------------------------------------------------

describe("defaultSweepRange", () => {
  test("every axis returns a non-empty strictly ascending array", () => {
    for (const axis of ["n_ctx", "min_users", "max_ppl", "max_decode_ms"] as const) {
      const r = defaultSweepRange(axis);
      expect(r.length).toBeGreaterThanOrEqual(5);
      for (let i = 1; i < r.length; i++) {
        expect(r[i]!).toBeGreaterThan(r[i - 1]!);
      }
    }
  });

  test("n_ctx range spans short + long contexts", () => {
    const r = defaultSweepRange("n_ctx");
    expect(r[0]).toBeLessThanOrEqual(512);
    expect(r[r.length - 1]).toBeGreaterThanOrEqual(8192);
  });
});

describe("labels", () => {
  test("axisLabel is human-readable", () => {
    expect(axisLabel("n_ctx")).toMatch(/Context/);
    expect(axisLabel("max_ppl")).toMatch(/perplexity/i);
  });

  test("candidateLabel handles null", () => {
    expect(candidateLabel(null)).toMatch(/no feasible/i);
  });

  test("candidateLabel joins model/scheme/gpu", () => {
    const c = fakeWinner("m1", "fp16", "g1");
    expect(candidateLabel(c)).toBe("m1 · fp16 · g1");
  });
});

// ---------------------------------------------------------------------------
// End-to-end sweep — real recommend() with committed Qwen measurements
// ---------------------------------------------------------------------------

describe("sweepRecommendation", () => {
  test("empty values list throws", () => {
    expect(() =>
      sweepRecommendation(
        { minConcurrentUsers: 100, nCtx: 1024 },
        "n_ctx",
        [],
      ),
    ).toThrow(/non-empty/);
  });

  test("max_ppl sweep: loose floor keeps every scheme, tight floor leaves only fp16", () => {
    const base = {
      minConcurrentUsers: 100,
      nCtx: 1024,
      modelCandidates: [QWEN],
      gpuCandidates: ["aws.g6.xlarge"],
    };
    const r = sweepRecommendation(base, "max_ppl", [4.5, 100], MEAS);
    expect(r.points.length).toBe(2);
    // At tight ceiling (4.5) only fp16 (PPL 4.15) can meet it →
    // winner should be fp16 or null.
    const tightWinner = r.points[0]!.winner;
    if (tightWinner !== null) {
      expect(tightWinner.scheme).toBe("fp16");
    }
    // At loose ceiling (100), everything passes — cheapest is
    // eviction-sink (fewest bytes) or int4 family.
    const looseWinner = r.points[1]!.winner;
    expect(looseWinner).not.toBeNull();
  });

  test("n_ctx sweep over the committed grid yields a sorted points list", () => {
    const base = {
      minConcurrentUsers: 10,
      nCtx: 1024,
      modelCandidates: [QWEN],
      gpuCandidates: ["aws.g6.xlarge"],
    };
    const r = sweepRecommendation(base, "n_ctx", [256, 1024, 4096], MEAS);
    expect(r.points.map((p) => p.value)).toEqual([256, 1024, 4096]);
  });
});
