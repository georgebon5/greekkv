// Breakpoint analyzer (T45).
//
// Answers "for which value of X does my top recommendation change?".
// Sweeps a single axis (n_ctx, min users, max PPL, or max decode ms)
// over a range of values and records the winning candidate at each
// point. Then post-processes to extract **breakpoints**: the points
// where the identity of the winner changes, which is the interesting
// signal for a reader.
//
// Design choices:
// - The sweep calls `recommend` once per axis value. No caching across
//   values — the recommender is already a few-ms scan over ~240 cells,
//   and ~30 points per sweep keeps the whole thing under 100 ms.
// - Infeasible points (accepted list is empty) are kept in the sweep
//   so the UI can show "nothing fits here" as its own signal.
// - Breakpoints are extracted by comparing consecutive winners by
//   (model_id, scheme, gpu_id). A change in any of the three counts
//   as a transition — the reader cares equally about swapping models
//   and swapping schemes.

import type { Scheme } from "./capacity";
import type { Measurement } from "./measurements";
import {
  recommend,
  type Candidate,
  type Requirements,
} from "./recommend";

export type SweepAxis = "n_ctx" | "min_users" | "max_ppl" | "max_decode_ms";

export interface SweepPoint {
  value: number;
  winner: Candidate | null; // null when no feasible config at this value
}

export interface Breakpoint {
  from: SweepPoint;
  to: SweepPoint;
  reason: "model" | "scheme" | "gpu" | "feasibility";
}

export interface SweepResult {
  axis: SweepAxis;
  points: SweepPoint[];
  breakpoints: Breakpoint[];
}

export function sweepRecommendation(
  baseReq: Requirements,
  axis: SweepAxis,
  values: number[],
  measurements: Measurement[] = [],
): SweepResult {
  if (values.length === 0) {
    throw new Error("sweepRecommendation: values must be non-empty");
  }

  const points: SweepPoint[] = [];
  for (const v of values) {
    const req = requirementWithAxis(baseReq, axis, v);
    const result = recommend(req, measurements);
    points.push({ value: v, winner: result.accepted[0] ?? null });
  }

  const breakpoints = extractBreakpoints(points);
  return { axis, points, breakpoints };
}

export function extractBreakpoints(points: SweepPoint[]): Breakpoint[] {
  const out: Breakpoint[] = [];
  for (let i = 1; i < points.length; i++) {
    const prev = points[i - 1]!;
    const curr = points[i]!;
    const reason = classifyTransition(prev.winner, curr.winner);
    if (reason !== null) {
      out.push({ from: prev, to: curr, reason });
    }
  }
  return out;
}

function classifyTransition(
  prev: Candidate | null,
  curr: Candidate | null,
): Breakpoint["reason"] | null {
  // Feasibility flip (one side null) is always a breakpoint.
  if (prev === null && curr === null) return null;
  if (prev === null || curr === null) return "feasibility";

  // Order matters: model change is a "bigger" event than scheme,
  // which is bigger than gpu. Pick the most-upstream change.
  if (prev.model.id !== curr.model.id) return "model";
  if (prev.scheme !== curr.scheme) return "scheme";
  if (prev.gpu.id !== curr.gpu.id) return "gpu";
  return null;
}

function requirementWithAxis(
  base: Requirements,
  axis: SweepAxis,
  value: number,
): Requirements {
  switch (axis) {
    case "n_ctx":
      return { ...base, nCtx: value };
    case "min_users":
      return { ...base, minConcurrentUsers: value };
    case "max_ppl":
      return { ...base, maxPerplexity: value };
    case "max_decode_ms":
      return { ...base, maxDecodeMsPerToken: value };
  }
}

// Convenience: generate an evenly-spaced range of values for an axis.
// `n_ctx` wants power-of-two-ish spacing; everything else is linear.
export function defaultSweepRange(axis: SweepAxis): number[] {
  switch (axis) {
    case "n_ctx":
      return [256, 512, 1024, 2048, 4096, 8192, 16384, 32768];
    case "min_users":
      return [50, 100, 250, 500, 1000, 2500, 5000, 10000];
    case "max_ppl":
      return [4.5, 5, 6, 8, 10, 15, 25, 50, 100];
    case "max_decode_ms":
      return [5, 10, 15, 20, 30, 50, 80, 150];
  }
}

// Label helper for the UI.
export function axisLabel(axis: SweepAxis): string {
  switch (axis) {
    case "n_ctx":
      return "Context length";
    case "min_users":
      return "Min concurrent users";
    case "max_ppl":
      return "Max perplexity";
    case "max_decode_ms":
      return "Max decode ms/token";
  }
}

// Human-readable description of a single candidate (used in the
// breakpoint list). Deliberately compact.
export function candidateLabel(c: Candidate | null): string {
  if (c === null) return "(no feasible config)";
  return `${c.model.id} · ${c.scheme} · ${c.gpu.id}`;
}

// Scheme used ONLY to export the Scheme type to consumers that care
// (keeps import surface tidy). Re-export is nicer than making
// RecommendView re-import Scheme from a different file.
export type { Scheme };
