// Tests for the T40 recommender.
//
// Four contracts under test:
// 1. The output is always sorted by $/user/month on the accepted list.
// 2. Hardware constraints always apply.
// 3. Quality constraints only apply to rows that have a measurement
//    for the (model, scheme, n_ctx) triple — unmeasured rows pass.
// 4. qualityGate flag correctly tags why a row was accepted.

import { describe, expect, test } from "vitest";
import type { Measurement } from "./measurements";
import { recommend } from "./recommend";

const QWEN_05 = "Qwen/Qwen2.5-0.5B";

// ---------------------------------------------------------------------------
// Basic sort + shape
// ---------------------------------------------------------------------------

describe("recommend output shape", () => {
  test("accepted list is sorted by $/user/mo ascending", () => {
    const r = recommend({ minConcurrentUsers: 100, nCtx: 1024 });
    expect(r.accepted.length).toBeGreaterThan(0);
    for (let i = 1; i < r.accepted.length; i++) {
      expect(r.accepted[i]!.usdPerUserPerMonth).toBeGreaterThanOrEqual(
        r.accepted[i - 1]!.usdPerUserPerMonth,
      );
    }
  });

  test("every candidate carries full metadata", () => {
    const r = recommend({ minConcurrentUsers: 100, nCtx: 1024 });
    const first = r.accepted[0]!;
    expect(first.model.id).toBeTruthy();
    expect(first.gpu.id).toBeTruthy();
    expect(first.users).toBeGreaterThanOrEqual(100);
    expect(first.monthlyCostUsd).toBeGreaterThan(0);
    expect(first.accepted).toBe(true);
    expect(first.rejectedBy).toBeNull();
  });

  test("rejected list carries the reason", () => {
    const r = recommend({ minConcurrentUsers: 1_000_000, nCtx: 1024 });
    expect(r.accepted.length).toBe(0);
    expect(r.rejected.length).toBeGreaterThan(0);
    const reasons = new Set(r.rejected.map((c) => c.rejectedBy));
    expect(reasons.has("not_enough_users")).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Input validation
// ---------------------------------------------------------------------------

describe("recommend validation", () => {
  test("negative users → throw", () => {
    expect(() => recommend({ minConcurrentUsers: -1, nCtx: 1024 })).toThrow(/non-negative/);
  });

  test("zero or negative n_ctx → throw", () => {
    expect(() => recommend({ minConcurrentUsers: 100, nCtx: 0 })).toThrow(/nCtx/);
    expect(() => recommend({ minConcurrentUsers: 100, nCtx: -5 })).toThrow(/nCtx/);
  });
});

// ---------------------------------------------------------------------------
// Candidate filtering
// ---------------------------------------------------------------------------

describe("recommend candidate filtering", () => {
  test("modelCandidates filter narrows the search", () => {
    const r = recommend({
      minConcurrentUsers: 100,
      nCtx: 1024,
      modelCandidates: [QWEN_05],
    });
    for (const c of r.accepted) expect(c.model.id).toBe(QWEN_05);
  });

  test("gpuCandidates filter narrows the search", () => {
    const r = recommend({
      minConcurrentUsers: 100,
      nCtx: 1024,
      modelCandidates: [QWEN_05],
      gpuCandidates: ["aws.g6.xlarge"],
    });
    for (const c of r.accepted) expect(c.gpu.id).toBe("aws.g6.xlarge");
  });

  test("schemeCandidates filter narrows the search", () => {
    const r = recommend({
      minConcurrentUsers: 100,
      nCtx: 1024,
      modelCandidates: [QWEN_05],
      schemeCandidates: ["int8-kivi"],
    });
    for (const c of r.accepted) expect(c.scheme).toBe("int8-kivi");
    for (const c of r.rejected) expect(c.scheme).toBe("int8-kivi");
  });
});

// ---------------------------------------------------------------------------
// Hardware vs quality constraints
// ---------------------------------------------------------------------------

describe("recommend quality gates", () => {
  const MEASUREMENTS: Measurement[] = [
    { model: QWEN_05, scheme: "fp16",       n_ctx: 1024, perplexity: 4.15, decode_ms_per_token: 15.4 },
    { model: QWEN_05, scheme: "int8-kivi",  n_ctx: 1024, perplexity: 5.16, decode_ms_per_token: 5.28 },
    { model: QWEN_05, scheme: "int4-kivi",  n_ctx: 1024, perplexity: 35.5, decode_ms_per_token: 5.9  },
    { model: QWEN_05, scheme: "int4-fakequant", n_ctx: 1024, perplexity: 22.2, decode_ms_per_token: 139.6 },
    { model: QWEN_05, scheme: "eviction-sink", n_ctx: 1024, perplexity: 12323, decode_ms_per_token: 5.0 },
  ];

  test("maxPerplexity filters out measured-bad rows", () => {
    const r = recommend(
      {
        minConcurrentUsers: 100,
        nCtx: 1024,
        modelCandidates: [QWEN_05],
        maxPerplexity: 10,
      },
      MEASUREMENTS,
    );
    const acceptedSchemes = new Set(r.accepted.map((c) => c.scheme));
    // fp16, int8-fakequant (no measurement here), int8-kivi stay in.
    expect(acceptedSchemes.has("fp16")).toBe(true);
    expect(acceptedSchemes.has("int8-kivi")).toBe(true);
    // int4-kivi + int4-fakequant + eviction-sink blown out by PPL.
    expect(acceptedSchemes.has("int4-kivi")).toBe(false);
    expect(acceptedSchemes.has("eviction-sink")).toBe(false);
    for (const c of r.rejected) {
      if (c.scheme === "int4-kivi" || c.scheme === "eviction-sink") {
        expect(c.rejectedBy).toBe("ppl_exceeded");
      }
    }
  });

  test("maxDecodeMsPerToken filters out int4-fakequant", () => {
    const r = recommend(
      {
        minConcurrentUsers: 100,
        nCtx: 1024,
        modelCandidates: [QWEN_05],
        maxDecodeMsPerToken: 20,
      },
      MEASUREMENTS,
    );
    for (const c of r.rejected) {
      if (c.scheme === "int4-fakequant") {
        expect(c.rejectedBy).toBe("decode_exceeded");
      }
    }
    expect(r.accepted.map((c) => c.scheme)).not.toContain("int4-fakequant");
  });

  test("unmeasured cells are NOT filtered by quality constraints", () => {
    // Pass PPL constraint but *no* measurements — nothing should be
    // dropped by the quality gate; only hardware constraints apply.
    const r = recommend(
      {
        minConcurrentUsers: 10,
        nCtx: 1024,
        modelCandidates: ["ilsp/Llama-Krikri-8B-Instruct"],
        maxPerplexity: 5,
      },
      [], // no measurements for Krikri
    );
    // At least one row must survive — Krikri cells are unmeasured, so
    // the PPL constraint cannot reject them.
    const qualityRejected = r.rejected.filter(
      (c) => c.rejectedBy === "ppl_exceeded" || c.rejectedBy === "decode_exceeded",
    );
    expect(qualityRejected.length).toBe(0);
  });

  test("qualityGate tag reflects whether constraints were measurement-backed", () => {
    const r = recommend(
      {
        minConcurrentUsers: 10,
        nCtx: 1024,
        modelCandidates: [QWEN_05],
        maxPerplexity: 100,
      },
      MEASUREMENTS,
    );
    // fp16, int8-kivi, int4-kivi, int4-fakequant, eviction-sink all have ppl → measurement-backed
    for (const c of r.accepted) {
      if (c.scheme === "fp16" || c.scheme === "int8-kivi") {
        expect(c.qualityGate).toBe("measurement-backed");
      }
    }
    // int8-fakequant here is unmeasured → gate 'unmeasured'
    const int8Fake = r.accepted.find((c) => c.scheme === "int8-fakequant");
    if (int8Fake) expect(int8Fake.qualityGate).toBe("unmeasured");
  });

  test("qualityGate is null when no quality constraint is set", () => {
    const r = recommend(
      { minConcurrentUsers: 100, nCtx: 1024, modelCandidates: [QWEN_05] },
      MEASUREMENTS,
    );
    for (const c of r.accepted) expect(c.qualityGate).toBeNull();
    for (const c of r.rejected) expect(c.qualityGate).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Cost realism — the top recommendation actually matches the Planner output
// ---------------------------------------------------------------------------

describe("recommend end-to-end sanity", () => {
  test("eviction-sink wins on cost when quality is unconstrained", () => {
    const r = recommend({
      minConcurrentUsers: 10,
      nCtx: 1024,
      modelCandidates: [QWEN_05],
      gpuCandidates: ["aws.g6.xlarge"],
    });
    expect(r.accepted[0]!.scheme).toBe("eviction-sink");
  });

  test("int8 family wins on cost when PPL ≤ 6 and decode ≤ 20 ms", () => {
    // Full measurement grid matching docs/RESULTS.md so the quality
    // gate actually fires against every candidate scheme (no "unmeasured"
    // escapes).
    const MEAS: Measurement[] = [
      { model: QWEN_05, scheme: "fp16",       n_ctx: 1024, perplexity: 4.15, decode_ms_per_token: 15.4 },
      { model: QWEN_05, scheme: "int8-fakequant", n_ctx: 1024, perplexity: 5.16, decode_ms_per_token: 6.0 },
      { model: QWEN_05, scheme: "int8-kivi",  n_ctx: 1024, perplexity: 5.16, decode_ms_per_token: 5.28 },
      { model: QWEN_05, scheme: "int4-kivi",  n_ctx: 1024, perplexity: 35.5, decode_ms_per_token: 5.9 },
      { model: QWEN_05, scheme: "int4-fakequant", n_ctx: 1024, perplexity: 22.2, decode_ms_per_token: 139.6 },
      { model: QWEN_05, scheme: "eviction-sink", n_ctx: 1024, perplexity: 12323, decode_ms_per_token: 5.0 },
    ];
    const r = recommend(
      {
        minConcurrentUsers: 100,
        nCtx: 1024,
        modelCandidates: [QWEN_05],
        gpuCandidates: ["aws.g6.xlarge"],
        maxPerplexity: 6,
        maxDecodeMsPerToken: 20,
      },
      MEAS,
    );
    expect(r.accepted.length).toBeGreaterThan(0);
    // Top pick must be one of the int8 variants (both meet the gates;
    // fakequant has slightly more users, so it edges out by cost, but
    // int8-kivi is within a per-mille — either is a defensible #1).
    expect(["int8-fakequant", "int8-kivi"]).toContain(r.accepted[0]!.scheme);
  });
});
