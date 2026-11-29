// Tests for the share-state codec.
//
// Three contracts under test:
// 1. encode → decode is a stable round-trip for every field type.
// 2. The decoder never throws — malformed input falls back to defaults.
// 3. buildShareUrl composes origin + pathname + hash without trailing-
//    slash mishaps.

import { describe, expect, test } from "vitest";
import {
  buildShareUrl,
  decodeConfig,
  encodeConfig,
  type SharedState,
} from "./shareState";

// ---------------------------------------------------------------------------
// Encode / decode round-trip
// ---------------------------------------------------------------------------

describe("encode → decode round-trip", () => {
  test("planner full config", () => {
    const state: Partial<SharedState> = {
      tab: "planner",
      modelId: "Qwen/Qwen2.5-0.5B",
      vramGb: 16,
      gpuCount: 1,
      nCtx: 1024,
      overheadMb: 650,
      gpuId: "aws.g6.xlarge",
      utilisation: 0.7,
    };
    const hash = encodeConfig(state);
    const decoded = decodeConfig(hash);
    expect(decoded.tab).toBe("planner");
    expect(decoded.modelId).toBe("Qwen/Qwen2.5-0.5B");
    expect(decoded.vramGb).toBe(16);
    expect(decoded.gpuCount).toBe(1);
    expect(decoded.nCtx).toBe(1024);
    expect(decoded.overheadMb).toBe(650);
    expect(decoded.gpuId).toBe("aws.g6.xlarge");
    expect(decoded.utilisation).toBe(0.7);
    // Compare field stays null when not set.
    expect(decoded.modelIds).toBeNull();
  });

  test("compare multi-model", () => {
    const ids = [
      "Qwen/Qwen2.5-7B",
      "ilsp/Llama-Krikri-8B-Instruct",
      "ilsp/Meltemi-7B-Instruct-v1.5",
    ];
    const hash = encodeConfig({ tab: "compare", modelIds: ids, nCtx: 2048 });
    const decoded = decodeConfig(hash);
    expect(decoded.tab).toBe("compare");
    expect(decoded.modelIds).toEqual(ids);
    expect(decoded.nCtx).toBe(2048);
    expect(decoded.modelId).toBeNull();
  });

  test("encoder omits unset fields", () => {
    const hash = encodeConfig({ tab: "planner", vramGb: 24 });
    // Shortest possible — only the two real fields.
    expect(hash).toBe("tab=planner&vram=24");
  });

  test("model ids with slashes survive encoding", () => {
    const hash = encodeConfig({ modelId: "ilsp/Llama-Krikri-8B-Instruct" });
    expect(hash).toContain("model=ilsp%2FLlama-Krikri-8B-Instruct");
    expect(decodeConfig(hash).modelId).toBe("ilsp/Llama-Krikri-8B-Instruct");
  });

  test("decoder accepts leading '#'", () => {
    const hash = "#tab=compare&nctx=512";
    expect(decodeConfig(hash).tab).toBe("compare");
    expect(decodeConfig(hash).nCtx).toBe(512);
  });
});

// ---------------------------------------------------------------------------
// Robustness — decoder never throws, bad fields collapse to null
// ---------------------------------------------------------------------------

describe("decoder is defensive", () => {
  test("empty hash yields planner default + null fields", () => {
    const d = decodeConfig("");
    expect(d.tab).toBe("planner");
    expect(d.modelId).toBeNull();
    expect(d.vramGb).toBeNull();
  });

  test("unknown tab value reverts to planner default", () => {
    expect(decodeConfig("tab=yolo").tab).toBe("planner");
  });

  test("unknown keys are silently ignored", () => {
    const d = decodeConfig("tab=planner&future_field=42&vram=16");
    expect(d.tab).toBe("planner");
    expect(d.vramGb).toBe(16);
    // future_field never enters SharedState
    expect(Object.keys(d)).not.toContain("future_field");
  });

  test("non-numeric numeric fields fall back to null", () => {
    const d = decodeConfig("vram=abc&nctx=NaN&overhead=-100&util=-0.1");
    expect(d.vramGb).toBeNull();
    expect(d.nCtx).toBeNull();
    expect(d.overheadMb).toBeNull();
    expect(d.utilisation).toBeNull();
  });

  test("utilisation > 1 rejected", () => {
    expect(decodeConfig("util=1.5").utilisation).toBeNull();
    expect(decodeConfig("util=0.95").utilisation).toBe(0.95);
  });

  test("malformed URL encoding is dropped, not thrown", () => {
    // '%' with no hex causes decodeURIComponent to throw — codec must swallow it.
    const d = decodeConfig("model=%ZZbroken&vram=16");
    expect(d.modelId).toBeNull();
    expect(d.vramGb).toBe(16);
  });

  test("pair without '=' is skipped", () => {
    const d = decodeConfig("vram=16&loosetoken&nctx=512");
    expect(d.vramGb).toBe(16);
    expect(d.nCtx).toBe(512);
  });

  test("empty model list drops to null", () => {
    expect(decodeConfig("models=").modelIds).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// buildShareUrl
// ---------------------------------------------------------------------------

describe("buildShareUrl", () => {
  test("joins origin + pathname + hash", () => {
    const url = buildShareUrl(
      "https://georgebon5.github.io",
      "/greekkv/",
      { tab: "planner", vramGb: 16 },
    );
    expect(url).toBe("https://georgebon5.github.io/greekkv/#tab=planner&vram=16");
  });

  test("trims trailing slashes from pathname before appending hash", () => {
    const url = buildShareUrl(
      "https://georgebon5.github.io",
      "/greekkv///",
      { tab: "compare" },
    );
    expect(url).toBe("https://georgebon5.github.io/greekkv/#tab=compare");
  });

  test("empty state yields clean base URL", () => {
    const url = buildShareUrl("https://x.test", "/", {});
    expect(url).toBe("https://x.test/");
  });
});
