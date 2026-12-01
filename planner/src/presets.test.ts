// Tests for the preset registry.

import { describe, expect, test } from "vitest";
import { ALL_SCHEMES, type Scheme } from "./capacity";
import { KNOWN_MODELS } from "./models";
import { RECOMMEND_PRESETS, findPreset } from "./presets";

describe("preset registry", () => {
  test("has at least the five canonical presets", () => {
    const ids = RECOMMEND_PRESETS.map((p) => p.id);
    expect(ids).toContain("startup");
    expect(ids).toContain("production");
    expect(ids).toContain("cost-first");
    expect(ids).toContain("quality-first");
    expect(ids).toContain("greek-focus");
  });

  test("findPreset resolves known id and returns null for unknown", () => {
    expect(findPreset("startup")).not.toBeNull();
    expect(findPreset("nonsense")).toBeNull();
  });

  test("every preset has values + description + label", () => {
    for (const p of RECOMMEND_PRESETS) {
      expect(p.label.length).toBeGreaterThan(0);
      expect(p.description.length).toBeGreaterThan(0);
      expect(p.values).toBeDefined();
      expect(p.values.minUsers).toBeGreaterThanOrEqual(0);
      expect(p.values.nCtx).toBeGreaterThan(0);
    }
  });

  test("quality-first preset restricts to safe schemes", () => {
    const p = findPreset("quality-first")!;
    const schemes = p.values.schemeFilter!;
    expect(schemes.has("fp16")).toBe(true);
    expect(schemes.has("int8-kivi")).toBe(true);
    expect(schemes.has("int4-fakequant")).toBe(false);
    expect(schemes.has("eviction-sink")).toBe(false);
  });

  test("cost-first preset picks aggressive schemes only", () => {
    const p = findPreset("cost-first")!;
    const schemes = p.values.schemeFilter!;
    expect(schemes.has("eviction-sink")).toBe(true);
    expect(schemes.has("fp16")).toBe(false);
  });

  test("greek-focus preset narrows to Greek-aware models", () => {
    const p = findPreset("greek-focus")!;
    const models = p.values.modelFilter!;
    expect(models.has("ilsp/Llama-Krikri-8B-Instruct")).toBe(true);
    expect(models.has("ilsp/Meltemi-7B-Instruct-v1.5")).toBe(true);
    expect(models.has("Qwen/Qwen2.5-7B")).toBe(false);
  });

  test("production preset carries both quality floors", () => {
    const p = findPreset("production")!;
    expect(typeof p.values.maxPpl).toBe("number");
    expect(typeof p.values.maxDecodeMs).toBe("number");
  });

  test("every model referenced in a preset exists in KNOWN_MODELS", () => {
    const known = new Set(KNOWN_MODELS.map((m) => m.id));
    for (const p of RECOMMEND_PRESETS) {
      for (const m of p.values.modelFilter ?? []) {
        expect(known.has(m)).toBe(true);
      }
    }
  });

  test("every scheme referenced in a preset is a valid Scheme", () => {
    const valid = new Set<Scheme>(ALL_SCHEMES);
    for (const p of RECOMMEND_PRESETS) {
      for (const s of p.values.schemeFilter ?? []) {
        expect(valid.has(s)).toBe(true);
      }
    }
  });
});
