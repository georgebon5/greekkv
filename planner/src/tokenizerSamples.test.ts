// Tests for the T42 tokenizer-samples helpers.
//
// The committed JSON is the source of truth for the UI, so the
// invariants we need to pin are:
// 1. fertility / aggregates do the right division;
// 2. the committed dataset actually carries the headline story
//    (Qwen's EL/EN ratio is >> Krikri's). This catches "someone
//    regenerated the JSON and the numbers look wrong" before deploy.

import { describe, expect, test } from "vitest";
import {
  aggregateFertility,
  elEnRatio,
  fertility,
  type TokenizerDataset,
  type TokenizerSample,
} from "./tokenizerSamples";
import committed from "../public/tokenizer_samples.json";

const DS = committed as TokenizerDataset;

function fakeSample(
  id: string,
  language: "el" | "en",
  words: number,
  tokens: Record<string, number>,
): TokenizerSample {
  return {
    id,
    language,
    title: id,
    text: "x ".repeat(words).trim(),
    words,
    characters: words * 2 - 1,
    tokens,
  };
}

// ---------------------------------------------------------------------------
// Pure helpers — fertility math
// ---------------------------------------------------------------------------

describe("fertility helpers", () => {
  test("fertility = tokens / words", () => {
    const s = fakeSample("x", "el", 10, { a: 20, b: 50 });
    expect(fertility(s, "a")).toBe(2);
    expect(fertility(s, "b")).toBe(5);
  });

  test("missing tokenizer id → NaN", () => {
    const s = fakeSample("x", "el", 10, { a: 20 });
    expect(Number.isNaN(fertility(s, "missing"))).toBe(true);
  });

  test("zero words → NaN (does not divide by zero)", () => {
    const s = fakeSample("x", "el", 0, { a: 0 });
    expect(Number.isNaN(fertility(s, "a"))).toBe(true);
  });

  test("aggregateFertility sums across language subset", () => {
    const ds: TokenizerDataset = {
      schema_version: 1,
      tokenizers: [{ id: "a", label: "A" }],
      samples: [
        fakeSample("el1", "el", 10, { a: 40 }),
        fakeSample("el2", "el", 20, { a: 100 }),
        fakeSample("en1", "en", 10, { a: 10 }),
      ],
    };
    // EL: (40+100)/(10+20) = 140/30 ≈ 4.67
    expect(aggregateFertility(ds, "a", "el")).toBeCloseTo(140 / 30);
    // EN: 10/10 = 1
    expect(aggregateFertility(ds, "a", "en")).toBe(1);
  });

  test("elEnRatio divides EL by EN fertility", () => {
    const ds: TokenizerDataset = {
      schema_version: 1,
      tokenizers: [{ id: "a", label: "A" }],
      samples: [
        fakeSample("el1", "el", 10, { a: 40 }),
        fakeSample("en1", "en", 10, { a: 10 }),
      ],
    };
    // 4.0 / 1.0 = 4.0
    expect(elEnRatio(ds, "a")).toBe(4);
  });

  test("elEnRatio returns NaN when either side is missing", () => {
    const ds: TokenizerDataset = {
      schema_version: 1,
      tokenizers: [{ id: "a", label: "A" }],
      samples: [fakeSample("el1", "el", 10, { a: 40 })], // no EN
    };
    expect(Number.isNaN(elEnRatio(ds, "a"))).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Committed dataset carries the headline story
// ---------------------------------------------------------------------------

describe("committed tokenizer dataset", () => {
  test("has schema v1", () => {
    expect(DS.schema_version).toBe(1);
  });

  test("has at least Krikri and Qwen tokenizers", () => {
    const ids = DS.tokenizers.map((t) => t.id);
    expect(ids).toContain("ilsp/Llama-Krikri-8B-Instruct");
    expect(ids).toContain("Qwen/Qwen2.5-7B-Instruct");
  });

  test("has both Greek and English samples", () => {
    const languages = new Set(DS.samples.map((s) => s.language));
    expect(languages.has("el")).toBe(true);
    expect(languages.has("en")).toBe(true);
  });

  test("Qwen tax is ≥ 3× (headline story)", () => {
    const qwen = elEnRatio(DS, "Qwen/Qwen2.5-7B-Instruct");
    expect(qwen).toBeGreaterThanOrEqual(3);
  });

  test("Krikri EL/EN ratio is < 1.5× (Greek-aware tokenizer)", () => {
    const krikri = elEnRatio(DS, "ilsp/Llama-Krikri-8B-Instruct");
    expect(krikri).toBeLessThan(1.5);
  });

  test("Qwen tax is strictly larger than Krikri tax", () => {
    const qwen = elEnRatio(DS, "Qwen/Qwen2.5-7B-Instruct");
    const krikri = elEnRatio(DS, "ilsp/Llama-Krikri-8B-Instruct");
    // 2× headroom so a regenerated JSON that quietly flips the two
    // never slips through.
    expect(qwen).toBeGreaterThan(krikri * 2);
  });

  test("every sample has a token count for every tokenizer", () => {
    for (const s of DS.samples) {
      for (const t of DS.tokenizers) {
        expect(s.tokens[t.id]).toBeGreaterThan(0);
      }
    }
  });
});
