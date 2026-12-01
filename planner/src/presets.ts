// Preset profiles για το Recommend view (T43).
//
// Κάθε preset είναι μία προκαθορισμένη σύνθεση requirements που
// απαντά σε μια τυπική ερώτηση ('startup, budget tight, how many
// users can I serve?' / 'production, I need quality above all' /
// 'cost-first, break me the cheapest config regardless of quality').
//
// Δεν αλλάζει τίποτα στο underlying recommender — το μόνο που κάνει
// είναι να προτείνει ένα τίμιο default set. Ο reader πάντα μπορεί να
// πειράξει τα controls μετά.

import type { Scheme } from "./capacity";

export interface RecommendPreset {
  id: string;
  label: string;
  description: string;
  // Partial so κάθε preset μπορεί να αφήσει ό,τι δεν τον ενδιαφέρει
  // αμετάβλητο. 'reset' preset overrides όλα σε defaults.
  values: {
    minUsers?: number;
    nCtx?: number;
    maxPpl?: number | "";
    maxDecodeMs?: number | "";
    utilisation?: number;
    overheadMb?: number;
    modelFilter?: Set<string>;
    schemeFilter?: Set<Scheme>;
  };
}

const ALL_SCHEMES_SET = new Set<Scheme>([
  "fp16",
  "int8-fakequant",
  "int8-kivi",
  "int4-fakequant",
  "int4-kivi",
  "eviction-sink",
]);

// Models reused from models.ts (hard-coded ids to avoid circular import).
const ALL_MODELS = new Set<string>([
  "Qwen/Qwen2.5-0.5B",
  "Qwen/Qwen2.5-7B",
  "ilsp/Llama-Krikri-8B-Instruct",
  "ilsp/Meltemi-7B-Instruct-v1.5",
]);

const GREEK_MODELS = new Set<string>([
  "ilsp/Llama-Krikri-8B-Instruct",
  "ilsp/Meltemi-7B-Instruct-v1.5",
]);

const SAFE_SCHEMES = new Set<Scheme>(["fp16", "int8-fakequant", "int8-kivi"]);
const AGGRESSIVE_SCHEMES = new Set<Scheme>([
  "int4-kivi",
  "int4-fakequant",
  "eviction-sink",
]);

export const RECOMMEND_PRESETS: RecommendPreset[] = [
  {
    id: "startup",
    label: "Startup",
    description:
      "Minimum viable deployment: 100 users, 1024 ctx, no quality floor. Shows the cheapest config money can buy on any GPU in the registry.",
    values: {
      minUsers: 100,
      nCtx: 1024,
      maxPpl: "",
      maxDecodeMs: "",
      utilisation: 0.7,
      overheadMb: 650,
      modelFilter: new Set(ALL_MODELS),
      schemeFilter: new Set(ALL_SCHEMES_SET),
    },
  },
  {
    id: "production",
    label: "Production",
    description:
      "Serious deployment: 500 users, 1024 ctx, PPL ≤ 6 and decode ≤ 20 ms. Rejects schemes with measured quality cliffs (int4-fakequant trap, eviction-sink floor).",
    values: {
      minUsers: 500,
      nCtx: 1024,
      maxPpl: 6,
      maxDecodeMs: 20,
      utilisation: 0.7,
      overheadMb: 650,
      modelFilter: new Set(ALL_MODELS),
      schemeFilter: new Set(ALL_SCHEMES_SET),
    },
  },
  {
    id: "cost-first",
    label: "Cost-first",
    description:
      "Stretch the dollar as far as it goes: 100 users, 1024 ctx, keep every scheme including eviction-sink. Winner is usually the smallest model on the cheapest GPU with the loudest quantization.",
    values: {
      minUsers: 100,
      nCtx: 1024,
      maxPpl: "",
      maxDecodeMs: "",
      utilisation: 0.9,
      overheadMb: 650,
      modelFilter: new Set(ALL_MODELS),
      schemeFilter: new Set(AGGRESSIVE_SCHEMES),
    },
  },
  {
    id: "quality-first",
    label: "Quality-first",
    description:
      "No shortcuts: 200 users, 1024 ctx, only fp16 and int8 schemes. The $/user/mo is higher but every row is defensible on quality grounds.",
    values: {
      minUsers: 200,
      nCtx: 1024,
      maxPpl: 6,
      maxDecodeMs: 16,
      utilisation: 0.7,
      overheadMb: 650,
      modelFilter: new Set(ALL_MODELS),
      schemeFilter: new Set(SAFE_SCHEMES),
    },
  },
  {
    id: "greek-focus",
    label: "Greek-only",
    description:
      "Narrow the search to Greek-aware models (Krikri + Meltemi). Picks the cheapest config without paying the 3.77× Qwen tokenizer tax.",
    values: {
      minUsers: 100,
      nCtx: 1024,
      maxPpl: "",
      maxDecodeMs: "",
      utilisation: 0.7,
      overheadMb: 650,
      modelFilter: new Set(GREEK_MODELS),
      schemeFilter: new Set(ALL_SCHEMES_SET),
    },
  },
];

export function findPreset(id: string): RecommendPreset | null {
  return RECOMMEND_PRESETS.find((p) => p.id === id) ?? null;
}
