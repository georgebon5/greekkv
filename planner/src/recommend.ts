// T40 — prescriptive planner.
//
// Given user requirements (min concurrent users, context length,
// optional quality + latency floors), scan the Cartesian product of
// (model × scheme × GPU) and return the candidates sorted by
// $/user/month. This turns the planner from "ask me a what-if" into
// "tell me what to deploy".
//
// The recommender is intentionally a thin layer over the existing
// capacity + economics code paths. It does not invent numbers — it
// enumerates the same cells the Planner tab would show, filters by
// constraints, and ranks. Every row carries a short explanation of
// *why* it was accepted or rejected so the UI can show a reader why
// their preferred config did not make the cut.

import { ALL_SCHEMES, capacity, type Scheme } from "./capacity";
import {
  DEFAULT_UTILISATION,
  GPU_PRICES,
  monthlyCostUsd,
  type GPUPrice,
} from "./economics";
import type { Measurement } from "./measurements";
import { KNOWN_MODELS, type KnownModel } from "./models";

export interface Requirements {
  minConcurrentUsers: number;
  nCtx: number;
  modelCandidates?: string[];   // defaults: all KNOWN_MODELS ids
  gpuCandidates?: string[];     // defaults: all GPU_PRICES ids
  schemeCandidates?: Scheme[];  // defaults: ALL_SCHEMES
  // Soft constraints — rows that have no measurement for this triple
  // are *not* filtered out. The result carries a quality_gate flag so
  // the UI can surface the uncertainty.
  maxPerplexity?: number;
  maxDecodeMsPerToken?: number;
  gpuCount?: number;
  utilisation?: number;
  overheadBytes?: number;
}

export type RejectReason =
  | "not_enough_vram"      // weights do not fit the GPU at all
  | "not_enough_users"     // users < minConcurrentUsers
  | "ppl_exceeded"         // measured PPL > maxPerplexity
  | "decode_exceeded";     // measured decode ms > maxDecodeMsPerToken

export interface Candidate {
  model: KnownModel;
  scheme: Scheme;
  gpu: GPUPrice;
  users: number;
  monthlyCostUsd: number;
  usdPerUserPerMonth: number;
  measurement: Measurement | null;
  // Status tag + optional reason for the UI.
  accepted: boolean;
  rejectedBy: RejectReason | null;
  // "measurement-backed" when we had a measured cell for the quality
  // constraints we enforced; "unmeasured" when we had to accept on
  // hardware alone. Stays null when no quality constraint was set.
  qualityGate: "measurement-backed" | "unmeasured" | null;
}

export interface RecommendationResult {
  requirements: Requirements;
  accepted: Candidate[];   // sorted by usdPerUserPerMonth asc
  rejected: Candidate[];   // ordered by rejectedBy then $/user/mo
}

export function recommend(
  req: Requirements,
  measurements: Measurement[] = [],
): RecommendationResult {
  if (req.minConcurrentUsers < 0) {
    throw new Error(
      `minConcurrentUsers must be non-negative, got ${req.minConcurrentUsers}`,
    );
  }
  if (req.nCtx <= 0) {
    throw new Error(`nCtx must be positive, got ${req.nCtx}`);
  }

  const util = req.utilisation ?? DEFAULT_UTILISATION;
  const gpuCount = req.gpuCount ?? 1;
  const overheadBytes = req.overheadBytes ?? 650 * 1024 * 1024;

  const modelIds = req.modelCandidates ?? KNOWN_MODELS.map((m) => m.id);
  const gpuIds = req.gpuCandidates ?? Object.keys(GPU_PRICES);
  const schemes = req.schemeCandidates ?? [...ALL_SCHEMES];

  const measIndex = new Map<string, Measurement>();
  for (const m of measurements) {
    measIndex.set(key(m.model, m.scheme, m.n_ctx), m);
  }

  const accepted: Candidate[] = [];
  const rejected: Candidate[] = [];

  for (const modelId of modelIds) {
    const model = KNOWN_MODELS.find((m) => m.id === modelId);
    if (!model) continue;
    for (const gpuId of gpuIds) {
      const gpu = GPU_PRICES[gpuId];
      if (!gpu) continue;
      const vramBytes = gpu.vram_gib * 1024 ** 3 * gpuCount;
      const monthly = monthlyCostUsd(gpu, util) * gpuCount;

      for (const scheme of schemes) {
        const cap = capacity({
          cfg: model,
          vram_bytes: vramBytes,
          n_ctx: req.nCtx,
          scheme,
          overhead_bytes: overheadBytes,
        });
        const measurement = measIndex.get(key(modelId, scheme, req.nCtx)) ?? null;
        const perUser =
          cap.max_concurrent_users === 0
            ? Number.POSITIVE_INFINITY
            : monthly / cap.max_concurrent_users;

        const candidate: Candidate = {
          model,
          scheme,
          gpu,
          users: cap.max_concurrent_users,
          monthlyCostUsd: monthly,
          usdPerUserPerMonth: perUser,
          measurement,
          accepted: false,
          rejectedBy: null,
          qualityGate: qualityGateFor(req, measurement),
        };

        // Hardware gates (always enforced).
        if (cap.max_concurrent_users === 0) {
          candidate.rejectedBy = "not_enough_vram";
          rejected.push(candidate);
          continue;
        }
        if (cap.max_concurrent_users < req.minConcurrentUsers) {
          candidate.rejectedBy = "not_enough_users";
          rejected.push(candidate);
          continue;
        }

        // Quality gates (only enforced when we have a measurement for them).
        if (
          req.maxPerplexity !== undefined &&
          measurement &&
          measurement.perplexity !== undefined &&
          measurement.perplexity > req.maxPerplexity
        ) {
          candidate.rejectedBy = "ppl_exceeded";
          rejected.push(candidate);
          continue;
        }
        if (
          req.maxDecodeMsPerToken !== undefined &&
          measurement &&
          measurement.decode_ms_per_token !== undefined &&
          measurement.decode_ms_per_token > req.maxDecodeMsPerToken
        ) {
          candidate.rejectedBy = "decode_exceeded";
          rejected.push(candidate);
          continue;
        }

        candidate.accepted = true;
        accepted.push(candidate);
      }
    }
  }

  accepted.sort((a, b) => a.usdPerUserPerMonth - b.usdPerUserPerMonth);
  rejected.sort((a, b) => {
    // not_enough_vram < not_enough_users < quality rejections, then $/user asc.
    const order = {
      not_enough_vram: 0,
      not_enough_users: 1,
      ppl_exceeded: 2,
      decode_exceeded: 3,
    } as const;
    const da = order[a.rejectedBy as RejectReason];
    const db = order[b.rejectedBy as RejectReason];
    if (da !== db) return da - db;
    return a.usdPerUserPerMonth - b.usdPerUserPerMonth;
  });

  return { requirements: req, accepted, rejected };
}

function qualityGateFor(req: Requirements, m: Measurement | null): "measurement-backed" | "unmeasured" | null {
  const wantsQuality = req.maxPerplexity !== undefined || req.maxDecodeMsPerToken !== undefined;
  if (!wantsQuality) return null;
  if (!m) return "unmeasured";
  const pplOk = req.maxPerplexity === undefined || m.perplexity !== undefined;
  const decodeOk = req.maxDecodeMsPerToken === undefined || m.decode_ms_per_token !== undefined;
  return pplOk && decodeOk ? "measurement-backed" : "unmeasured";
}

function key(model: string, scheme: string, n_ctx: number): string {
  return `${model}\x00${scheme}\x00${n_ctx}`;
}
