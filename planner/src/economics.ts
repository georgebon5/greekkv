// TypeScript port of src/greekkv/economics.py.
//
// The planner recomputes capacity + cost in-browser so the UI stays
// snappy. The price registry is a snapshot; when the Python side
// bumps as_of + rate, this file follows in the same commit. Parity
// against the Python reference is pinned by planner/src/economics.test.ts.

import { capacity, type ArchConfig, type Scheme } from "./capacity";

export const DEFAULT_UTILISATION = 0.70;
export const HOURS_PER_MONTH = 24 * 30;

export interface GPUPrice {
  id: string;
  name: string;
  vram_gib: number;
  usd_per_hour: number;
  as_of: string;      // YYYY-MM-DD
  source_url: string;
}

// Keep in sync with src/greekkv/economics.py GPU_PRICES.
export const GPU_PRICES: Record<string, GPUPrice> = {
  "aws.g5.xlarge": {
    id: "aws.g5.xlarge",
    name: "AWS g5.xlarge (A10G 24 GiB)",
    vram_gib: 24,
    usd_per_hour: 1.006,
    as_of: "2026-11-28",
    source_url: "https://aws.amazon.com/ec2/instance-types/g5/",
  },
  "aws.g5.2xlarge": {
    id: "aws.g5.2xlarge",
    name: "AWS g5.2xlarge (A10G 24 GiB)",
    vram_gib: 24,
    usd_per_hour: 1.212,
    as_of: "2026-11-28",
    source_url: "https://aws.amazon.com/ec2/instance-types/g5/",
  },
  "aws.g6.xlarge": {
    id: "aws.g6.xlarge",
    name: "AWS g6.xlarge (L4 24 GiB)",
    vram_gib: 24,
    usd_per_hour: 0.805,
    as_of: "2026-11-28",
    source_url: "https://aws.amazon.com/ec2/instance-types/g6/",
  },
  "aws.p4d.24xlarge.one_gpu": {
    id: "aws.p4d.24xlarge.one_gpu",
    name: "AWS p4d.24xlarge (1 × A100 40 GiB, 1/8 of node)",
    vram_gib: 40,
    usd_per_hour: 4.096,
    as_of: "2026-11-28",
    source_url: "https://aws.amazon.com/ec2/instance-types/p4/",
  },
  "aws.p5.48xlarge.one_gpu": {
    id: "aws.p5.48xlarge.one_gpu",
    name: "AWS p5.48xlarge (1 × H100 80 GiB, 1/8 of node)",
    vram_gib: 80,
    usd_per_hour: 12.288,
    as_of: "2026-11-28",
    source_url: "https://aws.amazon.com/ec2/instance-types/p5/",
  },
  "lambda.a10": {
    id: "lambda.a10",
    name: "Lambda Labs A10 (24 GiB)",
    vram_gib: 24,
    usd_per_hour: 0.75,
    as_of: "2026-11-28",
    source_url: "https://lambdalabs.com/service/gpu-cloud",
  },
  "lambda.a100_40": {
    id: "lambda.a100_40",
    name: "Lambda Labs A100 (40 GiB)",
    vram_gib: 40,
    usd_per_hour: 1.29,
    as_of: "2026-11-28",
    source_url: "https://lambdalabs.com/service/gpu-cloud",
  },
  "lambda.h100": {
    id: "lambda.h100",
    name: "Lambda Labs H100 (80 GiB)",
    vram_gib: 80,
    usd_per_hour: 2.49,
    as_of: "2026-11-28",
    source_url: "https://lambdalabs.com/service/gpu-cloud",
  },
  "runpod.rtx_4090": {
    id: "runpod.rtx_4090",
    name: "Runpod RTX 4090 (24 GiB)",
    vram_gib: 24,
    usd_per_hour: 0.44,
    as_of: "2026-11-28",
    source_url: "https://www.runpod.io/pricing",
  },
  "runpod.a100_80": {
    id: "runpod.a100_80",
    name: "Runpod A100 (80 GiB)",
    vram_gib: 80,
    usd_per_hour: 1.89,
    as_of: "2026-11-28",
    source_url: "https://www.runpod.io/pricing",
  },
};

export function monthlyCostUsd(gpu: GPUPrice, utilisation: number = DEFAULT_UTILISATION): number {
  if (utilisation < 0 || utilisation > 1) {
    throw new Error(`utilisation must be in [0, 1], got ${utilisation}`);
  }
  return gpu.usd_per_hour * HOURS_PER_MONTH * utilisation;
}

export interface CostRow {
  scheme: Scheme;
  users: number;
  monthlyCostUsd: number;
  usdPerUserPerMonth: number; // Infinity when users === 0
  gpu: GPUPrice;
  utilisation: number;
}

export function costPerUser(
  cfg: ArchConfig,
  scheme: Scheme,
  gpu: GPUPrice,
  nCtx: number,
  utilisation: number = DEFAULT_UTILISATION,
  overheadBytes?: number,
): CostRow {
  const cap = capacity({
    cfg,
    vram_bytes: gpu.vram_gib * 1024 ** 3,
    n_ctx: nCtx,
    scheme,
    ...(overheadBytes !== undefined ? { overhead_bytes: overheadBytes } : {}),
  });
  const monthly = monthlyCostUsd(gpu, utilisation);
  const perUser =
    cap.max_concurrent_users === 0 ? Number.POSITIVE_INFINITY : monthly / cap.max_concurrent_users;
  return {
    scheme,
    users: cap.max_concurrent_users,
    monthlyCostUsd: monthly,
    usdPerUserPerMonth: perUser,
    gpu,
    utilisation,
  };
}
