// Share-state codec (T39).
//
// Encodes the planner / compare config into the URL hash so a user can
// copy the browser bar and paste it anywhere. The hash stays on the
// client (never hits the network, never logs to server access logs)
// and is human-readable in query-string form, which beats base64 for
// debugging and copy-paste survivability.
//
// Format example (planner):
//   #tab=planner&model=Qwen/Qwen2.5-0.5B&vram=16&gpuc=1&nctx=1024
//       &overhead=650&gpu=aws.g6.xlarge&util=0.7
//
// Format example (compare):
//   #tab=compare&models=Qwen/Qwen2.5-7B,ilsp/Llama-Krikri-8B-Instruct
//       &vram=24&gpuc=1&nctx=1024&overhead=650&gpu=aws.g6.xlarge&util=0.7
//
// The decoder never throws on bad input. A malformed field just falls
// back to its default, because the alternative (crashing the whole
// planner because someone sent a bad link on Slack) is worse than
// silently losing one field.

export type Tab = "planner" | "compare" | "recommend" | "tokenizer" | "dashboard";

export interface SharedState {
  tab: Tab;
  modelId: string | null;        // planner tab
  modelIds: string[] | null;     // compare tab
  vramGb: number | null;
  gpuCount: number | null;
  nCtx: number | null;
  overheadMb: number | null;
  gpuId: string | null;          // "" when the user picked none
  utilisation: number | null;
}

const EMPTY: SharedState = {
  tab: "planner",
  modelId: null,
  modelIds: null,
  vramGb: null,
  gpuCount: null,
  nCtx: null,
  overheadMb: null,
  gpuId: null,
  utilisation: null,
};

const KEY_ALIASES = {
  tab: "tab",
  model: "model",
  models: "models",
  vram: "vram",
  gpuc: "gpuc",
  nctx: "nctx",
  overhead: "overhead",
  gpu: "gpu",
  util: "util",
} as const;

export function encodeConfig(s: Partial<SharedState>): string {
  const parts: string[] = [];
  if (s.tab) parts.push(`${KEY_ALIASES.tab}=${s.tab}`);
  if (s.modelId) parts.push(`${KEY_ALIASES.model}=${encodeURIComponent(s.modelId)}`);
  if (s.modelIds && s.modelIds.length > 0) {
    parts.push(
      `${KEY_ALIASES.models}=${s.modelIds.map(encodeURIComponent).join(",")}`,
    );
  }
  if (s.vramGb != null) parts.push(`${KEY_ALIASES.vram}=${s.vramGb}`);
  if (s.gpuCount != null) parts.push(`${KEY_ALIASES.gpuc}=${s.gpuCount}`);
  if (s.nCtx != null) parts.push(`${KEY_ALIASES.nctx}=${s.nCtx}`);
  if (s.overheadMb != null) parts.push(`${KEY_ALIASES.overhead}=${s.overheadMb}`);
  if (s.gpuId) parts.push(`${KEY_ALIASES.gpu}=${encodeURIComponent(s.gpuId)}`);
  if (s.utilisation != null) parts.push(`${KEY_ALIASES.util}=${s.utilisation}`);
  return parts.join("&");
}

export function decodeConfig(hash: string): SharedState {
  // Accept both "#x=y" and "x=y" shapes so the caller can pass
  // location.hash directly without re-stripping the "#".
  const raw = hash.startsWith("#") ? hash.slice(1) : hash;
  if (!raw) return { ...EMPTY };
  const out: SharedState = { ...EMPTY };
  for (const pair of raw.split("&")) {
    const eq = pair.indexOf("=");
    if (eq < 0) continue;
    const k = pair.slice(0, eq);
    const v = pair.slice(eq + 1);
    applyField(out, k, v);
  }
  return out;
}

function applyField(out: SharedState, key: string, raw: string): void {
  switch (key) {
    case "tab": {
      if (
        raw === "planner" ||
        raw === "compare" ||
        raw === "recommend" ||
        raw === "tokenizer" ||
        raw === "dashboard"
      ) {
        out.tab = raw;
      }
      break;
    }
    case "model": {
      const v = safeDecode(raw);
      if (v) out.modelId = v;
      break;
    }
    case "models": {
      const list = raw
        .split(",")
        .map(safeDecode)
        .filter((x): x is string => Boolean(x));
      if (list.length > 0) out.modelIds = list;
      break;
    }
    case "vram":
      out.vramGb = parseFiniteNonNegative(raw);
      break;
    case "gpuc":
      out.gpuCount = parseFiniteNonNegative(raw);
      break;
    case "nctx":
      out.nCtx = parseFiniteNonNegative(raw);
      break;
    case "overhead":
      out.overheadMb = parseFiniteNonNegative(raw);
      break;
    case "gpu": {
      const v = safeDecode(raw);
      if (v) out.gpuId = v;
      break;
    }
    case "util": {
      const v = parseFiniteNonNegative(raw);
      if (v != null && v <= 1) out.utilisation = v;
      break;
    }
    // Unknown fields are ignored — future-forward compatibility.
    default:
      break;
  }
}

function safeDecode(raw: string): string | null {
  try {
    const v = decodeURIComponent(raw);
    return v.length > 0 ? v : null;
  } catch {
    return null;
  }
}

function parseFiniteNonNegative(raw: string): number | null {
  const n = Number(raw);
  if (!Number.isFinite(n) || n < 0) return null;
  return n;
}

// Build a full URL for sharing. Caller passes the current browser
// `location` so the function works both in JSDOM and in production.
export function buildShareUrl(origin: string, pathname: string, state: Partial<SharedState>): string {
  const hash = encodeConfig(state);
  const base = `${origin}${pathname}`.replace(/\/+$/, "");
  return hash ? `${base}/#${hash}` : `${base}/`;
}
