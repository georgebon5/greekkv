// Static loader + helpers για το Tokenizer tab (T42).
//
// Reads planner/public/tokenizer_samples.json, which the author
// regenerated locally through scripts/build_tokenizer_samples.py.
// We never ship a real tokenizer to the browser — each HF repo is
// 50+ MB and the point of the tab is the comparison, not live
// tokenisation of arbitrary text.

export interface TokenizerMeta {
  id: string;
  label: string;
}

export interface TokenizerSample {
  id: string;
  language: "el" | "en";
  title: string;
  text: string;
  words: number;
  characters: number;
  tokens: Record<string, number>; // tokenizer_id → token count
}

export interface TokenizerDataset {
  schema_version: number;
  tokenizers: TokenizerMeta[];
  samples: TokenizerSample[];
}

export async function loadTokenizerDataset(basePath: string): Promise<TokenizerDataset | null> {
  const url = `${basePath.replace(/\/$/, "")}/tokenizer_samples.json`;
  try {
    const res = await fetch(url, { cache: "no-cache" });
    if (!res.ok) return null;
    return (await res.json()) as TokenizerDataset;
  } catch {
    return null;
  }
}

export function fertility(sample: TokenizerSample, tokenizerId: string): number {
  const n = sample.tokens[tokenizerId];
  if (n === undefined || sample.words === 0) return Number.NaN;
  return n / sample.words;
}

// Aggregate per-tokenizer fertility across every sample of a chosen
// language. Returns NaN when no samples match the language filter.
export function aggregateFertility(
  ds: TokenizerDataset,
  tokenizerId: string,
  language: "el" | "en",
): number {
  let totalTokens = 0;
  let totalWords = 0;
  for (const s of ds.samples) {
    if (s.language !== language) continue;
    const n = s.tokens[tokenizerId];
    if (n === undefined) continue;
    totalTokens += n;
    totalWords += s.words;
  }
  if (totalWords === 0) return Number.NaN;
  return totalTokens / totalWords;
}

// The ratio EL/EN. Use for the headline "tokenizer tax" column.
export function elEnRatio(ds: TokenizerDataset, tokenizerId: string): number {
  const el = aggregateFertility(ds, tokenizerId, "el");
  const en = aggregateFertility(ds, tokenizerId, "en");
  if (!Number.isFinite(el) || !Number.isFinite(en) || en === 0) return Number.NaN;
  return el / en;
}
