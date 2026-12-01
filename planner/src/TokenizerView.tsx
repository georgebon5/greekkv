// Tokenizer playground tab (T42).
//
// The one view in the planner that is not about GPU budgets. Pick a
// sample Greek text, see how many tokens each tokenizer spends on it.
// The headline the whole GreekKV project leans on — "Qwen spends
// 4.38× more tokens per Greek word than Krikri" — reads here as a
// row-by-row ratio you can scroll past with your eyes.

import { useEffect, useMemo, useState } from "react";

import { formatInt, formatNumber } from "./format";
import {
  aggregateFertility,
  elEnRatio,
  fertility,
  loadTokenizerDataset,
  type TokenizerDataset,
  type TokenizerSample,
} from "./tokenizerSamples";

export function TokenizerView() {
  const [ds, setDs] = useState<TokenizerDataset | null>(null);
  const [sampleId, setSampleId] = useState<string | null>(null);

  useEffect(() => {
    void loadTokenizerDataset(import.meta.env.BASE_URL).then((d) => {
      setDs(d);
      if (d && d.samples.length > 0 && sampleId === null) {
        // Default to the first Greek news sample so the tab opens with
        // the signal that most clearly carries the headline story.
        const greek = d.samples.find((s) => s.language === "el");
        setSampleId(greek?.id ?? d.samples[0]!.id);
      }
    });
    // Run once on mount only.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const sample = useMemo<TokenizerSample | null>(() => {
    if (!ds || !sampleId) return null;
    return ds.samples.find((s) => s.id === sampleId) ?? null;
  }, [ds, sampleId]);

  if (!ds) {
    return (
      <section className="placeholder">
        Loading tokenizer samples…
      </section>
    );
  }

  return (
    <>
      <p className="lede">
        The one view in GreekKV that is not about GPU budgets. Each sample
        text is tokenised by every tokenizer below, offline; the UI reads
        the committed numbers. The <code>EL / EN</code> row at the bottom
        is the headline number of the project: <strong>Qwen2.5 spends
        ~4× more tokens per Greek word than Krikri or Meltemi do.</strong>
      </p>

      <section className="controls tokenizer-controls">
        <label>
          Sample text
          <select
            value={sampleId ?? ""}
            onChange={(e) => setSampleId(e.target.value)}
          >
            {ds.samples.map((s) => (
              <option key={s.id} value={s.id}>
                {s.language === "el" ? "🇬🇷" : "🇬🇧"}  {s.title}
              </option>
            ))}
          </select>
        </label>
      </section>

      {sample && <SampleBlock sample={sample} ds={ds} />}

      <AggregateBlock ds={ds} />
    </>
  );
}

function SampleBlock({
  sample,
  ds,
}: {
  sample: TokenizerSample;
  ds: TokenizerDataset;
}) {
  // Find the per-sample min so we can highlight the "winner" (fewest
  // tokens) with a subtle emphasis — it's useful to see which
  // tokenizer is cheapest *for this specific text*.
  const minCount = Math.min(
    ...ds.tokenizers.map((t) => sample.tokens[t.id] ?? Number.POSITIVE_INFINITY),
  );
  return (
    <section className="tokenizer-sample">
      <blockquote className="sample-text">{sample.text}</blockquote>
      <div className="sample-meta muted">
        language: <code>{sample.language}</code> · words: {sample.words} ·
        characters: {sample.characters}
      </div>
      <table className="sample-table">
        <thead>
          <tr>
            <th>Tokenizer</th>
            <th className="num">Tokens</th>
            <th className="num">Tokens / word</th>
            <th className="num">vs cheapest</th>
          </tr>
        </thead>
        <tbody>
          {ds.tokenizers.map((t) => {
            const count = sample.tokens[t.id];
            if (count === undefined) return null;
            const perWord = fertility(sample, t.id);
            const vsMin = count / minCount;
            const isMin = count === minCount;
            return (
              <tr key={t.id} className={isMin ? "sample-row-winner" : undefined}>
                <td>
                  <code>{t.label}</code>
                  <span className="muted"> · {t.id}</span>
                </td>
                <td className="num">{formatInt(count)}</td>
                <td className="num">{formatNumber(perWord)}</td>
                <td className="num">
                  {isMin ? (
                    <span className="savings-num">cheapest</span>
                  ) : (
                    `${vsMin.toFixed(2)}×`
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}

function AggregateBlock({ ds }: { ds: TokenizerDataset }) {
  return (
    <section className="results tokenizer-aggregate">
      <h2 className="ranked-title">Aggregate fertility across every committed sample</h2>
      <p className="muted">
        One row per tokenizer. Fertility is <code>total_tokens / total_words</code>{" "}
        summed over the Greek and English sample subsets. The{" "}
        <code>EL / EN</code> column is the final tokenizer tax: the ratio a
        Greek deployment pays before quantization has a say.
      </p>
      <table>
        <thead>
          <tr>
            <th>Tokenizer</th>
            <th className="num">EL tok/word</th>
            <th className="num">EN tok/word</th>
            <th className="num">EL / EN</th>
          </tr>
        </thead>
        <tbody>
          {ds.tokenizers.map((t) => {
            const el = aggregateFertility(ds, t.id, "el");
            const en = aggregateFertility(ds, t.id, "en");
            const ratio = elEnRatio(ds, t.id);
            const bad = Number.isFinite(ratio) && ratio > 1.5;
            return (
              <tr key={t.id}>
                <td>
                  <code>{t.label}</code>
                  <span className="muted"> · {t.id}</span>
                </td>
                <td className="num">{formatNumber(el)}</td>
                <td className="num">{formatNumber(en)}</td>
                <td className="num">
                  {bad ? (
                    <span className="tokenizer-bad">{ratio.toFixed(2)}×</span>
                  ) : (
                    `${ratio.toFixed(2)}×`
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}
