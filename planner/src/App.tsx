import { useCallback, useEffect, useMemo, useState } from "react";

import { CompareView } from "./CompareView";
import { DashboardView } from "./DashboardView";
import { type Dataset, loadDataset } from "./measurements";
import { PlannerView } from "./PlannerView";
import { RecommendView } from "./RecommendView";
import { decodeConfig, encodeConfig, type SharedState, type Tab } from "./shareState";
import { TokenizerView } from "./TokenizerView";

const TABS: Array<{ id: Tab; label: string }> = [
  { id: "planner", label: "Planner" },
  { id: "compare", label: "Compare" },
  { id: "recommend", label: "Recommend" },
  { id: "tokenizer", label: "Tokenizer" },
  { id: "dashboard", label: "Dashboard" },
];

export function App() {
  // Read the hash exactly once at mount so a fresh page-load respects
  // the shared config. Thereafter we track the tab in React state and
  // write the hash on every nav / control change (done inside the
  // child views).
  const initial = useMemo<SharedState>(
    () =>
      typeof window === "undefined"
        ? decodeConfig("")
        : decodeConfig(window.location.hash),
    [],
  );
  const [tab, setTab] = useState<Tab>(initial.tab);
  const [dataset, setDataset] = useState<Dataset | null>(null);

  useEffect(() => {
    void loadDataset(import.meta.env.BASE_URL).then(setDataset);
  }, []);

  // When the user clicks a tab, mirror it into the hash under the
  // same key the codec expects. Keep every other hash field as-is so
  // a sharable deep link survives tab switches.
  const switchTab = useCallback((next: Tab) => {
    setTab(next);
    if (typeof window === "undefined") return;
    const current = decodeConfig(window.location.hash);
    current.tab = next;
    // Re-encode so the key order stays canonical.
    const hash = encodeConfig(current);
    // history.replaceState keeps us from flooding the back button.
    const base = `${window.location.pathname}${window.location.search}`;
    const url = hash ? `${base}#${hash}` : base;
    window.history.replaceState(null, "", url);
  }, []);

  return (
    <main>
      <header>
        <h1>GreekKV</h1>
        <nav className="tabs" aria-label="Views">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              className={tab === t.id ? "tab active" : "tab"}
              onClick={() => switchTab(t.id)}
              aria-current={tab === t.id ? "page" : undefined}
            >
              {t.label}
            </button>
          ))}
        </nav>
      </header>

      {tab === "planner" && <PlannerView dataset={dataset} initial={initial} />}
      {tab === "compare" && <CompareView initial={initial} />}
      {tab === "recommend" && <RecommendView dataset={dataset} />}
      {tab === "tokenizer" && <TokenizerView />}
      {tab === "dashboard" && <DashboardView dataset={dataset} />}

      <footer>
        <p className="muted">
          Dataset:{" "}
          {dataset ? (
            <>
              <code>data.json</code> generated {dataset.generated_at} ·{" "}
              {dataset.measurements.length} planner rows · schema v
              {dataset.schema_version}
            </>
          ) : (
            "offline (no measurements loaded — hardware numbers still exact)"
          )}
        </p>
      </footer>
    </main>
  );
}
