// Copy-link + export toolbar shown above every view that has state
// worth sharing. The buttons stay small and self-contained — no view
// cares what the row shape is, it only passes an onExport callback
// that returns the CSV/JSON payload.

import { useState } from "react";

import { currentShareUrl } from "./useSharedState";
import type { SharedState } from "./shareState";

type Format = "csv" | "json";

export interface ShareBarProps {
  state: Partial<SharedState>;
  // onExport returns the text payload for the chosen format. Views
  // that have nothing to export (e.g. Dashboard) simply do not mount
  // the ShareBar.
  onExport?: (fmt: Format) => { filename: string; text: string } | null;
}

export function ShareBar({ state, onExport }: ShareBarProps) {
  const [copied, setCopied] = useState(false);

  async function copyLink() {
    const url = currentShareUrl(state);
    try {
      await navigator.clipboard.writeText(url);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback: open a prompt so the user can hand-copy — happens
      // when clipboard API is blocked (http://, insecure context).
      window.prompt("Copy this link:", url);
    }
  }

  function download(fmt: Format) {
    if (!onExport) return;
    const payload = onExport(fmt);
    if (!payload) return;
    const blob = new Blob([payload.text], {
      type: fmt === "csv" ? "text/csv;charset=utf-8" : "application/json;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = payload.filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  return (
    <div className="share-bar" role="toolbar" aria-label="Share and export">
      <button type="button" className="share-btn" onClick={copyLink}>
        {copied ? "✓ Copied" : "Copy share link"}
      </button>
      {onExport && (
        <>
          <button type="button" className="share-btn" onClick={() => download("csv")}>
            Export CSV
          </button>
          <button type="button" className="share-btn" onClick={() => download("json")}>
            Export JSON
          </button>
        </>
      )}
    </div>
  );
}
