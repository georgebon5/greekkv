// React hook + helpers για το T39 sharing feature.
//
// Pattern: each view manages its own useState hooks (not a central
// store), and calls `writeHash(current)` on any change. That keeps
// the share codec at the edges — the views stay unchanged except for
// one effect per view.

import { useEffect } from "react";

import { encodeConfig, type SharedState } from "./shareState";

export function writeHash(current: Partial<SharedState>): void {
  if (typeof window === "undefined") return;
  const hash = encodeConfig(current);
  const base = `${window.location.pathname}${window.location.search}`;
  const url = hash ? `${base}#${hash}` : base;
  // replaceState avoids polluting the back button on every slider move.
  window.history.replaceState(null, "", url);
}

// Fire-and-forget effect: whenever any field in `current` changes,
// rewrite the URL hash. The effect's dependency is the serialized
// hash itself so React only runs it on a real change.
export function useHashSync(current: Partial<SharedState>): void {
  const hash = encodeConfig(current);
  useEffect(() => {
    if (typeof window === "undefined") return;
    const base = `${window.location.pathname}${window.location.search}`;
    const url = hash ? `${base}#${hash}` : base;
    window.history.replaceState(null, "", url);
  }, [hash]);
}

// Convenience: build the full share URL from the current config.
// Used by the "copy link" button to put a stable string on the clipboard.
export function currentShareUrl(current: Partial<SharedState>): string {
  if (typeof window === "undefined") {
    return encodeConfig(current);
  }
  const hash = encodeConfig(current);
  const base = `${window.location.origin}${window.location.pathname}`.replace(/\/+$/, "");
  return hash ? `${base}/#${hash}` : `${base}/`;
}
