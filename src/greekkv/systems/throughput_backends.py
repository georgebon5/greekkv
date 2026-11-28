"""Concrete throughput backends (T27.2 / T27.3).

Two implementations:

- :class:`MockBackend` — reads the committed T23 profile JSONL and
  turns its single-request measurements into a batch-of-``N``
  estimate with a configurable contention curve. Runs anywhere.
  Everything it produces is tagged ``source="estimated"``.

- :class:`VLLMBackend` — real vLLM-based serving. Does not import
  vllm at module load; the constructor fails loudly if vllm is not
  installed, with a pointer to the install extras. Timings it
  produces are tagged ``source="measured"``.

The two backends share a tiny contention model: at concurrency ``k``,
the per-token decode cost is multiplied by ``1 + alpha * (k - 1)``
where ``alpha`` defaults to 0.08. That default is a conservative pick
based on published vLLM scaling curves on T4; a real T4 re-run will
either confirm it or fit a better alpha and the committed default
should change in lock-step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from greekkv.systems.throughput import BackendResult, Request, Source

DEFAULT_PROFILE_JSONL = Path("results/profile/qwen2_5_0_5b.jsonl")
DEFAULT_CONTENTION_ALPHA = 0.08


@dataclass
class MockBackend:
    """Timing model driven by the committed T23 profile JSONL.

    Lookups are exact match on ``(model, scheme, n_ctx)``. A missing
    cell is not interpolated; it raises :class:`KeyError` so the
    caller can either widen the sweep or add the measurement.
    """

    model: str
    profile_jsonl: Path = field(default_factory=lambda: DEFAULT_PROFILE_JSONL)
    contention_alpha: float = DEFAULT_CONTENTION_ALPHA
    name: str = "mock"

    def __post_init__(self) -> None:
        self._index: dict[tuple[str, int], dict[str, float]] = {}
        if not self.profile_jsonl.exists():
            raise FileNotFoundError(
                f"MockBackend needs {self.profile_jsonl} (T23 profile JSONL). "
                "Run `python experiments/systems_profile.py` or point --profile-jsonl elsewhere."
            )
        for row in self._iter_jsonl(self.profile_jsonl):
            if row["model"] != self.model:
                continue
            m = row["metrics"]
            n_ctx = int(m["n_ctx"])
            self._index[(row["scheme"], n_ctx)] = {
                "decode_ms_per_token": float(m["decode_ms_per_token"]),
                "prefill_wall_s": float(m.get("prefill_wall_s", 0.0)),
            }

    @staticmethod
    def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if raw:
                    out.append(json.loads(raw))
        return out

    def serve(self, request: Request, scheme: str, concurrency: int) -> BackendResult:
        key = (scheme, request.prompt_tokens)
        if key not in self._index:
            raise KeyError(
                f"MockBackend has no measured cell for scheme={scheme!r} "
                f"n_ctx={request.prompt_tokens}. Known cells: {sorted(self._index)}."
            )
        base = self._index[key]
        # Contention: decode cost scales with batch above 1.
        slow = 1.0 + self.contention_alpha * max(0, concurrency - 1)
        decode_ms_per_tok = base["decode_ms_per_token"] * slow
        ttft_ms = base["prefill_wall_s"] * 1000.0
        total_ms = ttft_ms + decode_ms_per_tok * request.decode_tokens
        return BackendResult(
            ttft_ms=ttft_ms,
            decode_ms_per_token=decode_ms_per_tok,
            total_ms=total_ms,
            source="estimated",
        )

    def tag(self) -> Source:  # noqa: D401
        """Expose the source tag this backend produces."""
        return "estimated"


@dataclass
class VLLMBackend:
    """Real vLLM-backed timing. Raises on CPU-only hosts.

    This class intentionally does not import vllm at module scope so
    the rest of the systems package stays usable without the
    heavy-weight dependency. The constructor fails fast with a clear
    install message if vllm is not available.
    """

    model: str
    name: str = "vllm"

    def __post_init__(self) -> None:
        try:
            import vllm  # noqa: F401, PLC0415
        except ImportError as e:  # pragma: no cover
            raise ModuleNotFoundError(
                "VLLMBackend requires `vllm`. Install the serving extras: "
                "`pip install 'greekkv[serving]'` or `pip install vllm`. "
                "Note vllm only runs on CUDA hosts."
            ) from e
        raise NotImplementedError(
            "VLLMBackend end-to-end wiring is scaffolded only. The real "
            "implementation lands with the M4 Kaggle T4 re-run — see "
            "docs/throughput.md for the exact contract it must satisfy."
        )

    def serve(
        self, request: Request, scheme: str, concurrency: int
    ) -> BackendResult:  # pragma: no cover
        raise NotImplementedError

    def tag(self) -> Source:  # pragma: no cover
        return "measured"
