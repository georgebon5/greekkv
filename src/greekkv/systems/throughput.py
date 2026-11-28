"""Throughput sweep harness (T27, OPTIONAL per issue #27).

Measures how many Greek-LLM requests per second a backend can sustain
at different concurrency levels. The headline question — "does
``int8-kivi`` serve 1.9× more users?" — is answered by the T28
capacity model, which only needs per-user KV bytes. Throughput is a
*separate* question: at a given concurrency, how many tokens/second
does the whole batch produce, and where does the backend's batching
scheduler fall off a cliff.

This module is backend-agnostic. The two concrete backends shipped
today are:

- :class:`MockBackend` — drives timings from the committed T23
  profile JSONL + a configurable contention curve. Runs anywhere,
  produces estimated numbers that are tagged as such in the output.
- :class:`VLLMBackend` — real vLLM serving. Not importable on CPU-only
  hosts; the constructor raises :class:`ModuleNotFoundError` with a
  pointer to the install extras.

The CLI (``experiments/throughput_sweep.py``) picks a backend and
writes one JSONL row per concurrency cell. Every row carries a
``source`` field (``measured`` or ``estimated``) so downstream
aggregation can enforce the same honesty contract as the rest of the
project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

Source = Literal["measured", "estimated"]


@dataclass(frozen=True)
class Request:
    """One synthetic request flowing through the harness."""

    prompt_tokens: int
    decode_tokens: int
    request_id: int


@dataclass(frozen=True)
class BackendResult:
    """What a single backend call reports back for one request."""

    ttft_ms: float
    decode_ms_per_token: float
    total_ms: float
    source: Source


@dataclass(frozen=True)
class SweepCell:
    """One ``(scheme, concurrency)`` point in the throughput sweep."""

    scheme: str
    concurrency: int
    n_ctx: int
    requests: int
    avg_ttft_ms: float
    avg_decode_ms_per_token: float
    throughput_tokens_per_s: float
    wall_time_s: float
    source: Source
    extras: dict[str, float | int | str] = field(default_factory=dict)


class Backend(Protocol):
    """Minimal contract a throughput backend has to satisfy."""

    name: str

    def serve(self, request: Request, scheme: str, concurrency: int) -> BackendResult:
        """Return the per-request timings for ``request`` at ``concurrency``.

        A real backend runs the request end-to-end. A mock backend
        synthesises timings from measured T23 numbers plus a contention
        curve. Either way, the return value has to carry a ``source``
        tag so the caller can propagate it into the output JSONL.
        """
        ...
