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

import time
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


def run_sweep(
    backend: Backend,
    scheme: str,
    n_ctx: int,
    concurrencies: list[int],
    decode_tokens: int = 64,
    requests_per_cell: int = 32,
) -> list[SweepCell]:
    """Walk ``concurrencies`` and produce one :class:`SweepCell` per batch size.

    The wall-time estimate uses Little's law: in steady state,
    ``throughput = concurrency / avg_request_latency``. Each cell
    averages ``requests_per_cell`` back-to-back calls so a noisy
    backend does not dominate a single slow request.

    Parameters
    ----------
    backend
        Any object with a ``serve(request, scheme, concurrency)``
        method and a ``name`` attribute (see :class:`Backend`).
    scheme
        Cache scheme name — passed straight through to the backend.
    n_ctx
        Prompt length per request. Used both for the lookup key on
        :class:`MockBackend` and for the prefill portion of the
        latency.
    concurrencies
        Batch sizes to sweep. Must be strictly positive.
    decode_tokens
        Tokens generated per request. 64 matches the T23 default.
    requests_per_cell
        Number of requests to average per cell.
    """
    if not concurrencies:
        raise ValueError("concurrencies must be non-empty")
    if any(c <= 0 for c in concurrencies):
        raise ValueError(f"concurrencies must be positive, got {concurrencies}")
    if requests_per_cell <= 0:
        raise ValueError(f"requests_per_cell must be positive, got {requests_per_cell}")

    out: list[SweepCell] = []
    for conc in concurrencies:
        ttfts: list[float] = []
        decode_rates: list[float] = []
        totals: list[float] = []
        source_tag: Source = "estimated"
        t0 = time.perf_counter()
        for i in range(requests_per_cell):
            req = Request(prompt_tokens=n_ctx, decode_tokens=decode_tokens, request_id=i)
            res = backend.serve(req, scheme=scheme, concurrency=conc)
            ttfts.append(res.ttft_ms)
            decode_rates.append(res.decode_ms_per_token)
            totals.append(res.total_ms)
            source_tag = res.source
        wall_s = time.perf_counter() - t0

        avg_ttft = sum(ttfts) / len(ttfts)
        avg_decode = sum(decode_rates) / len(decode_rates)
        avg_total_ms = sum(totals) / len(totals)
        # Little's law: throughput = concurrency × tokens_per_req / avg_latency.
        # Uses request latency (prefill + all decode), in seconds.
        throughput = (
            0.0 if avg_total_ms <= 0 else conc * decode_tokens * 1000.0 / avg_total_ms
        )

        out.append(
            SweepCell(
                scheme=scheme,
                concurrency=conc,
                n_ctx=n_ctx,
                requests=requests_per_cell,
                avg_ttft_ms=avg_ttft,
                avg_decode_ms_per_token=avg_decode,
                throughput_tokens_per_s=throughput,
                wall_time_s=wall_s,
                source=source_tag,
                extras={"decode_tokens": decode_tokens, "backend": backend.name},
            )
        )
    return out
