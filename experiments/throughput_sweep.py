"""T27 — Throughput sweep CLI.

Walks concurrency across the measured cache schemes and writes one
JSONL row per cell. Default backend is ``mock`` (driven by the
committed T23 profile JSONL) so the script runs anywhere; the
``vllm`` backend is scaffolded but requires a CUDA host and is wired
up during the M4 Kaggle T4 re-run.

Reproduce (mock backend)
------------------------
::

    python experiments/throughput_sweep.py \\
        --model Qwen/Qwen2.5-0.5B \\
        --schemes int8-kivi int4-kivi fp16 \\
        --n-ctx 256 \\
        --concurrencies 1 4 16 64 \\
        --requests-per-cell 8 \\
        --out results/throughput/qwen2_5_0_5b_mock.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from greekkv.systems.throughput import SweepCell, run_sweep
from greekkv.systems.throughput_backends import MockBackend, VLLMBackend


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--schemes", nargs="+", required=True)
    ap.add_argument("--n-ctx", type=int, required=True)
    ap.add_argument("--concurrencies", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--requests-per-cell", type=int, default=8)
    ap.add_argument(
        "--backend",
        choices=["mock", "vllm"],
        default="mock",
        help="mock uses the committed T23 profile JSONL; vllm needs a CUDA host.",
    )
    ap.add_argument(
        "--profile-jsonl",
        type=Path,
        default=Path("results/profile/qwen2_5_0_5b.jsonl"),
        help="Override path for T23 profile JSONL (mock backend only).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("results/throughput/qwen2_5_0_5b_mock.jsonl"),
    )
    ap.add_argument(
        "--contention-alpha",
        type=float,
        default=0.08,
        help="MockBackend contention slope. Decode cost × (1 + alpha × (concurrency−1)).",
    )
    return ap.parse_args(argv)


def _build_backend(args: argparse.Namespace):
    if args.backend == "mock":
        return MockBackend(
            model=args.model,
            profile_jsonl=args.profile_jsonl,
            contention_alpha=args.contention_alpha,
        )
    return VLLMBackend(model=args.model)


def _write_jsonl(cells: list[SweepCell], out: Path, model: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for cell in cells:
            row = {"model": model, **asdict(cell)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    backend = _build_backend(args)

    all_cells: list[SweepCell] = []
    for scheme in args.schemes:
        try:
            cells = run_sweep(
                backend=backend,
                scheme=scheme,
                n_ctx=args.n_ctx,
                concurrencies=args.concurrencies,
                decode_tokens=args.decode_tokens,
                requests_per_cell=args.requests_per_cell,
            )
        except KeyError as e:  # noqa: PERF203
            print(f"SKIP scheme={scheme}: {e}", file=sys.stderr)
            continue
        all_cells.extend(cells)
        for c in cells:
            print(
                f"{scheme:16s} conc={c.concurrency:4d}  "
                f"decode={c.avg_decode_ms_per_token:6.2f} ms  "
                f"tput={c.throughput_tokens_per_s:9,.1f} tok/s  "
                f"src={c.source}"
            )

    _write_jsonl(all_cells, args.out, args.model)
    print(f"\nWrote {len(all_cells)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
