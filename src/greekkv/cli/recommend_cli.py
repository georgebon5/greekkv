"""``greekkv-recommend`` command-line entry point (T40).

Prescriptive planner — state requirements, get the cheapest
feasible ``(model, scheme, gpu)`` combination. Mirrors the
Recommend tab of the web planner.

Usage
-----
::

    greekkv-recommend \\
        --users 500 --n-ctx 1024 \\
        --max-ppl 6 --max-decode-ms 20 \\
        --json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from greekkv.cli.capacity_cli import _KNOWN_MODELS, _resolve_cfg  # noqa: PLC0415
from greekkv.economics import GPU_PRICES
from greekkv.memory import ALL_SCHEMES, SchemeSpec, load_measurements
from greekkv.recommend import (
    Candidate,
    RecommendationResult,
    Requirements,
    recommend,
)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    from greekkv import __version__  # noqa: PLC0415

    ap = argparse.ArgumentParser(
        prog="greekkv-recommend",
        description=(
            "Prescriptive planner: pick the cheapest (model, scheme, GPU) that "
            "satisfies your requirements."
        ),
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--users", type=int, required=True, help="Minimum concurrent users")
    ap.add_argument("--n-ctx", type=int, required=True, help="Context length per user")
    ap.add_argument(
        "--max-ppl", type=float, default=None, help="Maximum measured perplexity (optional)"
    )
    ap.add_argument(
        "--max-decode-ms",
        type=float,
        default=None,
        help="Maximum measured decode ms/token (optional)",
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=None,
        help=f"Candidate models (default: all). Known: {sorted(_KNOWN_MODELS)}",
    )
    ap.add_argument(
        "--gpus",
        nargs="+",
        default=None,
        help=f"Candidate GPU ids (default: all). Known: {sorted(GPU_PRICES)}",
    )
    ap.add_argument(
        "--schemes",
        nargs="+",
        default=None,
        help=f"Candidate schemes (default: all). Known: {sorted(ALL_SCHEMES)}",
    )
    ap.add_argument(
        "--model-config",
        nargs=2,
        action="append",
        metavar=("LABEL", "PATH_OR_URL"),
        default=None,
        help=(
            "Add a custom model to the search space. Takes two arguments: "
            "a human label and a path / URL / HF repo id pointing at a "
            "config.json. Repeat --model-config to add more. When set, the "
            "search space is restricted to these custom entries (the "
            "built-in registry is not mixed in)."
        ),
    )
    ap.add_argument("--gpu-count", type=int, default=1)
    ap.add_argument("--utilisation", type=float, default=0.70)
    ap.add_argument("--overhead-mb", type=float, default=650.0)
    ap.add_argument(
        "--perplexity-jsonl",
        type=Path,
        default=None,
        help="Override path for T17 perplexity JSONL",
    )
    ap.add_argument(
        "--profile-jsonl",
        type=Path,
        default=None,
        help="Override path for T23 profile JSONL",
    )
    ap.add_argument(
        "--top",
        type=int,
        default=5,
        help="Number of accepted rows to print (default: 5)",
    )
    ap.add_argument("--show-rejected", action="store_true", help="Also print the rejected list")
    ap.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON instead of a table"
    )
    return ap.parse_args(argv)


def _build_requirements(args: argparse.Namespace) -> Requirements:
    return Requirements(
        min_concurrent_users=args.users,
        n_ctx=args.n_ctx,
        model_candidates=tuple(args.models) if args.models else None,
        gpu_candidates=tuple(args.gpus) if args.gpus else None,
        scheme_candidates=tuple(args.schemes) if args.schemes else None,
        max_perplexity=args.max_ppl,
        max_decode_ms_per_token=args.max_decode_ms,
        gpu_count=args.gpu_count,
        utilisation=args.utilisation,
        overhead_bytes=int(round(args.overhead_mb * 1024 * 1024)),
    )


def _print_table(result: RecommendationResult, top: int, show_rejected: bool) -> None:
    req = result.requirements
    print(
        f"users≥{req.min_concurrent_users}  n_ctx={req.n_ctx}  "
        f"util={req.utilisation:.2f}  overhead={req.overhead_bytes / 1024 / 1024:.0f} MiB"
    )
    if req.max_perplexity is not None:
        print(f"  quality floor: max_ppl ≤ {req.max_perplexity}")
    if req.max_decode_ms_per_token is not None:
        print(f"  quality floor: max_decode_ms ≤ {req.max_decode_ms_per_token}")
    print()

    if not result.accepted:
        print("No feasible configuration at these constraints.")
    else:
        print(f"Top {min(top, len(result.accepted))} accepted (sorted by $/user/mo):")
        _print_rows(result.accepted[:top], show_reason=False)

    if show_rejected and result.rejected:
        print()
        print(f"Rejected ({len(result.rejected)}):")
        _print_rows(result.rejected[: top * 2], show_reason=True)


def _print_rows(rows: list[Candidate], show_reason: bool) -> None:
    headers = ["#", "model", "scheme", "gpu", "users", "$/user/mo", "gate"]
    if show_reason:
        headers.append("reason")
    body = []
    for i, c in enumerate(rows, 1):
        gate = c.quality_gate or "—"
        cost = (
            "∞" if c.usd_per_user_per_month == float("inf") else f"${c.usd_per_user_per_month:.3f}"
        )
        row = [str(i), c.model_id, c.scheme, c.gpu.id, f"{c.users:,}", cost, gate]
        if show_reason:
            row.append(c.rejected_by or "")
        body.append(row)
    widths = [max(len(c) for c in col) for col in zip(headers, *body, strict=False)]

    def _line(cells: list[str]) -> str:
        return "  ".join(f"{c:<{w}}" for c, w in zip(cells, widths, strict=False))

    print(_line(headers))
    print(_line(["-" * w for w in widths]))
    for r in body:
        print(_line(r))


def _candidate_to_dict(c: Candidate) -> dict:
    return {
        "model_id": c.model_id,
        "scheme": c.scheme,
        "gpu_id": c.gpu.id,
        "users": c.users,
        "monthly_cost_usd": c.monthly_cost_usd,
        "usd_per_user_per_month": (
            None if c.usd_per_user_per_month == float("inf") else c.usd_per_user_per_month
        ),
        "measurement": None if c.measurement is None else asdict(c.measurement),
        "accepted": c.accepted,
        "rejected_by": c.rejected_by,
        "quality_gate": c.quality_gate,
    }


def _print_json(result: RecommendationResult) -> None:
    req = result.requirements
    payload = {
        "requirements": {
            "min_concurrent_users": req.min_concurrent_users,
            "n_ctx": req.n_ctx,
            "max_perplexity": req.max_perplexity,
            "max_decode_ms_per_token": req.max_decode_ms_per_token,
            "gpu_count": req.gpu_count,
            "utilisation": req.utilisation,
            "overhead_bytes": req.overhead_bytes,
            "model_candidates": list(req.model_candidates) if req.model_candidates else None,
            "gpu_candidates": list(req.gpu_candidates) if req.gpu_candidates else None,
            "scheme_candidates": list(req.scheme_candidates) if req.scheme_candidates else None,
        },
        "accepted": [_candidate_to_dict(c) for c in result.accepted],
        "rejected": [_candidate_to_dict(c) for c in result.rejected],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    req = _build_requirements(args)

    # Resolve measurements so the quality gates have something to fire on.
    measurements_index = load_measurements(
        perplexity_jsonl=args.perplexity_jsonl,
        profile_jsonl=args.profile_jsonl,
    )
    measurements = list(measurements_index.values())

    # Build the model registry. By default, use the hand-reviewed
    # _KNOWN_MODELS. If the caller supplied --model-config entries,
    # restrict the search space to those — a reader asking "how does
    # my custom model rank?" wants an answer about that model, not a
    # mix with the registry.
    if args.model_config:
        from greekkv.hf_config_loader import HFConfigError, load_hf_config  # noqa: PLC0415

        registry: dict = {}
        for label, path_or_url in args.model_config:
            try:
                registry[label] = load_hf_config(path_or_url)
            except HFConfigError as e:
                raise SystemExit(f"could not load {label!r}: {e}") from e
        known_set = set(registry)
    else:
        registry = {model_id: _resolve_cfg(model_id) for model_id in _KNOWN_MODELS}
        known_set = set(_KNOWN_MODELS)

    try:
        result = recommend(req, measurements=measurements, model_registry=registry)
    except ValueError as e:
        raise SystemExit(str(e)) from e

    # Guard against users passing unknown filter ids — silently dropping
    # them is friendly, but tell the reader about it so they can fix a typo.
    _warn_unknown(req.model_candidates, known_set, "model")
    _warn_unknown(req.gpu_candidates, set(GPU_PRICES), "gpu")
    _warn_unknown(req.scheme_candidates, set(ALL_SCHEMES), "scheme")

    if args.json:
        _print_json(result)
    else:
        _print_table(result, args.top, args.show_rejected)
    return 0


def _warn_unknown(got: tuple[str, ...] | None, known: set[str], label: str) -> None:
    if got is None:
        return
    unknown = sorted(set(got) - known)
    if unknown:
        print(f"warning: ignored unknown {label} id(s): {unknown}", file=sys.stderr)


# Keep SchemeSpec importable from this module for future CLI tests even
# though we do not use it directly — it carries the knobs a reader
# might override once we expose --kivi-window.
_ = SchemeSpec  # noqa: F841


if __name__ == "__main__":
    sys.exit(main())
