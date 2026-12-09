"""Non-parametric bootstrap confidence intervals.

Two fast paths are provided:

- :func:`ppl_ci` — 95% CI for perplexity from per-token NLL values.
  Uses a vectorised NumPy path when NumPy is available (1–2 ms for 6k tokens,
  1000 resamples), falling back to pure-Python otherwise.
- :func:`mean_ci` — CI for any mean (e.g. top-1 agreement per chunk).
- :func:`bootstrap_ci` — generic CI for any ``statistic: list → float``.

All functions are deterministic given ``seed`` and return a frozen
:class:`BootstrapCI` dataclass.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class BootstrapCI:
    """Bootstrap confidence interval for a scalar statistic."""

    mean: float
    lower: float
    upper: float
    n_resamples: int
    alpha: float

    @property
    def half_width(self) -> float:
        return (self.upper - self.lower) / 2

    def __str__(self) -> str:
        pct = int(round((1 - self.alpha) * 100))
        return f"{self.mean:.4f} [{self.lower:.4f}, {self.upper:.4f}] ({pct}% CI)"


def bootstrap_ci(
    values: list[float],
    statistic: Callable[[list[float]], float],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapCI:
    """Percentile bootstrap CI for ``statistic`` applied to ``values``.

    Parameters
    ----------
    values
        Observed sample.  Must be non-empty.
    statistic
        ``list[float] → float``.  Applied to the full sample for the
        point estimate and to each resample for the CI.
    n_resamples
        Number of bootstrap draws (default 1000; use ≥5000 for publication).
    alpha
        Two-sided significance level, e.g. 0.05 → 95% CI.
    seed
        RNG seed for reproducibility.
    """
    if not values:
        raise ValueError("bootstrap_ci: sample must be non-empty")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")

    n = len(values)
    point = statistic(values)

    rng = random.Random(seed)
    boot: list[float] = []
    for _ in range(n_resamples):
        sample = [rng.choice(values) for _ in range(n)]
        boot.append(statistic(sample))

    boot.sort()
    lo = max(0, int(alpha / 2 * n_resamples))
    hi = min(len(boot) - 1, int((1 - alpha / 2) * n_resamples))

    return BootstrapCI(
        mean=point,
        lower=boot[lo],
        upper=boot[hi],
        n_resamples=n_resamples,
        alpha=alpha,
    )


def ppl_ci(
    nll_tokens: list[float],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapCI:
    """Bootstrap CI for perplexity from per-token NLL values.

    Uses a NumPy vectorised path when available; falls back to pure Python.
    """
    if not nll_tokens:
        raise ValueError("ppl_ci: nll_tokens must be non-empty")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")

    try:
        import numpy as np  # type: ignore[import-not-found]

        arr = np.asarray(nll_tokens, dtype=np.float64)
        n = len(arr)
        rng_ = np.random.default_rng(seed)
        idx = rng_.integers(0, n, size=(n_resamples, n))
        boot_ppl = np.exp(arr[idx].mean(axis=1))
        boot_ppl.sort()
        lo = max(0, int(alpha / 2 * n_resamples))
        hi = min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))
        return BootstrapCI(
            mean=float(np.exp(arr.mean())),
            lower=float(boot_ppl[lo]),
            upper=float(boot_ppl[hi]),
            n_resamples=n_resamples,
            alpha=alpha,
        )
    except ImportError:
        return bootstrap_ci(
            nll_tokens,
            lambda s: math.exp(sum(s) / len(s)),
            n_resamples=n_resamples,
            alpha=alpha,
            seed=seed,
        )


def mean_ci(
    values: list[float],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapCI:
    """Bootstrap CI for the arithmetic mean (e.g. per-chunk top-1 agreement)."""
    return bootstrap_ci(
        values,
        lambda s: sum(s) / len(s),
        n_resamples=n_resamples,
        alpha=alpha,
        seed=seed,
    )
