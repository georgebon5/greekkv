"""Tests for greekkv.stats.bootstrap.

Verifies correctness invariants:
- 95% CI contains the true mean for a symmetric distribution.
- Degenerate (constant) sample gives lower == upper == mean.
- Results are reproducible given a seed, and differ across seeds.
- Narrower alpha produces narrower CI.
- Edge-case validation (empty, bad n_resamples, bad alpha).
- ``ppl_ci`` and ``mean_ci`` produce valid CIs.
- ``BootstrapCI.half_width`` and ``__str__`` work correctly.
"""

from __future__ import annotations

import math

import pytest

from greekkv.stats import BootstrapCI, bootstrap_ci, mean_ci, ppl_ci

# ---------------------------------------------------------------------------
# bootstrap_ci — generic
# ---------------------------------------------------------------------------


def test_bootstrap_ci_shape():
    ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], lambda s: sum(s) / len(s))
    assert isinstance(ci, BootstrapCI)
    assert ci.lower <= ci.mean <= ci.upper
    assert ci.n_resamples == 1000
    assert ci.alpha == 0.05


def test_bootstrap_ci_constant_sample_is_degenerate():
    # Every resample of a constant sample has the same statistic.
    ci = bootstrap_ci([3.14] * 20, lambda s: sum(s) / len(s))
    assert ci.lower == pytest.approx(3.14)
    assert ci.upper == pytest.approx(3.14)
    assert ci.mean == pytest.approx(3.14)


def test_bootstrap_ci_stable_given_seed():
    data = [float(i) for i in range(1, 21)]
    a = bootstrap_ci(data, lambda s: sum(s) / len(s), seed=42)
    b = bootstrap_ci(data, lambda s: sum(s) / len(s), seed=42)
    assert a == b


def test_bootstrap_ci_different_seeds_differ():
    data = [float(i) for i in range(1, 21)]
    a = bootstrap_ci(data, lambda s: sum(s) / len(s), seed=1)
    b = bootstrap_ci(data, lambda s: sum(s) / len(s), seed=2)
    assert a.lower != b.lower or a.upper != b.upper


def test_bootstrap_ci_narrower_at_larger_alpha():
    data = [float(i) for i in range(1, 101)]
    ci90 = bootstrap_ci(data, lambda s: sum(s) / len(s), alpha=0.10, seed=0)
    ci95 = bootstrap_ci(data, lambda s: sum(s) / len(s), alpha=0.05, seed=0)
    assert ci90.half_width <= ci95.half_width


def test_bootstrap_ci_contains_true_mean_for_uniform():
    # Uniform[1, 100]: true mean = 50.5. With n=100 and 1000 resamples,
    # a 95% CI should almost certainly contain the truth.
    data = list(range(1, 101))
    data = [float(x) for x in data]
    ci = bootstrap_ci(data, lambda s: sum(s) / len(s), n_resamples=2000, seed=0)
    assert ci.lower <= 50.5 <= ci.upper


def test_bootstrap_ci_raises_on_empty():
    with pytest.raises(ValueError, match="non-empty"):
        bootstrap_ci([], lambda s: sum(s) / len(s))


def test_bootstrap_ci_raises_on_bad_n_resamples():
    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap_ci([1.0], lambda s: sum(s) / len(s), n_resamples=0)


def test_bootstrap_ci_raises_on_bad_alpha():
    with pytest.raises(ValueError, match="alpha"):
        bootstrap_ci([1.0], lambda s: sum(s) / len(s), alpha=1.5)


# ---------------------------------------------------------------------------
# ppl_ci — perplexity from token NLLs
# ---------------------------------------------------------------------------


def test_ppl_ci_lower_le_mean_le_upper():
    nll = [0.5 + 0.1 * i for i in range(50)]
    ci = ppl_ci(nll, n_resamples=500, seed=0)
    assert ci.lower <= ci.mean <= ci.upper
    assert ci.mean == pytest.approx(math.exp(sum(nll) / len(nll)))


def test_ppl_ci_stable_given_seed():
    nll = [float(i % 5) * 0.3 + 1.0 for i in range(30)]
    a = ppl_ci(nll, seed=7)
    b = ppl_ci(nll, seed=7)
    assert a == b


def test_ppl_ci_raises_on_empty():
    with pytest.raises(ValueError, match="non-empty"):
        ppl_ci([])


def test_ppl_ci_raises_on_bad_alpha():
    with pytest.raises(ValueError, match="alpha"):
        ppl_ci([1.0], alpha=0.0)


# ---------------------------------------------------------------------------
# mean_ci — arithmetic mean
# ---------------------------------------------------------------------------


def test_mean_ci_contains_true_mean():
    # Deterministic data: mean = 5.5
    data = [float(x) for x in range(1, 11)]
    ci = mean_ci(data, n_resamples=2000, seed=0)
    assert ci.lower <= 5.5 <= ci.upper


def test_mean_ci_stable_given_seed():
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    a = mean_ci(data, seed=99)
    b = mean_ci(data, seed=99)
    assert a == b


# ---------------------------------------------------------------------------
# BootstrapCI helpers
# ---------------------------------------------------------------------------


def test_bootstrap_ci_half_width():
    ci = BootstrapCI(mean=5.0, lower=4.0, upper=6.0, n_resamples=1000, alpha=0.05)
    assert ci.half_width == pytest.approx(1.0)


def test_bootstrap_ci_str_contains_pct():
    ci = BootstrapCI(mean=3.14, lower=2.9, upper=3.4, n_resamples=1000, alpha=0.05)
    s = str(ci)
    assert "95" in s
    assert "3.14" in s
