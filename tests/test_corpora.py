from pathlib import Path
from unittest.mock import patch

import pytest

from greekkv.tokenization import (
    ParallelPair,
    load_el_wikipedia_sample,
    load_flores_pair,
)

FIX = Path(__file__).parent / "fixtures" / "corpora"
FLORES = FIX / "flores_mini.jsonl"
WIKI = FIX / "el_wiki_mini.jsonl"


# ---------------------------------------------------------------------------
# FLORES
# ---------------------------------------------------------------------------


def test_flores_local_shape():
    pairs = load_flores_pair(local_path=FLORES)
    assert len(pairs) == 5
    assert all(isinstance(p, ParallelPair) for p in pairs)
    assert all(p.src and p.tgt for p in pairs)


def test_flores_greek_text_decodes_correctly():
    pairs = load_flores_pair(local_path=FLORES)
    # "Η" (capital eta) is U+0397 — must survive round-trip without mojibake.
    assert pairs[1].tgt.startswith("Η Αθήνα")
    # Every target string must contain at least one Greek letter.
    greek_ranges = [(0x0370, 0x03FF), (0x1F00, 0x1FFF)]
    for p in pairs:
        assert any(any(lo <= ord(c) <= hi for lo, hi in greek_ranges) for c in p.tgt), (
            f"no Greek letter in: {p.tgt!r}"
        )


def test_flores_limit_is_deterministic():
    full = load_flores_pair(local_path=FLORES)
    first3 = load_flores_pair(local_path=FLORES, limit=3)
    assert first3 == full[:3]


# ---------------------------------------------------------------------------
# Greek Wikipedia
# ---------------------------------------------------------------------------


def test_wiki_sample_shape_and_type():
    texts = load_el_wikipedia_sample(5, seed=0, local_path=WIKI)
    assert len(texts) == 5
    assert all(isinstance(t, str) and t for t in texts)


def test_wiki_sample_is_deterministic_given_seed():
    a = load_el_wikipedia_sample(5, seed=123, local_path=WIKI)
    b = load_el_wikipedia_sample(5, seed=123, local_path=WIKI)
    assert a == b


def test_wiki_different_seeds_give_different_samples():
    a = load_el_wikipedia_sample(5, seed=1, local_path=WIKI)
    b = load_el_wikipedia_sample(5, seed=2, local_path=WIKI)
    # 12 items, picking 5 → astronomically unlikely to match under different seeds
    assert a != b


def test_wiki_rejects_nonpositive_n():
    with pytest.raises(ValueError):
        load_el_wikipedia_sample(0, local_path=WIKI)


def test_wiki_raises_when_pool_too_small():
    with pytest.raises(RuntimeError):
        load_el_wikipedia_sample(100, local_path=WIKI)  # fixture has 12


# ---------------------------------------------------------------------------
# _column helper (pure function — no HF hub needed)
# ---------------------------------------------------------------------------


def test_column_returns_list_for_first_matching_candidate():
    from greekkv.tokenization.corpora import _column  # noqa: PLC0415

    class _FakeDS:
        column_names = ["sentence", "lang"]
        sentence = ["α", "β", "γ"]

        def __getitem__(self, key):
            return getattr(self, key)

    result = _column(_FakeDS(), ("text", "sentence"))
    assert result == ["α", "β", "γ"]


def test_column_raises_key_error_when_no_candidate_matches():
    from greekkv.tokenization.corpora import _column  # noqa: PLC0415

    class _FakeDS:
        column_names = ["other"]

        def __getitem__(self, key):
            return []

    with pytest.raises(KeyError, match="None of"):
        _column(_FakeDS(), ("text", "sentence"))


# ---------------------------------------------------------------------------
# Hub-loading paths — mocked to avoid network calls
# ---------------------------------------------------------------------------


def test_load_flores_from_hub_with_mocked_datasets(tmp_path):
    class _FakeDS:
        column_names = ["sentence"]

        def __getitem__(self, key):
            return ["text α 1", "text β 2", "text γ 3"]

    with patch("datasets.load_dataset", return_value=_FakeDS()):
        pairs = load_flores_pair(cache_dir=str(tmp_path))

    assert len(pairs) == 3
    assert all(isinstance(p, ParallelPair) for p in pairs)
    assert pairs[0].src == "text α 1"


def test_load_flores_from_hub_misaligned_raises(tmp_path):
    _calls = [0]

    class _SrcDS:
        column_names = ["sentence"]

        def __getitem__(self, k):
            return ["a", "b", "c"]

    class _TgtDS:
        column_names = ["sentence"]

        def __getitem__(self, k):
            return ["x", "y"]

    def _side(*a, **kw):
        _calls[0] += 1
        return _SrcDS() if _calls[0] == 1 else _TgtDS()

    with (
        patch("datasets.load_dataset", side_effect=_side),
        pytest.raises(RuntimeError, match="misaligned"),
    ):
        load_flores_pair(cache_dir=str(tmp_path))


def test_load_el_wikipedia_from_hub_with_mocked_datasets(tmp_path):
    fake_rows = [{"text": f"article {i}"} for i in range(50)]
    with patch("datasets.load_dataset", return_value=fake_rows):
        texts = load_el_wikipedia_sample(5, seed=42, cache_dir=str(tmp_path))

    assert len(texts) == 5
    assert all(isinstance(t, str) for t in texts)


def test_load_el_wikipedia_from_hub_breaks_when_pool_exceeded(tmp_path):
    # 110 rows > n_pool=100 (max(1*10, 100)) — exercises the early-exit `break`
    fake_rows = [{"text": f"article {i}"} for i in range(110)]
    with patch("datasets.load_dataset", return_value=fake_rows):
        texts = load_el_wikipedia_sample(1, seed=0, cache_dir=str(tmp_path))

    assert len(texts) == 1
