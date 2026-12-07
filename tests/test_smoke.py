from unittest.mock import patch

import greekkv


def test_package_imports():
    # __version__ is populated from package metadata when installed, "unknown" otherwise.
    assert isinstance(greekkv.__version__, str) and greekkv.__version__


def test_version_falls_back_to_unknown_when_metadata_unavailable():
    # Simulate the except-branch in greekkv/__init__.py by re-executing the
    # version-lookup with a patched _pkg_version that raises PackageNotFoundError.
    from importlib.metadata import PackageNotFoundError  # noqa: PLC0415

    with patch("importlib.metadata.version", side_effect=PackageNotFoundError("greekkv")):
        import importlib  # noqa: PLC0415

        import greekkv as _gk  # noqa: PLC0415

        importlib.reload(_gk)
        assert _gk.__version__ == "unknown"
    # Reload once more to restore the real version for subsequent tests.
    importlib.reload(_gk)
