import greekkv


def test_package_imports():
    # __version__ is populated from package metadata when installed, "unknown" otherwise.
    assert isinstance(greekkv.__version__, str) and greekkv.__version__
