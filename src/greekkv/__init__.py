try:
    from importlib.metadata import version as _pkg_version

    __version__: str = _pkg_version("greekkv")
except Exception:
    __version__ = "unknown"
