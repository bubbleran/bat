import warnings


def _warn_moved(name: str) -> None:
    """Warn, at the importer's line, that the old path `name` moved to v1."""
    warnings.warn(
        f"{name} is deprecated and will be removed in the next release: "
        f"import bat.v1.{name.removeprefix('bat.')}, or use the new bat API.",
        FutureWarning,
        stacklevel=3,
        skip_file_prefixes=("<frozen importlib",),
    )
