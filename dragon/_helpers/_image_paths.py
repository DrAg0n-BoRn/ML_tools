from pathlib import Path

from .._core import get_logger


_LOGGER = get_logger("Image Paths")


def _check_unique_stems(paths: list[Path]) -> None:
    """Reject ambiguous output keys before processing any images."""
    seen = {}
    for path in paths:
        key = path.stem.casefold()
        if key in seen:
            message = f"Duplicate image stem for '{seen[key].name}' and '{path.name}'. Rename one file."
            _LOGGER.error(message)
            raise ValueError(message)
        seen[key] = path
