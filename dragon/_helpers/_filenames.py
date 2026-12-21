from pathlib import Path

from .._core import get_logger
from ..keys._keys import PyTorchCheckpointKeys


_LOGGER = get_logger("Filename Validation")


def _resolve_finalizedfile(filepath: str | Path) -> Path:
    """Select the only prefixed file in a directory. The caller validates its contents."""
    path = Path(filepath).expanduser()
    if not path.is_dir():
        return path

    prefix = PyTorchCheckpointKeys.FINALIZEDFILE_PREFIX
    candidates = [entry for entry in path.iterdir() if entry.name.startswith(prefix) and entry.is_file()]
    if not candidates:
        message = f"No file starting with '{prefix}' found in '{path}'. Supply the file path for a custom name."
        _LOGGER.error(message)
        raise FileNotFoundError(message)
    if len(candidates) > 1:
        message = (f"Found {len(candidates)} files starting with '{prefix}' in '{path}'. "
                   "Supply the exact FinalizedFile path.")
        _LOGGER.error(message)
        raise ValueError(message)
    return candidates[0]


def _validate_filename(filename: str, extension: str) -> None:
    """Check a filename without inspecting its parent directories or changing its spelling."""
    base_name = filename.removesuffix(extension) if isinstance(filename, str) else ""
    if not base_name.strip():
        message = f"Invalid filename '{filename}'. Provide a nonempty base name, e.g. 'results{extension}'."
        _LOGGER.error(message)
        raise ValueError(message)

    if "." in base_name:
        suggestion = base_name.replace(".", "_") + extension
        message = (f"Invalid filename '{filename}'. Dots are only allowed in the optional "
                   f"'{extension}' extension. Use '{suggestion}' instead.")
        _LOGGER.error(message)
        raise ValueError(message)
