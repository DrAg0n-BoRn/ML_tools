from .._core import get_logger


_LOGGER = get_logger("Filename Validation")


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
