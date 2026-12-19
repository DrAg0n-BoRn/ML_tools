"""Shared atomic publication of files written by package components."""

from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional
from collections.abc import Generator

from .._core import get_logger


_LOGGER = get_logger("Atomic Output")


@contextmanager
def atomic_output(path: str | Path, *, overwrite: bool = False,
                  suffix: Optional[str] = None) -> Generator[Path, None, None]:
    """
    Publishes an output file only after its writer finishes successfully.

    Args:
        path (str | Path): Destination file. The temporary file is created beside it.
        overwrite (bool): Whether to replace an existing destination atomically.
        suffix (str | None): Temporary filename extension. None preserves the
            destination extension. Checkpoints use '.tmp' to exclude incomplete
            writes from searches for '.pth' files.

    Yields:
        Path: Temporary file for the caller to write and close before leaving the context.
    """
    target = Path(path).expanduser().resolve(strict=False)
    if target.exists() and not overwrite:
        _LOGGER.error(f"Output already exists: {target}")
        raise FileExistsError()
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, prefix=".dragon_",
                            suffix=target.suffix if suffix is None else suffix,
                            delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, target)
        else:
            # Publish without overwriting a file created concurrently.
            os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
