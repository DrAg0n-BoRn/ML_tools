from pathlib import Path

import pandas as pd

from .._core import get_logger
from .._helpers import _validate_csv


_LOGGER = get_logger("Optimization CSV")


def _append_results(df: pd.DataFrame, csv_path: Path, validate_header_only: bool = False) -> None:
    """
    Validate an existing CSV and align the batch with its column order before appending.

    Check every record by default. Set validate_header_only=True for subsequent
    repetitions after this run has validated or created the file. A new or empty
    file receives the batch header. Names must be nonblank and unique when
    written as CSV text.

    Raises:
        ValueError: If validation fails, column names are blank, repeated or contain
            NUL bytes, or the batch names differ from the existing header.
            These checks run before any bytes are written.
    """
    header = None
    if csv_path.exists() and csv_path.stat().st_size:
        result = _validate_csv(csv_path, header_only=validate_header_only)
        if result.error is not None:
            _LOGGER.error(result.error)
            raise ValueError(result.error)
        header = list(result.header)

    columns = ["" if pd.isna(name) else str(name) for name in df.columns]
    if not columns or any(not name.strip() or "\x00" in name for name in columns):
        message = f"Cannot append to '{csv_path}'. Column names must be nonblank and free of NUL bytes."
        _LOGGER.error(message)
        raise ValueError(message)

    if not df.columns.is_unique or len(columns) != len(set(columns)):
        message = f"Cannot append to '{csv_path}'. Duplicate column names in batch: {columns}."
        _LOGGER.error(message)
        raise ValueError(message)

    if header is not None and set(header) != set(columns):
        message = f"Cannot append to '{csv_path}'. Existing columns: {header}. Received: {columns}."
        _LOGGER.error(message)
        raise ValueError(message)

    if header is not None and header != columns:
        df = df.iloc[:, pd.Index(columns).get_indexer(pd.Index(header))]

    # Some tools omit the line ending on the last record.
    needs_newline = False
    if header is not None:
        with csv_path.open("rb") as stream:
            stream.seek(-1, 2)
            needs_newline = stream.read(1) not in (b"\r", b"\n")

    with csv_path.open("a", encoding="utf-8", newline="") as stream:
        if needs_newline:
            stream.write("\n")
        df.to_csv(stream, index=False, header=header is None)
