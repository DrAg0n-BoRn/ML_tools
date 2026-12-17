import csv
from pathlib import Path

import pandas as pd

from .._core import get_logger


_LOGGER = get_logger("Optimization CSV")


def _append_results(df: pd.DataFrame, csv_path: Path) -> None:
    """Align each batch with the original header before opening the file for append."""
    header = None
    if csv_path.exists() and csv_path.stat().st_size:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), None)

    columns = list(df.columns)
    if len(columns) != len(set(columns)) or (header is not None and
            (len(header) != len(columns) or set(header) != set(columns))):
        message = f"Cannot append to '{csv_path}'. Existing columns: {header}. Received: {columns}."
        _LOGGER.error(message)
        raise ValueError(message)

    if header is not None:
        df = df.loc[:, header]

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
