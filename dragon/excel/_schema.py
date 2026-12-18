"""FeatureSchema validation for Excel dataframes."""

from __future__ import annotations
from pathlib import Path
from typing import Any, Literal, Optional

from ..schema import FeatureSchema
from ..schema._schema_validation import _resolve_schema_columns

from ._common import LOGGER as _LOGGER, output_kind, select_columns
from ._load import load_dataframe_excel
from ._types import Frame, Kind


def load_excel_with_schema(
    df_path: str | Path,
    schema: FeatureSchema,
    all_strings: bool = False,
    empty_as_nan: bool = True,
    kind: Kind = "pandas",
    order: Literal["strict", "first", "any"] = "strict",
    extra_cols: Optional[list[str]] = None,
    verbose: int = 3,
    **read_options: Any,
) -> tuple[Frame, str]:
    """
    Loads Excel data and returns features in schema order followed by extra_cols.

    Columns outside the schema are dropped unless explicitly listed in extra_cols.
    A requested source_sheet_column is automatically retained after those columns,
    or in its specified position if already listed in extra_cols.

    Args:
        df_path: Path to the Excel file.
        schema: Required features and their output order.
        all_strings: If True, read all columns as strings.
        empty_as_nan: If True, treat empty cells as NaN.
        kind: "pandas" or "polars" for the returned frame type.
        order: For N features, "strict" (default) requires the first N columns
            in schema order. "first" allows any permutation of those features
            in the first N columns. "any" allows features in any position.
            This check applies after the requested sheets are combined.
        extra_cols: Additional required columns to keep in the specified order.
        verbose: Warn about dropped columns at level 1 or higher and log sheet
            loading at level 2 or higher.
        **read_options: Options for load_dataframe_excel(), including sheet_name,
            schema_mode and source_sheet_column. Omit use_columns.

    Returns:
        tuple[Frame, str]: The selected columns and the file stem.

    Raises:
        ValueError: If use_columns is specified, required columns are missing,
            names are invalid or duplicated, or the feature order is incompatible.
    """
    if read_options.pop("use_columns", None) is not None:
        message = "Schema validation requires all columns. Omit use_columns."
        _LOGGER.error(message)
        raise ValueError(message)

    source = read_options.get("source_sheet_column")
    if source is not None:
        if extra_cols is None:
            extra_cols = [source]
        elif isinstance(extra_cols, list) and source not in extra_cols:
            extra_cols = extra_cols + [source]

    frame, name = load_dataframe_excel(
        df_path,
        kind="polars",
        all_strings=all_strings,
        empty_as_nan=empty_as_nan,
        verbose=verbose >= 2,
        **read_options
    )
    result = _resolve_schema_columns(frame.columns, schema.feature_names, order, extra_cols)

    if not result.ordered_cols:
        message = "The schema requires at least one feature. Feature and extra column names must be nonempty strings."
        _LOGGER.error(message)
        raise ValueError(message)

    if result.missing_cols:
        message = f"Schema Mismatch: Missing required columns: {result.missing_cols}"
        _LOGGER.error(message)
        raise ValueError(message)

    if result.duplicate_cols:
        message = f"Schema Mismatch: Duplicate column names: {result.duplicate_cols}"
        _LOGGER.error(message)
        raise ValueError(message)

    if not result.order_matches:
        features = list(schema.feature_names)
        if order == "strict":
            message = f"Expected the first {len(features)} columns in this order: {features}."
        elif order == "first":
            message = f"The first {len(features)} columns must contain all schema features: {features}."
        else:
            message = f"Invalid order '{order}'. Expected 'strict', 'first' or 'any'."
        _LOGGER.error(message)
        raise ValueError(message)

    if result.unexpected_cols and verbose >= 1:
        _LOGGER.warning(f"Dropping unexpected columns: {result.unexpected_cols}")

    return output_kind(select_columns(frame, result.ordered_cols), kind), name
