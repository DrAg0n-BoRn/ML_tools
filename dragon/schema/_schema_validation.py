from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple, Optional

import pandas as pd

from .._core import get_logger

if TYPE_CHECKING:
    from ._feature_schema import FeatureSchema


_LOGGER = get_logger("Schema Validation")


def _column_names(names: object, field: str, required: bool = False) -> tuple[str, ...]:
    """Validate a feature group and detach its names from caller-owned lists."""
    if (not isinstance(names, (list, tuple))
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        message = f"'{field}' must be a list or tuple of unique, nonempty column names."
        _LOGGER.error(message)
        raise ValueError(message)
    if required and not names:
        message = f"'{field}' requires at least one column."
        _LOGGER.error(message)
        raise ValueError(message)
    return tuple(names)


class SchemaValidationResult(NamedTuple):
    """Column inspection results for a caller to evaluate before selecting data."""

    missing_cols: list[str]
    unexpected_cols: list[str]
    duplicate_cols: list[str]
    ordered_cols: list[str]
    order_matches: bool
    needs_reordering: bool


def _resolve_schema_columns(
    columns: Sequence[str],
    feature_names: Sequence[str],
    order: Literal["strict", "first", "any"],
    extra_cols: Optional[list[str]] = None
) -> SchemaValidationResult:
    """
    Inspects column names and resolves their order without modifying the input.
    The caller handles logging, exceptions and column selection.
    Malformed name sequences return an empty result with both flags set to False.

    Args:
        columns: Column names in their original order.
        feature_names: Required features in schema order.
        order: For N features, "strict" requires the first N columns to match
            the schema in order. "first" allows any permutation of those N
            features. "any" allows the features anywhere in the input.
        extra_cols: Additional required columns, such as targets, in the order
            they should follow the features in the result.

    Returns:
        SchemaValidationResult:
            missing_cols: Missing features and declared extras in declaration order.
            unexpected_cols: Undeclared columns in their original order.
            duplicate_cols: Names repeated in the input or declarations, including
                overlaps between features and declared extras. Each appears once.
            ordered_cols: Features followed by declared extras, including missing
                names. Check missing_cols and duplicate_cols before selecting data.
            order_matches: Whether the input satisfies the feature order rule.
            needs_reordering: Whether a complete, unambiguous input must be
                rearranged to obtain ordered_cols followed by unexpected_cols.
    """
    if (isinstance(columns, str) or isinstance(feature_names, str)
            or (extra_cols is not None and not isinstance(extra_cols, list))):
        return SchemaValidationResult([], [], [], [], False, False)

    actual = list(columns)
    features = list(feature_names)
    ordered = features + (extra_cols if extra_cols is not None else [])
    if not features or any(not isinstance(name, str) or not name for name in ordered):
        return SchemaValidationResult([], [], [], [], False, False)

    declared = Counter(ordered)
    available = Counter(actual)
    missing = [name for name in declared if name not in available]
    unexpected = [name for name in actual if name not in declared]

    # Counter union takes the greater count for each name across the two lists.
    duplicates = [name for name, count in (declared | available).items() if count > 1]

    leading = actual[:len(features)]
    if order == "strict":
        order_matches = leading == features
    elif order == "first":
        order_matches = Counter(leading) == Counter(features)
    else:
        order_matches = order == "any" and all(name in available for name in features)

    return SchemaValidationResult(
        missing_cols=missing,
        unexpected_cols=unexpected,
        duplicate_cols=duplicates,
        ordered_cols=ordered,
        order_matches=order_matches,
        needs_reordering=not missing and not duplicates and actual != ordered + unexpected
    )


def _reorganize_columns_to_schema(
    df: pd.DataFrame,
    schema: "FeatureSchema",
    order: Literal["strict", "first", "any"] = "any",
    extra_cols: Optional[list[str]] = None,
    drop_unexpected_cols: bool = False,
    verbose: int = 3
) -> pd.DataFrame:
    """Validate the input layout and select features followed by the declared extra columns."""
    result = _resolve_schema_columns(df.columns.to_list(), schema.feature_names, order, extra_cols)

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

    selected = result.ordered_cols
    if result.unexpected_cols:
        if drop_unexpected_cols:
            if verbose >= 1:
                _LOGGER.warning(f"Dropping unexpected columns: {result.unexpected_cols}")
        else:
            if verbose >= 1:
                _LOGGER.warning(f"Appending unexpected columns to the end: {result.unexpected_cols}")
            selected = selected + result.unexpected_cols

    return df[selected]
