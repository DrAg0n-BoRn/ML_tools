import polars as pl
from typing import ClassVar, Optional

from .._core import get_logger


_LOGGER = get_logger("ETL Transformer")


__all__ = [
    "DateFeatureExtractor",
]


class DateFeatureExtractor:
    """
    A one-to-many transformer that extracts multiple numerical features from a date or datetime column.

    It can handle columns that are already in a Polars Date/Datetime format,
    or it can parse string columns if a format is provided.
    """

    ALLOWED_FEATURES: ClassVar[set[str]] = {
        'year', 'month', 'day', 'hour', 'minute', 'second', 'millisecond',
        'microsecond', 'nanosecond', 'ordinal_day', 'weekday', 'week', 'timestamp'
    }

    def __init__(
        self,
        features: list[str],
        format: Optional[str] = None,
    ):
        """
        Args:
            features (List[str]):
                A list of the date/time features to extract. Supported features are:
                'year', 'month', 'day', 'hour', 'minute', 'second', 'millisecond',
                'microsecond', 'nanosecond', 'ordinal_day' (day of year),
                'weekday' (Mon=1, Sun=7), 'week' (week of year), 'timestamp'.
            format (str | None):
                The format code used to parse string dates (e.g., "%Y-%m-%d %H:%M:%S").
                Use if the input column is not a Date or Datetime type.
        """
        # --- Validation ---
        if not isinstance(features, list) or not features:
            _LOGGER.error("'features' must be a non-empty list of strings.")
            raise ValueError()

        for feature in features:
            if feature not in self.ALLOWED_FEATURES:
                _LOGGER.error(f"Feature '{feature}' is not supported. Allowed features are: {self.ALLOWED_FEATURES}")
                raise ValueError()

        self.features = features
        self.format = format

    def __call__(self, column: pl.Series) -> pl.DataFrame:
        """
        Applies the feature extraction logic to the input column.

        Args:
            column (pl.Series): The input Polars Series of dates.

        Returns:
            pl.DataFrame: A DataFrame with columns for each extracted feature.
        """
        column_base_name = column.name

        # Start with a lazy expression
        col_expr = pl.col(column_base_name)

        # Add explicit String cast before to_datetime to avoid failures on non-string inputs
        if self.format is not None:
            col_expr = col_expr.cast(pl.String, strict=False).str.to_datetime(format=self.format, strict=False)

        output_expressions = []
        for feature in self.features:
            # Build the expression based on the feature name
            if feature == 'timestamp':
                expr = col_expr.dt.timestamp(time_unit="ms")
            else:
                # getattr is a clean way to call methods like .dt.year(), .dt.month(), etc.
                expr = getattr(col_expr.dt, feature)()

            # Alias with a generic name for the processor to handle
            output_expressions.append(expr.alias(f"{column_base_name}_{feature}"))

        # Execute expressions inside a DataFrame context
        return column.to_frame().select(output_expressions)
