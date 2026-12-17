import polars as pl
import re
from typing import Literal, Union, Optional

from .._core import get_logger


_LOGGER = get_logger("ETL Transformer")


__all__ = [
    "NumberExtractor",
    "MultiNumberExtractor",
    "TemperatureExtractor",
    "MultiTemperatureExtractor",
    "RatioCalculator",
    "TriRatioCalculator",
    "ValueBinner",
]


class NumberExtractor:
    """
    A configurable transformer that extracts a single number from a Polars string series using a regular expression.

    An instance can be used as a 'transform' callable within the `DragonProcessor` pipeline.
    """
    def __init__(
        self,
        regex_pattern: str = r"(-?\d+\.?\d*(?:[eE][+-]?\d+)?)",
        dtype: Literal["float", "int"] = "float",
        round_digits: Optional[int] = 2,
    ):
        """
        Args:
            regex_pattern (str):
                The regular expression used to find the number. This pattern MUST contain exactly one capturing group `(...)`.
                Defaults to handling positive/negative integers, floats, and scientific notation (e.g., -1.23e-4).
            dtype (str):
                The desired data type for the output column. Defaults to "float".
            round_digits (int | None):
                If the dtype is 'float', you can specify the number of decimal
                places to round the result to. This parameter is ignored if
                dtype is 'int'.
        """
        # --- Validation ---
        if not isinstance(regex_pattern, str):
            _LOGGER.error("regex_pattern must be a string.")
            raise TypeError()

        # Validate that the regex has exactly one capturing group
        try:
            if re.compile(regex_pattern).groups != 1:
                _LOGGER.error("regex_pattern must contain exactly one capturing group '(...)'")
                raise ValueError()
        except re.error as e:
            _LOGGER.error(f"Invalid regex pattern provided: {e}")
            raise ValueError()

        if dtype not in ["float", "int"]:
            _LOGGER.error("dtype must be either 'float' or 'int'.")
            raise ValueError()

        if round_digits is not None:
            if not isinstance(round_digits, int):
                _LOGGER.error("round_digits must be an integer.")
                raise TypeError()
            if dtype == "int":
                _LOGGER.warning(f"'round_digits' is specified but dtype is 'int'. Rounding will be ignored.")

        self.regex_pattern = regex_pattern
        self.dtype = dtype
        self.round_digits = round_digits
        self.polars_dtype = pl.Float64 if dtype == "float" else pl.Int64

    def __call__(self, column: pl.Series) -> pl.Series:
        """
        Executes the number extraction logic.

        Args:
            column (pl.Series): The input Polars Series to transform.

        Returns:
            pl.Series: A new Series containing the extracted numbers.
        """
        column_base_name = column.name

        # Ensure the input is safely treated as a string before applying text operations
        str_column = column.cast(pl.String)

        # Extract the first (and only) capturing group
        extracted = str_column.str.extract(self.regex_pattern, 1)

        # Cast to float first to safely parse decimals in strings, then to target dtype
        casted = extracted.cast(pl.Float64, strict=False).cast(self.polars_dtype, strict=False)

        # Apply rounding only if it's a float and round_digits is set
        if self.dtype == "float" and self.round_digits is not None:
            return casted.round(self.round_digits).alias(column_base_name)

        return casted.alias(column_base_name)


class MultiNumberExtractor:
    """
    Extracts multiple numbers from a single polars string column into several new columns.
    """
    def __init__(
        self,
        num_outputs: int,
        regex_pattern: str = r"(\d+\.?\d*(?:[eE][+-]?\d+)?)",
        dtype: Literal["float", "int"] = "float",
        fill_value: Optional[Union[int, float]] = None
    ):
        """
        This transformer is designed for one-to-many mappings, such as parsing coordinates (10, 25) into separate columns.

        Args:
            num_outputs (int):
                Number of numeric columns to create.
            regex_pattern (str):
                The regex pattern to find all numbers. Must contain one
                capturing group around the number part.
                Defaults to handling positive integers, floats, and scientific notation (e.g., 1.23e-4).
            dtype (str):
                The desired data type for the output columns. Defaults to "float".
            fill_value (int | float | None):
                A value to fill in if a number is not found at a given position (if positive match).
                - For example, if `num_outputs=2` and only one number is found in a string, the second output column will be filled with this value. If None, it will be filled with null.
        """
        # --- Validation ---
        if not isinstance(num_outputs, int) or num_outputs <= 0:
            _LOGGER.error("num_outputs must be a positive integer.")
            raise ValueError()

        if not isinstance(regex_pattern, str):
            _LOGGER.error("regex_pattern must be a string.")
            raise TypeError()

        # Validate that the regex has exactly one capturing group
        try:
            if re.compile(regex_pattern).groups != 1:
                _LOGGER.error("regex_pattern must contain exactly one capturing group '(...)'")
                raise ValueError()
        except re.error as e:
            _LOGGER.error(f"Invalid regex pattern provided: {e}")
            raise ValueError()

        # Validate dtype
        if dtype not in ["float", "int"]:
            _LOGGER.error("dtype must be either 'float' or 'int'.")
            raise ValueError()

        self.num_outputs = num_outputs
        self.regex_pattern = regex_pattern
        self.fill_value = fill_value
        self.polars_dtype = pl.Float64 if dtype == "float" else pl.Int64

    def __call__(self, column: pl.Series) -> pl.DataFrame:
        """
        Executes the multi-number extraction logic. Preserves nulls from the input column.
        """
        column_base_name = column.name

        # Build the string cast as a lazy expression
        col_expr = pl.col(column_base_name).cast(pl.String, strict=False)

        output_expressions = []
        for i in range(self.num_outputs):
            # Define the core extraction logic for the i-th number using expressions
            extraction_expr = (
                col_expr.str.extract_all(self.regex_pattern)
                .list.get(i, null_on_oob=True)
                # Two-step cast: safely handle string decimals first, then cast to target (Int or Float)
                .cast(pl.Float64, strict=False)
                .cast(self.polars_dtype, strict=False)
            )

            # Apply the fill value if provided
            if self.fill_value is not None:
                extraction_expr = extraction_expr.fill_null(self.fill_value)

            # Only apply the logic when the input is not null.
            final_expr = (
                pl.when(pl.col(column_base_name).is_not_null())
                .then(extraction_expr)
                .otherwise(pl.lit(None, dtype=self.polars_dtype))
                .alias(f"{column_base_name}_{i}") # Name the final output expression
            )

            output_expressions.append(final_expr)

        # Evaluate expressions within the DataFrame context
        return column.to_frame().select(output_expressions)


class TemperatureExtractor:
    """
    Extracts temperature values from a string column.

    This transformer assumes that the source temperature values are in Celsius.
    It can extract a single value using a specific regex or find all numbers in
    a string and calculate their average. It also supports converting the final
    Celsius value to Kelvin or Rankine.
    """
    def __init__(
        self,
        regex_pattern: str = r"(-?\d+\.?\d*(?:[eE][+-]?\d+)?)",
        average_mode: bool = False,
        convert: Optional[Literal["K", "R"]] = None,
    ):
        """
        Args:
            regex_pattern (str):
                The regex to find a single temperature. MUST contain exactly one
                capturing group `(...)`. This is ignored if `average_mode` is True.
                Defaults to matching positive floats/integers and scientific notation (e.g., -1.23e-4).
            average_mode (bool):
                If True, extracts all numbers from the string and returns their average.
                This overrides the `regex_pattern` with a generic number-finding regex.
            convert (str | None):
                If "K", converts the final Celsius value to Kelvin.
                If "R", converts the final Celsius value to Rankine.
                If None (default), the value remains in Celsius.
        """
        # --- Store configuration ---
        self.average_mode = average_mode
        self.convert = convert
        self.regex_pattern = regex_pattern

        # Generic pattern for average mode, defined once for efficiency.
        self._avg_mode_pattern = r"(-?\d+\.?\d*(?:[eE][+-]?\d+)?)"

        # --- Validation ---
        if not self.average_mode:
            try:
                if re.compile(self.regex_pattern).groups != 1:
                    _LOGGER.error("'regex_pattern' must contain exactly one capturing group '(...)' for single extraction mode.")
                    raise ValueError()
            except re.error as e:
                _LOGGER.error(f"Invalid regex pattern provided: {e}")
                raise ValueError()

        if self.convert is not None and self.convert not in ["K", "R"]:
            _LOGGER.error("'convert' must be either 'K' (Kelvin) or 'R' (Rankine).")
            raise ValueError()

    def __call__(self, column: pl.Series) -> pl.Series:
        """
        Applies the temperature extraction and conversion logic.

        Args:
            column (pl.Series): The input Polars Series with string data.

        Returns:
            pl.Series: A new Series containing the final temperature values as floats.
        """
        column_base_name = column.name

        # Use lazy expression to ensure the input is safely treated as a string
        col_expr = pl.col(column_base_name).cast(pl.String)

        # --- Step 1: Extract number(s) to get a Celsius value expression ---
        if self.average_mode:
            # Extract all numbers and compute their mean. Polars' list.mean()
            # handles the casting to float automatically.
            celsius_expr = (
                col_expr.str.extract_all(self._avg_mode_pattern)
                .list.eval(pl.element().cast(pl.Float64, strict=False))
                .list.mean()
            )
        else:
            # Extract a single number using the specified pattern.
            # Cast to Float64, with non-matches becoming null.
            celsius_expr = col_expr.str.extract(self.regex_pattern, 1).cast(pl.Float64, strict=False)

        # --- Step 2: Apply conversion if specified ---
        if self.convert == "K":
            # Celsius to Kelvin: C + 273.15
            final_expr = celsius_expr + 273.15
        elif self.convert == "R":
            # Celsius to Rankine: (C * 9/5) + 491.67
            final_expr = (celsius_expr * 1.8) + 491.67
        else:
            # No conversion needed
            final_expr = celsius_expr

        # --- Step 3: Round the result and return as a Series ---
        # Evaluate the lazy expression within a DataFrame context
        return column.to_frame().select(final_expr.round(2)).to_series().alias(column_base_name)


class MultiTemperatureExtractor:
    """
    Extracts multiple temperature values from a single string column into
    several new columns, assuming the source values are in Celsius.
    """
    def __init__(
        self,
        num_outputs: int,
        regex_pattern: str = r"(-?\d+\.?\d*(?:[eE][+-]?\d+)?)",
        convert: Optional[Literal["K", "R"]] = None,
        fill_value: Optional[Union[int, float]] = None
    ):
        """
        This one-to-many transformer is designed for cases where multiple readings
        are packed into one field, like "Min: 10C, Max: 25C".

        Args:
            num_outputs (int):
                The number of numeric columns to create.
            regex_pattern (str):
                The regex to find all numbers. Must contain exactly one capturing group around the number part.
                Defaults to handling integers, floats, and scientific notation (e.g., -1.23e-4).
            convert (str | None):
                If "K", converts the final Celsius values to Kelvin.
                If "R", converts the final Celsius values to Rankine.
                If None (default), the values remain in Celsius.
            fill_value (int | float | None):
                A value to use if a temperature is not found at a given position.
                For example, if `num_outputs=3` and only two temperatures are
                found, the third column will be filled with this value. If None,
                it will be filled with null.
        """
        # --- Validation ---
        if not isinstance(num_outputs, int) or num_outputs <= 0:
            _LOGGER.error("'num_outputs' must be a positive integer.")
            raise ValueError()

        try:
            if re.compile(regex_pattern).groups != 1:
                _LOGGER.error("'regex_pattern' must contain exactly one capturing group '(...)'.")
                raise ValueError()
        except re.error as e:
            _LOGGER.error(f"Invalid regex pattern provided: {e}")
            raise ValueError()

        if convert is not None and convert not in ["K", "R"]:
            _LOGGER.error("'convert' must be either 'K' (Kelvin) or 'R' (Rankine).")
            raise ValueError()

        # --- Store configuration ---
        self.num_outputs = num_outputs
        self.regex_pattern = regex_pattern
        self.convert = convert
        self.fill_value = fill_value

    def __call__(self, column: pl.Series) -> pl.DataFrame:
        """
        Applies the multi-temperature extraction and conversion logic.
        """
        column_base_name = column.name

        # Use lazy expression for the string cast before text operations
        col_expr = pl.col(column_base_name).cast(pl.String, strict=False)

        output_expressions = []
        for i in range(self.num_outputs):
            # --- Step 1: Extract the i-th number as a Celsius value ---
            celsius_expr = (
                col_expr.str.extract_all(self.regex_pattern)
                .list.get(i, null_on_oob=True)
                .cast(pl.Float64, strict=False)
            )

            # --- Step 2: Apply conversion if specified ---
            if self.convert == "K":
                # Celsius to Kelvin: C + 273.15
                converted_expr = celsius_expr + 273.15
            elif self.convert == "R":
                # Celsius to Rankine: (C * 9/5) + 491.67
                converted_expr = (celsius_expr * 1.8) + 491.67
            else:
                # No conversion needed
                converted_expr = celsius_expr

            # --- Step 3: Apply fill value and handle original nulls ---
            final_expr = converted_expr.round(2)
            if self.fill_value is not None:
                final_expr = final_expr.fill_null(self.fill_value)

            # Ensure that if the original row was null, all outputs are null
            # Use strictly typed nulls to prevent Polars from assigning a generic Null dtype
            final_expr = (
                pl.when(pl.col(column_base_name).is_not_null())
                .then(final_expr)
                .otherwise(pl.lit(None, dtype=pl.Float64))
                .alias(f"{column_base_name}_{i}") # Temporary name for DragonProcessor
            )

            output_expressions.append(final_expr)

        # Execute all expressions at once for performance within a DataFrame context
        return column.to_frame().select(output_expressions)


class RatioCalculator:
    """
    A transformer that parses a string ratio (e.g., "40:5" or "30/2") and
    computes the result of the division. Includes robust handling for
    zeros and single numbers.
    """
    def __init__(
        self,
        regex_pattern: str = r"(\d+\.?\d*)\s*[:：/]\s*(\d+\.?\d*)",
        handle_zeros: bool = False,
        handle_single_number: bool = False
    ):
        """
        Initializes the RatioCalculator.

        Args:
            regex_pattern (str):
                The regex pattern to extract the numerator and denominator.
                Must contain exactly two capturing groups `(numerator)(denominator)`.
                Defaults to matching positive floats/integers separated by ':', '：', or '/'.
            handle_zeros (bool):
                If True, returns a valid value if either the denominator or numerator is zero; returns zero if both are zero.
            handle_single_number (bool):
                If True, allows a single number to be treated as a ratio with an implicit denominator of 1. Else, single numbers will result in a null output.
        """
        # --- Robust Validation ---
        try:
            compiled_pattern = re.compile(regex_pattern)
            if compiled_pattern.groups != 2:
                _LOGGER.error("RatioCalculator regex_pattern must contain exactly two capturing groups '(...)'.")
                raise ValueError()
            if compiled_pattern.groupindex:
                _LOGGER.error("RatioCalculator must be initialized with unnamed capturing groups (e.g., '(\\d+)'), not named groups (e.g., '(?P<name>\\d+)').")
                raise ValueError()
        except re.error as e:
            _LOGGER.error(f"Invalid regex pattern provided: {e}")
            raise ValueError()

        self.regex_pattern = regex_pattern
        self.handle_zeros = handle_zeros
        self.handle_single_number = handle_single_number

    def __call__(self, column: pl.Series) -> pl.Series:
        """
        Applies the ratio calculation logic to the input column. Uses .str.extract() for maximum stability and includes optional handling for zeros and single numbers.
        """
        column_base_name = column.name

        # Use lazy expression to ensure the input is safely treated as a string
        col_expr = pl.col(column_base_name).cast(pl.String)

        # Extract numerator (group 1) and denominator (group 2) separately as lazy expressions.
        numerator_expr = col_expr.str.extract(self.regex_pattern, 1).cast(pl.Float64, strict=False)
        denominator_expr = col_expr.str.extract(self.regex_pattern, 2).cast(pl.Float64, strict=False)

        # --- Logic for Requirement A: Special zero handling ---
        if self.handle_zeros:
            ratio_expr = (
                pl.when(numerator_expr.is_not_null() & denominator_expr.is_not_null())
                .then(
                    pl.when((numerator_expr == 0) & (denominator_expr == 0)).then(pl.lit(0.0))
                    .when((numerator_expr != 0) & (denominator_expr == 0)).then(numerator_expr)
                    .when((numerator_expr == 0) & (denominator_expr != 0)).then(denominator_expr)
                    .otherwise(numerator_expr / denominator_expr)  # Default: both are non-zero
                )
            )
        else:
            # Original logic
            ratio_expr = pl.when(denominator_expr != 0).then(
                numerator_expr / denominator_expr
            ).otherwise(
                pl.lit(None, dtype=pl.Float64) # Strictly typed null
            )

        # --- Logic for Requirement B: Handle single numbers as a fallback ---
        if self.handle_single_number:
            # Regex to match a string that is ONLY a valid float/int
            single_number_regex = r"^\d+\.?\d*$"
            single_number_expr = (
                pl.when(col_expr.str.contains(single_number_regex))
                .then(col_expr.cast(pl.Float64, strict=False))
                .otherwise(pl.lit(None, dtype=pl.Float64))
            )
            # If ratio_expr is null, try to fill it with single_number_expr
            final_expr = ratio_expr.fill_null(single_number_expr)
        else:
            final_expr = ratio_expr

        # Evaluate the lazy expression within a DataFrame context and return as Series
        return column.to_frame().select(final_expr.round(4)).to_series().alias(column_base_name)


class TriRatioCalculator:
    """
    A transformer that handles three-part ("A:B:C") ratios, enforcing a strict output structure.

    - Three-part ratios produce A/B and A/C.
    - Two-part ratios are assumed to be A/C and produce None for A/B.
    - Single values produce None for both outputs.
    """
    def __init__(self, handle_zeros: bool = False):
        """
        Initializes the TriRatioCalculator.

        Args:
            handle_zeros (bool): If True, returns a valid value if either the denominator or numerator is zero; returns zero if both are zero.
        """
        self.handle_zeros = handle_zeros

    def _calculate_ratio(self, num: pl.Expr, den: pl.Expr) -> pl.Expr:
        """Helper to contain the core division logic."""
        if self.handle_zeros:
            # Special handling for zeros
            expr = (
                pl.when((num == 0) & (den == 0)).then(pl.lit(0.0))
                .when((num != 0) & (den == 0)).then(num) # Return numerator
                .when((num == 0) & (den != 0)).then(den) # Return denominator
                .otherwise(num / den)
            )
        else:
            # Default behavior: return null if denominator is 0
            expr = pl.when(den != 0).then(num / den).otherwise(pl.lit(None, dtype=pl.Float64))

        return expr.round(4)

    def __call__(self, column: pl.Series) -> pl.DataFrame:
        """
        Applies the robust tri-ratio logic using the lazy API.
        """
        column_base_name = column.name
        # Wrap the input Series in a DataFrame to use the lazy expression API
        temp_df = column.to_frame()

        # Define all steps as lazy expressions, casting to String first
        all_numbers_expr = pl.col(column.name).cast(pl.String).str.extract_all(r"(\d+\.?\d*)")
        num_parts_expr = all_numbers_expr.list.len()

        expr_A = all_numbers_expr.list.get(0, null_on_oob=True).cast(pl.Float64)
        expr_B = all_numbers_expr.list.get(1, null_on_oob=True).cast(pl.Float64)
        expr_C = all_numbers_expr.list.get(2, null_on_oob=True).cast(pl.Float64)

        # Define logic for each output column using expressions
        ratio_ab_expr = pl.when(num_parts_expr == 3).then(
            self._calculate_ratio(expr_A, expr_B)
        ).otherwise(pl.lit(None, dtype=pl.Float64))

        ratio_ac_expr = pl.when(num_parts_expr == 3).then(
            self._calculate_ratio(expr_A, expr_C)
        ).when(num_parts_expr == 2).then(
            self._calculate_ratio(expr_A, expr_B) # B is actually C in this case
        ).otherwise(pl.lit(None, dtype=pl.Float64))

        # Execute the expressions and return the final DataFrame
        return temp_df.select(
            ratio_ab_expr.alias(f"{column_base_name}_A_to_B"),
            ratio_ac_expr.alias(f"{column_base_name}_A_to_C")
        )


class ValueBinner:
    """
    A transformer that discretizes a continuous numerical column into a finite number of bins.
    """
    def __init__(
        self,
        breaks: list[Union[int, float]],
        left_closed: bool = False,
    ):
        """
        Each bin is assigned an integer label (0, 1, 2, ...).

        Args:
            breaks (List[int | float]):
                A list of numbers defining the boundaries of the bins. The list
                must be sorted in ascending order and contain at least two values.
                For example, `breaks=[0, 18, 40, 65]` creates three bins.
            left_closed (bool):
                Determines which side of the interval is inclusive.
                - If `False` (default): Intervals are (lower, upper].
                - If `True`: Intervals are [lower, upper).
        """
        if not isinstance(breaks, list) or len(breaks) < 2:
            _LOGGER.error("The 'breaks' argument must be a list of at least two numbers.")
            raise ValueError()

        if not all(breaks[i] <= breaks[i+1] for i in range(len(breaks)-1)):
            _LOGGER.error("The 'breaks' list must be sorted in ascending order.")
            raise ValueError()

        self.breaks = breaks
        self.left_closed = left_closed

        # Polars cut() creates len(breaks) + 1 bins (including -inf and inf).
        # Provide labels for all of them to prevent a ShapeError.
        num_inner_bins = len(breaks) - 1
        self.inner_labels = [str(i) for i in range(num_inner_bins)]
        self.labels = ["_out_left_"] + self.inner_labels + ["_out_right_"]

    def __call__(self, column: pl.Series) -> pl.Series:
        """
        Applies the binning logic to the input column.

        Args:
            column (pl.Series): The input Polars Series of numerical data.

        Returns:
            pl.Series: A new Series of integer labels for the bins. Values
                       outside the specified breaks will become null.
        """
        column_base_name = column.name

        # Ensure the column is numeric before applying cut to handle string-encoded numbers
        numeric_column = column.cast(pl.Float64, strict=False)

        # `cut` creates a Categorical column
        binned_column = numeric_column.cut(
            breaks=self.breaks,
            labels=self.labels,
            left_closed=self.left_closed
        )

        # Convert to a single-column DataFrame to safely evaluate lazy expressions
        temp_df = binned_column.to_frame()
        col_name = binned_column.name

        # Filter out the artificial boundary bins to None, then cast to integer
        final_series = temp_df.select(
            pl.when(pl.col(col_name).cast(pl.String).is_in(["_out_left_", "_out_right_"]))
            .then(pl.lit(None, dtype=pl.UInt32))
            .otherwise(pl.col(col_name).cast(pl.String).cast(pl.UInt32, strict=False))
        ).to_series().alias(column_base_name)

        return final_series
