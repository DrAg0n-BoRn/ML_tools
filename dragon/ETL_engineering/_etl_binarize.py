import polars as pl
import polars.selectors as cs
from pathlib import Path
from typing import Union, Optional, Literal

from ..utilities import load_dataframe

from ..path_manager import make_fullpath
from .._core import get_logger
from .._helpers import _validate_csv

from ._categorical_transforms import BinaryTransformer


_LOGGER = get_logger("ETL Binarize")


__all__ = [
    "binarize_single_column",
    "binarize_columns",
    "binarize_merge_columns",
    "binarize_single_text_column",
    "binarize_text_columns",
    "binarize_merge_text_columns",
]

_TextRule = list[str] | BinaryTransformer


def _load_helper(df_or_path: Union[pl.DataFrame, str, Path], verbose: int,
                 *, text_columns: Optional[list[str]] = None) -> pl.DataFrame:
    """
    Validate CSV inputs before loading them into Polars. Read selected text
    columns as strings and infer the remaining types. Pass DataFrames through unchanged.
    """
    if isinstance(df_or_path, (str, Path)):
        _df_path = make_fullpath(df_or_path, enforce="file")
        if text_columns is None:
            df, _ = load_dataframe(df_path=_df_path, kind="polars", all_strings=False,
                                   empty_as_nan=True, verbose=False)
        else:
            result = _validate_csv(_df_path)
            if not result.ok:
                _LOGGER.error(result.error)
                raise ValueError(result.error)

            # CSV inference would otherwise turn a label such as "001" into 1.
            try:
                df = pl.read_csv(_df_path, schema_overrides=dict.fromkeys(text_columns, pl.String),
                                 infer_schema_length=1000)
            except (OSError, pl.exceptions.PolarsError) as e:
                _LOGGER.error(f"Failed to load CSV file '{_df_path}': {e}")
                raise
            if df.is_empty():
                _LOGGER.error(f"Input CSV file '{_df_path}' has no data rows.")
                raise ValueError()
            text = pl.col(pl.String)
            df = df.with_columns(pl.when(text.str.strip_chars() == "").then(None).otherwise(text).name.keep())
        if verbose >= 2:
            _LOGGER.info(f"📂 Loaded DataFrame from: {_df_path} with shape: {df.shape}")
    
    elif isinstance(df_or_path, pl.DataFrame):
        df = df_or_path
        if verbose >= 2:
            _LOGGER.info(f"📟 Using provided DataFrame with shape: {df.shape}")
    
    else:
        _LOGGER.error("df_or_path must be a polars DataFrame or a valid file path.")
        raise TypeError()
    
    return df

def _validate_columns(df: pl.DataFrame, columns: list[str], verbose: int, *,
                      kind: Literal["numeric", "text"] = "numeric", strict: bool = False) -> list[str]:
    """
    Returns the requested columns suitable for binarization. In strict mode, the
    first missing or incompatible column raises an error.
    """
    valid_columns: list[str] = []
    schema = df.schema
    for col in columns:
        if col not in schema:
            msg = f"Column '{col}' does not exist in the DataFrame."
            if strict:
                _LOGGER.error(msg)
                raise ValueError()
            if verbose >= 1:
                _LOGGER.warning(f"{msg} Skipping...")
            continue

        dtype = schema[col]
        compatible = (dtype.is_numeric() if kind == "numeric" else
                      dtype.base_type() in (pl.String, pl.Categorical, pl.Enum, pl.Null))
        if not compatible:
            msg = f"Column '{col}' has type {dtype} and cannot be binarized as {kind}."
            if strict:
                _LOGGER.error(msg)
                raise TypeError()
            if verbose >= 1:
                _LOGGER.warning(f"{msg} Skipping...")
            continue

        valid_columns.append(col)

    if not valid_columns:
        _LOGGER.error(f"No valid {kind} columns found for binarization.")
        raise ValueError()
     
    return valid_columns

def _parse_none_as(none_as: Literal['None', 'False', 'True']) -> Optional[int]:
    """
    Converts the 'none_as' setting to the value used for missing entries.
    """
    if none_as == 'None':
        return None
    elif none_as == 'False':
        return 0
    elif none_as == 'True':
        return 1
    else:
        _LOGGER.error(f"Invalid value for 'none_as': {none_as}. Must be one of: 'None', 'False', 'True'.")
        raise ValueError()

def _standardize_threshold(threshold: float, column: str) -> float:
    """
    Validates the numeric threshold for a column and rounds it to six decimal places.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        _LOGGER.error(f"Invalid threshold for column '{column}': {threshold!r}. Pass a numeric value, or 0 for a zero cutoff.")
        raise TypeError()
    return round(float(threshold), 6)


def _numeric_flag_expr(column: str, dtype: pl.DataType, threshold: float,
                       none_value: Optional[int]) -> pl.Expr:
    """
    Builds a numeric binary flag, treating null and floating-point NaN as missing.
    """
    values = cs.by_name(column).as_expr()
    missing = values.is_null()
    if dtype.is_float():
        missing = missing | values.is_nan()

    return (
        pl.when(missing)
        .then(none_value)
        .otherwise(
            pl.when(values.round(decimals=6) > threshold)
            .then(1)
            .otherwise(0)
        ).alias(column)
    )


def binarize_single_column(df_or_path: Union[pl.DataFrame, str, Path],
                           column: str, 
                           threshold: float,
                           none_as: Literal['None', 'False', 'True'] = 'False', 
                           verbose: int = 2) -> pl.DataFrame:
    """
    Binarizes a single numeric column in a DataFrame based on a given threshold.

    Args:
        df_or_path: A Polars DataFrame or a valid file path pointing to the dataset.
        column: The exact string name of the column to be binarized.
        none_as: Literal string determining how null and floating-point NaN values are processed.
                 'None' keeps them as Null, 'False' converts them to 0, and 'True' converts them to 1.
        threshold: Required numeric cutoff. Both the value and cutoff are rounded to six
                   decimal places before a strict greater-than comparison.
        verbose: Integer controlling the logging output level.

    Returns:
        A Polars DataFrame containing the newly binarized column.
    """
    threshold_value = _standardize_threshold(threshold, column)

    # Load df
    df = _load_helper(df_or_path, verbose=verbose)
    
    # validate column
    if column not in df.columns:
        _LOGGER.error(f"Column '{column}' does not exist in the DataFrame.")
        raise ValueError()
    elif not df[column].dtype.is_numeric():
        _LOGGER.error(f"Column '{column}' is not numeric and cannot be binarized.")
        raise TypeError()
    
    # none
    none_value = _parse_none_as(none_as)
    
    # binarize column
    df_binarized = df.with_columns(
        _numeric_flag_expr(column, df.schema[column], threshold_value, none_value)
    )
    
    if verbose >= 2:
        _LOGGER.info(f"🔟 Binarized column '{column}' with threshold {threshold_value} and None as '{none_value}'.")
    
    return df_binarized


def binarize_columns(df_or_path: Union[pl.DataFrame, str, Path],
                     columns_thresholds: dict[str, float],
                     none_as: Literal['None', 'False', 'True'] = 'False',
                     verbose: int = 2) -> pl.DataFrame:
    """
    Binarizes multiple numeric columns in a DataFrame based on individual thresholds.

    Args:
        df_or_path: A Polars DataFrame or a valid file path pointing to the dataset.
        columns_thresholds: A required numeric cutoff for each requested column.
                            Values above the cutoff after
                            rounding both to six decimal places become 1.
        none_as: Literal string determining how null and floating-point NaN values are processed.
                 'None' keeps them as Null, 'False' converts them to 0, and 'True' converts them to 1.
        verbose: Integer controlling the logging output level.

    Returns:
        A Polars DataFrame containing the newly binarized columns.
    """
    if not isinstance(columns_thresholds, dict):
        _LOGGER.error("The 'columns_thresholds' argument must be a dictionary mapping column names to numeric thresholds.")
        raise TypeError()
    thresholds = {col: _standardize_threshold(value, col) for col, value in columns_thresholds.items()}

    # Load df
    df = _load_helper(df_or_path, verbose=verbose)
    
    # check: exist in df and is numeric
    valid_columns = _validate_columns(df, list(columns_thresholds.keys()), verbose)
    
    # none value
    none_value = _parse_none_as(none_as)
     
    # binarize valid columns in a single pass
    schema = df.schema
    exprs = [
        _numeric_flag_expr(col, schema[col], thresholds[col], none_value)
        for col in valid_columns
    ]
    
    df_binarized = df.with_columns(exprs)
    
    if verbose >= 3:
        # one column per line
        msg = "\n\t".join([f"{col}: threshold={thresholds[col]}" for col in valid_columns])
        _LOGGER.info(f"🔟 Binarized columns with None as '{none_value}':\n\t{msg}")
    elif verbose >= 2:
        _LOGGER.info(f"🔟 Binarized {len(valid_columns)} columns with None as '{none_value}'.")
    
    return df_binarized


def binarize_merge_columns(df_or_path: Union[pl.DataFrame, str, Path],
                           columns_thresholds: dict[str, float],
                           output_col_name: str,
                           none_as: Literal['None', 'False', 'True'] = 'False',
                           drop_originals: bool = True,
                           verbose: int = 2) -> pl.DataFrame:
    """
    Binarizes multiple numeric columns and merges them into a single column.
    
    The merging logic performs a horizontal maximum across the binarized columns, 
    effectively acting as a logical OR operation (if any column evaluates to 1, 
    the merged result is 1). With none_as='None', the horizontal maximum ignores
    nulls and an all-null row stays null.

    Args:
        df_or_path: A Polars DataFrame or a valid file path pointing to the dataset.
        columns_thresholds: A required numeric cutoff for each requested column.
                            Each column uses the same
                            comparison as binarize_columns.
        output_col_name: The string name of the new column that will contain the merged results.
        none_as: Literal string determining how null and floating-point NaN values are processed before merging.
                 'None' keeps them as Null, 'False' converts them to 0, and 'True' converts them to 1.
        drop_originals: Boolean indicating whether to drop the original targeted columns after merging.
        verbose: Integer controlling the logging output level.

    Returns:
        A Polars DataFrame containing the newly merged binary column.
    """
    df_binarized = binarize_columns(df_or_path=df_or_path, 
                                    columns_thresholds=columns_thresholds, 
                                    none_as=none_as, 
                                    verbose=verbose)
    
    # Identify the valid columns that were actually processed
    schema = df_binarized.schema
    valid_columns = [col for col in columns_thresholds if col in schema and schema[col].is_numeric()]
    
    return _merge_flags(df_binarized, valid_columns, output_col_name, drop_originals, verbose)


def _merge_flags(df_binarized: pl.DataFrame, valid_columns: list[str], output_col_name: str,
                 drop_originals: bool, verbose: int) -> pl.DataFrame:
    """
    Merges the selected binary columns using their horizontal maximum.
    """
    df_merged = df_binarized.with_columns(
        pl.max_horizontal(cs.by_name(valid_columns)).alias(output_col_name)
    )
    
    if drop_originals:
        df_merged = df_merged.drop(cs.by_name([col for col in valid_columns if col != output_col_name]))
        
    if verbose >= 2:
        _LOGGER.info(f"⛓️ Merged {len(valid_columns)} binarized columns into '{output_col_name}'.")
        
    return df_merged


def _text_matcher(column: str, rule: _TextRule) -> BinaryTransformer:
    """
    Returns the supplied BinaryTransformer or builds one for exact keyword matching.
    """
    if isinstance(rule, BinaryTransformer):
        return rule
    if not isinstance(rule, list) or not all(isinstance(word, str) for word in rule):
        _LOGGER.error(f"The rule for column '{column}' must be a list of strings or a BinaryTransformer.")
        raise TypeError()
    if not rule:
        _LOGGER.error(f"The keyword list for column '{column}' cannot be empty.")
        raise ValueError()
    return BinaryTransformer(true_keywords=rule)


def _binarize_text_rules(df_or_path: Union[pl.DataFrame, str, Path], columns_rules: dict[str, _TextRule],
                         none_as: Literal['None', 'False', 'True'], verbose: int, *,
                         strict: bool = False) -> tuple[pl.DataFrame, list[str]]:
    """
    Applies the text rules and returns the binarized DataFrame and the names of the processed columns.
    """
    if not isinstance(columns_rules, dict) or not all(isinstance(col, str) for col in columns_rules):
        _LOGGER.error("The 'columns_rules' argument must be a dictionary mapping column names (strings) to matching rules.")
        raise TypeError()
    if not columns_rules:
        _LOGGER.error("The 'columns_rules' dictionary must contain at least one column.")
        raise ValueError()
    matchers = {col: _text_matcher(col, rule) for col, rule in columns_rules.items()}
    none_value = _parse_none_as(none_as)
    columns = list(matchers)
    df = _load_helper(df_or_path, verbose, text_columns=columns)
    valid_columns = _validate_columns(df, columns, verbose, kind="text", strict=strict)
    flags: list[pl.Series] = []
    for col in valid_columns:
        # Polars' Series string methods can interpret the Series name as a
        # selector. Use a literal name for matching, then restore the CSV header.
        values = df[col].alias("_value").cast(pl.String)
        try:
            flag = matchers[col](values)
        except pl.exceptions.PolarsError as e:
            _LOGGER.error(f"Failed to apply the matching rule for column '{col}': {e}")
            raise
        if none_value is not None:
            flag = flag.fill_null(none_value)
        flags.append(flag.alias(col))
    df_binarized = df.with_columns(flags)
    if verbose >= 3:
        msg = "\n\t".join(f"{col}: {matchers[col].mode}, pattern={matchers[col].pattern!r}" for col in valid_columns)
        _LOGGER.info(f"🔟 Binarized text columns with None as '{none_value}':\n\t{msg}")
    elif verbose >= 2:
        if strict:
            _LOGGER.info(f"🔟 Binarized text column '{valid_columns[0]}' with None as '{none_value}'.")
        else:
            _LOGGER.info(f"🔟 Binarized {len(valid_columns)} text columns with None as '{none_value}'.")
    return df_binarized, valid_columns


def binarize_single_text_column(df_or_path: Union[pl.DataFrame, str, Path], 
                                column: str, 
                                rule: _TextRule,
                                none_as: Literal['None', 'False', 'True'] = 'False',
                                verbose: int = 2) -> pl.DataFrame:
    """
    Binarizes a single text column in a DataFrame using keywords or a BinaryTransformer.

    Args:
        df_or_path: A Polars DataFrame or a valid CSV file path. The selected CSV
                    column is read as text to preserve labels such as "001".
        column: The exact name of the String, Categorical, Enum, or all-null column to binarize.
        rule: A non-empty list of keywords or a BinaryTransformer. A list assigns 1
              to whole values matching any keyword, ignoring case, and 0 to other values.
              A BinaryTransformer applies its configured pattern, case sensitivity,
              and true_keywords or false_keywords.
        none_as: Literal string determining how missing values are processed.
                 'None' keeps them as null, 'False' converts them to 0, and 'True' converts them to 1.
        verbose: Integer controlling the logging output level. Level 2 logs the
                 processed column and level 3 includes the matching rule.

    Returns:
        A Polars DataFrame with the selected column replaced by UInt8 binary values.

    Raises:
        ValueError: If the CSV has blank or duplicate column names, malformed records
            or no data rows, or if the requested column is missing.
    """
    df, _ = _binarize_text_rules(df_or_path, {column: rule}, none_as, verbose, strict=True)
    return df


def binarize_text_columns(df_or_path: Union[pl.DataFrame, str, Path], 
                          columns_rules: dict[str, _TextRule],
                          none_as: Literal['None', 'False', 'True'] = 'False',
                          verbose: int = 2) -> pl.DataFrame:
    """
    Binarizes multiple text columns in a DataFrame using a separate rule for each column.

    Missing or incompatible columns are skipped. At least one requested column must be usable.

    Args:
        df_or_path: A Polars DataFrame or a valid CSV file path. The selected CSV columns are read as text.
        columns_rules: A dictionary mapping column names to non-empty keyword lists or
                       BinaryTransformer instances. Lists match whole values, ignoring case.
                       A BinaryTransformer uses its configured matching rules.
        none_as: Literal string determining how missing values are processed.
                 'None' keeps them as null, 'False' converts them to 0, and 'True' converts them to 1.
        verbose: Integer controlling the logging output level. Level 1 warns about skipped
                 columns, level 2 logs a summary, and level 3 lists the rule for each processed column.

    Returns:
        A Polars DataFrame with each processed text column replaced by UInt8 binary values.

    Raises:
        ValueError: If the CSV has blank or duplicate column names, malformed records
            or no data rows, or if no requested column is usable.
    """
    df, _ = _binarize_text_rules(df_or_path, columns_rules, none_as, verbose)
    return df


def binarize_merge_text_columns(df_or_path: Union[pl.DataFrame, str, Path],
                                columns_rules: dict[str, _TextRule], output_col_name: str,
                                none_as: Literal['None', 'False', 'True'] = 'False',
                                drop_originals: bool = True, verbose: int = 2) -> pl.DataFrame:
    """
    Binarizes multiple text columns and merges them into a single binary column.

    The merged value is 1 if any processed column evaluates to 1. With none_as='None',
    the horizontal maximum ignores nulls and an all-null row stays null.

    Args:
        df_or_path: A Polars DataFrame or a valid CSV file path. The selected CSV columns are read as text.
        columns_rules: A dictionary mapping column names to non-empty keyword lists or
                       BinaryTransformer instances, as in binarize_text_columns.
        output_col_name: The name of the column that will contain the merged result.
        none_as: Literal string determining how missing values are processed before merging.
                 'None' keeps them as null, 'False' converts them to 0, and 'True' converts them to 1.
        drop_originals: If True, drops the processed input columns after merging.
                        If False, keeps their individual binary flags alongside the merged result.
        verbose: Integer controlling the logging output level. Level 1 warns about skipped
                 columns, level 2 logs a summary, and level 3 lists the rule for each processed column.

    Returns:
        A Polars DataFrame containing the merged UInt8 binary column.

    Raises:
        ValueError: If the CSV has blank or duplicate column names, malformed records
            or no data rows, or if no requested column is usable.
    """
    df, valid_columns = _binarize_text_rules(df_or_path, columns_rules, none_as, verbose)
    return _merge_flags(df, valid_columns, output_col_name, drop_originals, verbose)
