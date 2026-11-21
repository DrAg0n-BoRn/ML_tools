import pandas as pd
from pandas.api.types import is_numeric_dtype
from numbers import Real
from typing import Optional, Union
from pathlib import Path

from ..utilities import save_dataframe_filename

from ..path_manager import make_fullpath
from .._core import get_logger

from ._analysis import show_null_columns


_LOGGER = get_logger("Data Exploration: Cleaning")


__all__ = [
    "drop_constant_columns",
    "drop_rows_with_missing_data",
    "drop_columns_with_missing_data",
    "drop_macro",
    "clean_column_names",
    "standardize_percentages",
]


def _validate_completeness_threshold(threshold: float) -> None:
    """Checks that the minimum fraction of nonmissing values is in [0, 1]."""
    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        _LOGGER.error("threshold must be a numeric proportion between 0 and 1.")
        raise TypeError()
    if not 0 <= float(threshold) <= 1:
        _LOGGER.error("threshold must be between 0 and 1, inclusive.")
        raise ValueError()


def drop_constant_columns(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Removes columns from a pandas DataFrame that contain only a single unique 
    value or are entirely null/NaN.

    This utility is useful for cleaning data by removing constant features that 
    have no predictive value.

    Args:
        df (pd.DataFrame): 
            The pandas DataFrame to clean.
        verbose (bool): 
            If True, prints the names of the columns that were dropped. 
            Defaults to True.

    Returns:
        pd.DataFrame: 
            A new DataFrame with the constant columns removed.
    """
    if not isinstance(df, pd.DataFrame):
        _LOGGER.error("Input must be a pandas DataFrame.")
        raise TypeError()
    
    return _drop_constant_columns(df, protected=[], verbose=verbose)


def _drop_constant_columns(df: pd.DataFrame, protected: list[str], verbose: bool = True) -> pd.DataFrame:
    drop = (df.nunique(dropna=True) <= 1) & ~df.columns.isin(protected)
    if verbose:
        if drop.any():
            dropped_columns = df.columns[drop].tolist()
            _LOGGER.info(f"🧹 Dropped {len(dropped_columns)} constant columns: {dropped_columns}")
        else:
            _LOGGER.info("No constant columns found.")
    return df.loc[:, ~drop].copy()


def drop_rows_with_missing_data(df: pd.DataFrame, targets: Optional[list[str]], threshold: float = 0.6) -> pd.DataFrame:
    """
    Drops rows from the DataFrame using a two-stage strategy:
    
    1. If `targets`, remove any row where all target columns are missing.
    2. Keep rows where at least `threshold` of the feature values are nonmissing.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        targets (list[str] | None): List of target column names. 
        threshold (float): Minimum fraction of nonmissing features per row, from 0 to 1
            inclusive. For example, 0.6 keeps a row with 60% features present.

    Returns:
        pd.DataFrame: A cleaned DataFrame with problematic rows removed.
    """
    _validate_completeness_threshold(threshold)
    target_names = targets or []
    df_clean = df.copy()
    if target_names:
        df_clean = df_clean.loc[_rows_with_targets(df_clean, target_names)]
    return _drop_incomplete_rows(df_clean, target_names, threshold)


def _rows_with_targets(df: pd.DataFrame, targets: list[str]) -> pd.Series:
    missing = [name for name in targets if name not in df.columns]
    if missing:
        _LOGGER.error(f"Target columns not found in DataFrame: {missing}")
        raise ValueError(f"Target columns not found in DataFrame: {missing}")
    keep = df[targets].notna().any(axis=1)
    if not keep.all():
        _LOGGER.info(f"🧹 Dropping {(~keep).sum()} rows with all target columns missing.")
    return keep


def _drop_incomplete_rows(df: pd.DataFrame, targets: list[str], threshold: float) -> pd.DataFrame:
    features = df.loc[:, ~df.columns.isin(targets)]
    if not len(features.columns):
        _LOGGER.warning("No feature columns available to evaluate.")
        return df
    keep = features.notna().mean(axis=1) >= threshold
    if keep.all():
        _LOGGER.info(f"All rows have at least {threshold*100:g}% available feature data.")
        return df
    _LOGGER.info(f"🧹 Dropping {(~keep).sum()} rows with less than {threshold*100:g}% available feature data.")
    return df.loc[keep]


def drop_columns_with_missing_data(df: pd.DataFrame, threshold: float = 0.6, show_nulls_after: bool = True, skip_columns: Optional[list[str]]=None) -> pd.DataFrame:
    """
    Keeps columns with at least `threshold` fraction of nonmissing values.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        threshold (float): Minimum fraction of rows with a nonmissing value, from 0
            to 1 inclusive. For example, 0.6 keeps a column with 60% of its values present.
        show_nulls_after (bool): Prints `show_null_columns` after dropping columns. 
        skip_columns (list[str] | None): If given, these columns wont be included in the drop process. 

    Returns:
        pd.DataFrame: A new DataFrame without the dropped columns.
    """
    _validate_completeness_threshold(threshold)
    drop = (df.notna().mean() < threshold) & ~df.columns.isin(skip_columns or [])
    if drop.any():
        _LOGGER.info(f"🧹 Dropping columns with less than {threshold*100:g}% available data: {df.columns[drop].tolist()}")
        
        result_df = df.loc[:, ~drop]
        if show_nulls_after:
            print(show_null_columns(df=result_df))
        
        return result_df
    else:
        _LOGGER.info(f"No columns fall below {threshold*100:g}% available data.")
        return df


def drop_macro(df: pd.DataFrame, 
               log_directory: Union[str,Path], 
               targets: list[str], 
               skip_targets: bool=False, 
               threshold: float=0.6) -> pd.DataFrame:
    """
    Alternates column and row pruning until the DataFrame dimensions stabilize.
    Each pass starts with rows that have at least one available target value,
    or all remaining rows when there are no targets. First, remove constant
    columns and columns with too few nonmissing values across these rows.
    Then remove rows with too few nonmissing values across the surviving
    feature columns. Target columns are excluded from this row calculation.
    
    Initial and final missing data reports are saved to the specified log directory.

    Args:
        df (pd.DataFrame): The input pandas DataFrame to be cleaned.
        log_directory (Union[str, Path]): Path to the directory where the missing data reports
            and plots will be saved inside a "Missing Report" subdirectory.
        targets (list[str]): A list of column names to be treated as target
            variables. This list guides the row-dropping logic.
        skip_targets (bool, optional): If True, the columns listed in `targets`
            will be exempt from constant-column and completeness checks.
        threshold (float, optional): Minimum fraction of nonmissing values,
            from 0 to 1 inclusive, for both the column and row checks. At
            0.6, a column or row with exactly 60% available values passes.

    Returns:
        pd.DataFrame: A new, cleaned DataFrame with offending rows and columns removed.
    """
    _validate_completeness_threshold(threshold)
    df_clean = df.copy()
    active_targets = targets or []
    
    base_dir_path = make_fullpath(log_directory, make=True, enforce="directory")
    full_path = base_dir_path / "Missing Report"
    
    # Log initial state + Plot
    missing_data_start = show_null_columns(
        df=df_clean, 
        plot_to_dir=full_path, 
        plot_filename="Original",
        use_all_columns=True
    )
    save_dataframe_filename(df=missing_data_start.reset_index(drop=False),
                   save_dir=full_path,
                   filename="Missing_Data_Original",
                   verbose=2)
    
    # Clean cycles for rows and columns
    master = True
    while master:
        # track rows and columns
        initial_rows, initial_columns = df_clean.shape
        
        # Evaluate target eligibility before pruning targets from the column set.
        if active_targets:
            df_clean = df_clean.loc[_rows_with_targets(df_clean, active_targets)]

        protected = active_targets if skip_targets else []
        df_clean = _drop_constant_columns(df_clean, protected)
        
        # Evaluate rows on the features retained by this pass's column check.
        df_clean = drop_columns_with_missing_data(df_clean, threshold=threshold, show_nulls_after=False, skip_columns=protected)
        active_targets = [name for name in active_targets if name in df_clean.columns]
        df_clean = _drop_incomplete_rows(df_clean, active_targets, threshold)
        
        # cleaned?
        remaining_rows, remaining_columns = df_clean.shape
        if remaining_rows >= initial_rows and remaining_columns >= initial_columns:
            master = False

    if df_clean.empty:
        _LOGGER.warning(
            f"Cleaning returned an empty DataFrame with {remaining_rows} rows and "
            f"{remaining_columns} columns (completeness threshold={threshold:g})."
        )
        # Code will log missing data and refuse to save an empty dataframe.
    
    # log final state + plot
    missing_data_final = show_null_columns(
        df=df_clean,
        plot_to_dir=full_path,
        plot_filename="Processed",
        use_all_columns=True
    )
    save_dataframe_filename(df=missing_data_final.reset_index(drop=False),
                   save_dir=full_path,
                   filename="Missing_Data_Processed",
                   verbose=2)
    
    # return cleaned dataframe
    return df_clean


def clean_column_names(df: pd.DataFrame, replacement_char: str = '-', replacement_pattern: str = r'[\[\]{}<>,:"]', verbose: bool = True) -> pd.DataFrame:
    """
    Cleans DataFrame column names by replacing special characters.

    This function is useful for ensuring compatibility with libraries like LightGBM,
    which do not support special JSON characters such as `[]{}<>,:"` in feature names.

    Args:
        df (pd.DataFrame): The input DataFrame.
        replacement_char (str): The character to use for replacing characters.
        replacement_pattern (str): Regex pattern to use for the replacement logic.
        verbose (bool): If True, prints the renamed columns.

    Returns:
        pd.DataFrame: A new DataFrame with cleaned column names.
    """
    new_df = df.copy()
    
    original_columns = new_df.columns
    new_columns = original_columns.str.replace(replacement_pattern, replacement_char, regex=True)
    
    # Create a map of changes for logging
    rename_map = {old: new for old, new in zip(original_columns, new_columns) if old != new}
    
    if verbose:
        if rename_map:
            _LOGGER.info(f"Cleaned {len(rename_map)} column name(s) containing special characters:")
            for old, new in rename_map.items():
                print(f"    '{old}' -> '{new}'")
        else:
            _LOGGER.info("No column names required cleaning.")
            
    new_df.columns = new_columns
    return new_df


def standardize_percentages(
    df: pd.DataFrame,
    columns: list[str],
    treat_one_as_proportion: bool = True,
    round_digits: int = 2,
    verbose: bool=True
) -> pd.DataFrame:
    """
    Standardizes numeric columns containing mixed-format percentages.

    This function cleans columns where percentages might be entered as whole
    numbers (55) and as proportions (0.55). It assumes values
    between 0 and 1 are proportions and multiplies them by 100.

    Args:
        df (pd.Dataframe): The input pandas DataFrame.
        columns (list[str]): A list of column names to standardize.
        treat_one_as_proportion (bool):
            - If True (default): The value `1` is treated as a proportion and converted to `100%`.
            - If False: The value `1` is treated as `1%`.
        round_digits (int): The number of decimal places to round the final result to.

    Returns:
        (pd.Dataframe):
        A new DataFrame with the specified columns cleaned and standardized.
    """
    df_copy = df.copy()

    if df_copy.empty:
        return df_copy

    # This helper function contains the core cleaning logic
    def _clean_value(x: float) -> float:
        """Applies the standardization rule to a single value."""
        if pd.isna(x):
            return x

        # If treat_one_as_proportion is True, the range for proportions is [0, 1]
        if treat_one_as_proportion and 0 <= x <= 1:
            return x * 100
        # If False, the range for proportions is [0, 1) (1 is excluded)
        elif not treat_one_as_proportion and 0 <= x < 1:
            return x * 100

        # Otherwise, the value is assumed to be a correctly formatted percentage
        return x
    
    fixed_columns: list[str] = list()

    for col in columns:
        # --- Robustness Checks ---
        if col not in df_copy.columns:
            _LOGGER.warning(f"Column '{col}' not found. Skipping.")
            continue

        if not is_numeric_dtype(df_copy[col]):
            _LOGGER.warning(f"Column '{col}' is not numeric. Skipping.")
            continue

        # --- Applying the Logic ---
        # Apply the cleaning function to every value in the column
        df_copy[col] = df_copy[col].apply(_clean_value)

        # Round the result
        df_copy[col] = df_copy[col].round(round_digits)
        
        fixed_columns.append(col)
        
    if verbose:
        _LOGGER.info(f"Columns standardized:")
        for fixed_col in fixed_columns:
            print(f"  '{fixed_col}'")

    return df_copy

