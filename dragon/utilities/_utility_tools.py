import pandas as pd

from .._core import get_logger


_LOGGER = get_logger("Dataframe Tools")


__all__ = [
    "merge_dataframes_horizontal",
    "merge_dataframes_vertical"
]


def _check_unique_columns(dfs: list[pd.DataFrame]) -> None:
    """Check each input for duplicate column names before merging."""
    for i, df in enumerate(dfs, start=1):
        if not df.columns.is_unique:
            duplicates = df.columns[df.columns.duplicated()].unique().tolist()
            message = f"Duplicate column names in DataFrame {i}: {duplicates}"
            _LOGGER.error(message)
            raise ValueError(message)


def merge_dataframes_horizontal(
    dfs: list[pd.DataFrame], *,
    reset_index: bool = False,
    force_index_match: bool = False,
    allow_varying_lengths: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Merges multiple DataFrames horizontally (adding columns).

    Column names must be unique within each DataFrame and across all inputs.
    If varying lengths are allowed, the longest DataFrame determines the reference index.

    Parameters:
        dfs (list[pd.DataFrame]): A list of Pandas DataFrames to merge.
        reset_index (bool): Whether to reset index in the final merged DataFrame.
        force_index_match (bool): If True, overwrites the index of subsequent datasets 
                                  to match the sentinel DataFrame; or add new rows if `allow_varying_lengths` is True.
        allow_varying_lengths (bool): If True, allows different row counts and uses the 
                                      longest DataFrame as the sentinel. If False, strictly 
                                      enforces equal lengths.
        verbose (bool): Whether to print shape information.

    Returns:
        pd.DataFrame: A single horizontally merged DataFrame.

    Raises:
        ValueError: If fewer than two DataFrames are supplied, column names are
            duplicated within or across inputs, or the selected alignment options
            do not permit the input lengths or indexes.
    """
    if len(dfs) < 2:
        message = "At least 2 DataFrames must be provided for horizontal merge."
        _LOGGER.error(message)
        raise ValueError(message)

    _check_unique_columns(dfs)
    columns = dfs[0].columns.append([df.columns for df in dfs[1:]])
    if not columns.is_unique:
        overlapping = columns[columns.duplicated()].unique().tolist()
        message = f"Overlapping column names across DataFrames: {overlapping}"
        _LOGGER.error(message)
        raise ValueError(message)
    
    if verbose:
        extra_info = ""
        for i, df in enumerate(dfs, start=1):
            extra_info += f"➡️ DataFrame {i} shape: {df.shape}\n"
        _LOGGER.info(f"Horizontal merge details:\n{extra_info}")
    
    # 1. Length/Sentinel Logic
    if allow_varying_lengths:
        sentinel_index, sentinel_df = max(enumerate(dfs, start=1), key=lambda item: len(item[1]))
    else:
        sentinel_df = dfs[0]
        sentinel_index = 1  # First dataset is the sentinel
        # check that all DataFrames have the same length
        for i, df in enumerate(dfs, start=1):
            if len(df) != len(sentinel_df):
                message = f"Length mismatch: Sentinel-Dataset ({sentinel_index}) has length {len(sentinel_df)}, Dataset {i} has length {len(df)}."
                _LOGGER.error(message)
                raise ValueError(message)
    
    reference_index = sentinel_df.index
    
    processed_dfs = []
    
    for i, df in enumerate(dfs, start=1):
        # 2. Index Logic
        if force_index_match:
            df_adjusted = df.copy()
            df_adjusted.index = reference_index[:len(df)]
            processed_dfs.append(df_adjusted)
        else:
            # If not forcing index, and not allowing varying lengths, ensure 
            # exact index equality so Pandas doesn't silently generate NaN rows.
            if not allow_varying_lengths and not df.index.equals(reference_index):
                message = f"Index mismatch: Sentinel-Dataset ({sentinel_index}) index does not match Dataset {i} index."
                _LOGGER.error(message)
                raise ValueError(message)
            
            processed_dfs.append(df)

    merged_df = pd.concat(processed_dfs, axis=1)

    if reset_index:
        merged_df = merged_df.reset_index(drop=True)
    
    if verbose:
        _LOGGER.info(f"Merged DataFrame shape: {merged_df.shape}")

    return merged_df


def merge_dataframes_vertical(
    dfs: list[pd.DataFrame], *,
    reset_index: bool = True,
    strict_mode: bool = True,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Merges multiple DataFrames vertically (appending rows).

    Parameters:
        dfs (list[pd.DataFrame]): List of Pandas DataFrames to merge.
        reset_index (bool): Whether to reset index in the final merged DataFrame.
        strict_mode (bool): If True, all DataFrames must have the exact same set of columns 
                            (regardless of order). If False, allows varying columns; the 
                            first DataFrame sets the initial column order, and new columns 
                            are appended to the right.
        verbose (bool): Whether to print shape information.

    Returns:
        pd.DataFrame: A single vertically merged DataFrame.

    Raises:
        ValueError: If fewer than two DataFrames are supplied, any input has
            duplicate column names, or column sets differ in strict mode.
    """
    if len(dfs) < 2:
        message = "At least 2 DataFrames must be provided for vertical merge."
        _LOGGER.error(message)
        raise ValueError(message)

    _check_unique_columns(dfs)
    
    if verbose:
        extra_info = ""
        for i, df in enumerate(dfs, start=1):
            extra_info += f"➡️ DataFrame {i} shape: {df.shape}\n"
        _LOGGER.info(f"Vertical merge details:\n{extra_info}")

    if strict_mode:
        reference_columns = set(dfs[0].columns)
        for i, df in enumerate(dfs[1:], start=2):
            if set(df.columns) != reference_columns:
                message = f"Column mismatch: Dataset 1 columns {reference_columns} do not match Dataset {i} columns {set(df.columns)}."
                _LOGGER.error(message)
                raise ValueError(message)
    
    merged_df = pd.concat(dfs, axis=0)

    if reset_index:
        merged_df = merged_df.reset_index(drop=True)
    
    if verbose:
        _LOGGER.info(f"Merged DataFrame shape: {merged_df.shape}")

    return merged_df
