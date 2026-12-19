import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path
from typing import Literal, Union, Optional, Any, overload

from ..schema import FeatureSchema
from ..schema._schema_validation import _reorganize_columns_to_schema

from ..path_manager import make_fullpath, list_csv_paths, sanitize_filename
from .._core import get_logger
from .._helpers import _validate_csv, atomic_output


_LOGGER = get_logger("Dataframe Save/Load")


__all__ = [
    "load_dataframe",
    "load_dataframe_header",
    "load_dataframe_greedy",
    "load_dataframe_as_dict",
    "load_dataframe_with_schema",
    "yield_dataframes_from_dir",
    "save_dataframe_filename",
    "save_dataframe",
    "save_dataframe_with_schema"
]


def _validate_csv_columns(path: Path, header: tuple[str, ...], use_columns: Optional[list[str]]) -> Optional[list[str]]:
    """Select the requested columns from the validated CSV header."""
    if not use_columns:
        return None

    header_columns = set(header)
    valid_cols = [col for col in use_columns if col in header_columns]
    missing_cols = [col for col in use_columns if col not in header_columns]
    
    if not valid_cols:
        message = f"None of the requested columns {use_columns} are present in the CSV file '{path}'."
        _LOGGER.error(message)
        raise ValueError(message)
    
    if missing_cols:
        missing_str = '\n\t'.join(missing_cols)
        _LOGGER.warning(f"The following requested columns are missing from the CSV and will be ignored:\n\t{missing_str}")
    
    return valid_cols


# Overload 1: When kind='pandas'
@overload
def load_dataframe(
    df_path: Union[str, Path], 
    use_columns: Optional[list[str]] = None, 
    kind: Literal["pandas"] = "pandas",
    all_strings: bool = False,
    empty_as_nan: bool = True,
    verbose: bool = True,
    allow_header_only: bool = False
) -> tuple[pd.DataFrame, str]:
    ... # for overload stubs

# Polars with use_columns supplied, including a positional kind.
@overload
def load_dataframe(
    df_path: Union[str, Path],
    use_columns: Optional[list[str]],
    kind: Literal["polars"],
    all_strings: bool = False,
    empty_as_nan: bool = True,
    verbose: bool = True,
    allow_header_only: bool = False
) -> tuple[pl.DataFrame, str]:
    ...

# When use_columns is omitted, kind must be supplied by name.
@overload
def load_dataframe(
    df_path: Union[str, Path],
    *,
    kind: Literal["polars"],
    all_strings: bool = False,
    empty_as_nan: bool = True,
    verbose: bool = True,
    allow_header_only: bool = False
) -> tuple[pl.DataFrame, str]:
    ... # for overload stubs

def load_dataframe(
    df_path: Union[str, Path], 
    use_columns: Optional[list[str]] = None,
    kind: Literal["pandas", "polars"] = "pandas",
    all_strings: bool = False,
    empty_as_nan: bool = True,
    verbose: bool = True,
    allow_header_only: bool = False
) -> Union[tuple[pd.DataFrame, str], tuple[pl.DataFrame, str]]:
    """
    Validate a UTF-8 CSV file and return its DataFrame and file stem.

    Before pandas or Polars loads any columns, check the original header for
    blank or duplicate names and every record for the expected field count.
    NUL bytes in names or values raise ValueError.
    Blank lines before the header are ignored. After the header, a blank
    record represents one empty field in a single-column file and raises
    ValueError in a multicolumn file, even when selecting only one column.
    Empty fields and quoted commas or line breaks are valid. Keep the final
    delimiter when the last field is empty. Validation uses csv.field_size_limit().

    Args:
        df_path (str, Path): 
            The path to the CSV file.
        use_columns (list[str] | None):
            Load only these columns. None or an empty list loads all columns.
            Missing names are ignored with a warning if any requested column exists.
        kind ("pandas", "polars"): 
            The type of DataFrame to load. Defaults to "pandas".
        all_strings (bool): 
            If True, loads all columns as string data types. This is useful for
            ETL tasks and to avoid type-inference errors.
        empty_as_nan (bool):
            If True, converts empty strings to NaN (for pandas) or Null (for polars).
            With all_strings=True and empty_as_nan=False, pandas preserves empty
            strings and literal text such as "NA" and "NULL".
        verbose (bool): Log the loaded file name and shape.
        allow_header_only (bool): If True, a valid header with no data rows
            returns an empty DataFrame. A file without a header always raises.
    Returns:
        (Tuple[DataFrame, str]):
            A tuple containing the loaded DataFrame (either pandas or polars)
            and the base name of the file (without extension).
            
    Raises:
        FileNotFoundError: If the file does not exist at the given path.
        ValueError: If CSV validation fails, kind is invalid, none of the requested
            columns exist or the file has no data rows and allow_header_only is False.
    """
    path = make_fullpath(df_path, enforce="file")
    
    df_name = path.stem
    
    validation = _validate_csv(path)
    if validation.error is not None:
        _LOGGER.error(validation.error)
        raise ValueError(validation.error)

    use_columns = _validate_csv_columns(path, validation.header, use_columns)

    try:
        if kind == "pandas":
            pd_kwargs: dict[str, Any] = {
                'encoding': 'utf-8',
                'skiprows': validation.leading_blank_lines,
                'skip_blank_lines': validation.skip_blank_lines,
            }
            
            if use_columns is not None: 
                pd_kwargs['usecols'] = use_columns
            if all_strings:
                pd_kwargs['dtype'] = str
                if not empty_as_nan:
                    pd_kwargs['keep_default_na'] = False
                
            df_pandas: pd.DataFrame = pd.read_csv(path, **pd_kwargs)
            
            if not isinstance(df_pandas, pd.DataFrame):
                _LOGGER.error(f"Loaded object is not a pandas DataFrame. Got type: {type(df_pandas)}")
                raise TypeError()
            
            # Clean any whitespace-only strings to NaN
            if empty_as_nan:
                str_cols = df_pandas.select_dtypes(include=['object', 'string']).columns
                if not str_cols.empty:
                    df_pandas[str_cols] = df_pandas[str_cols].replace(r'^\s*$', np.nan, regex=True)
                    
            df = df_pandas

        elif kind == "polars":
            df_polars: pl.DataFrame
            pl_kwargs: dict[str,Any] = {}
            
            if use_columns is not None:
                pl_kwargs['columns'] = use_columns
                
            if all_strings:
                pl_kwargs['infer_schema'] = False
            else:
                pl_kwargs['infer_schema_length'] = 1000
                
            df_polars = pl.read_csv(path, **pl_kwargs)
            
            if empty_as_nan:
                # Clean any whitespace-only strings to Null
                df_polars = df_polars.with_columns(
                    pl.when(pl.col(pl.String).str.strip_chars() == "")
                    .then(None)
                    .otherwise(pl.col(pl.String))
                    .name.keep()
                )
            df = df_polars
        else:
            message = f"Invalid kind '{kind}'. Must be one of 'pandas' or 'polars'."
            _LOGGER.error(message)
            raise ValueError(message)
            
    except Exception as e:
        _LOGGER.error(f"Failed to load '{df_name}': {e}")
        raise

    # This check works for both pandas and polars DataFrames
    if df.shape[0] == 0 and not allow_header_only:
        message = f"DataFrame '{df_name}' loaded from '{path}' is empty."
        _LOGGER.error(message)
        raise ValueError(message)

    if verbose:
        _LOGGER.info(f"💾 Loaded {kind.upper()} dataset: '{df_name}' with shape: {df.shape}")
    
    return df, df_name # type: ignore


def load_dataframe_header(df_path: Union[str, Path], verbose: int = 3) -> tuple[str, ...]:
    """
    Read the first nonempty record of an uncompressed UTF-8 CSV file as its header.

    A header alone is valid. Quoted commas and line breaks are supported.
    Data rows are not parsed or validated. Use load_dataframe() to check the
    entire file. Each header field must fit within csv.field_size_limit().

    Args:
        df_path (str, Path): The path to the CSV file.
        verbose (int): Log the column count at level 2 and the names at level 3 or higher.

    Returns:
        tuple[str, ...]: Original column names in file order, preserving case and whitespace.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the header is missing, unreadable or malformed, or if a
            column name is blank or duplicated.
    """
    path = make_fullpath(df_path, enforce="file")
    result = _validate_csv(path, header_only=True)
    if not result.ok:
        _LOGGER.error(result.error)
        raise ValueError(result.error)

    header_tuple = result.header
    if verbose >= 3:
        # format one column per line for better readability
        header_str = '\n\t'.join(header_tuple)
        _LOGGER.info(f"📃 Loaded header with {len(header_tuple)} columns from '{path}':\n\t{header_str}")
    elif verbose >= 2:
        _LOGGER.info(f"📃 Loaded header with {len(header_tuple)} columns.")
    
    return header_tuple


def load_dataframe_greedy(directory: Union[str, Path],
                          use_columns: Optional[list[str]] = None,
                          all_strings: bool = False,
                          empty_as_nan: bool = True,
                          verbose: bool = True) -> pd.DataFrame:
    """
    Greedily loads the first found CSV file from a directory into a Pandas DataFrame.

    This function scans the specified directory for any CSV files. It will
    attempt to load the *first* CSV file it finds using the `load_dataframe`
    function as a Pandas DataFrame.

    Args:
        directory (str, Path): 
            The path to the directory to search for a CSV file.
        use_columns (list[str] | None):
            A list of column names to load. If None, all columns are loaded.
        all_strings (bool): 
            If True, loads all columns as string data types.
        empty_as_nan (bool):
            If True, converts empty strings to NaN.

    Returns:
        pd.DataFrame: 
            A pandas DataFrame loaded from the first CSV file found.

    Raises:
        FileNotFoundError: 
            If the specified directory does not exist or the CSV file path
            found is invalid.
        ValueError: 
            If the loaded DataFrame is empty or `use_columns` contains
            invalid column names.
    """
    # validate directory
    dir_path = make_fullpath(directory, enforce="directory")
    
    # list all csv files and grab one (should be the only one)
    csv_dict = list_csv_paths(directory=dir_path, verbose=False, raise_on_empty=True)
    
    # explicitly check that there is only one csv file
    if len(csv_dict) > 1:
        _LOGGER.warning(f"Multiple CSV files found in '{dir_path}'. Only one will be loaded.")
    
    df = pd.DataFrame()
    
    for df_path in csv_dict.values():
        df , _df_name = load_dataframe(df_path=df_path,
                                    use_columns=use_columns,
                                    kind="pandas",
                                    all_strings=all_strings,
                                    empty_as_nan=empty_as_nan,
                                    verbose=verbose)
        break
    
    return df


def load_dataframe_as_dict(
    df_path: Union[str, Path],
    drop_empty_columns: bool = True,
    unique_only: bool = False,
    verbose: bool = True
) -> dict[str, list[Any]]:
    """
    Loads a CSV file and converts it into a dictionary containing only non-null values for each column.

    This function reads a dataset using Polars and iterates through its columns, dropping any null and empty values. 
    It is particularly useful for inspecting very sparse datasets or extracting valid entries per feature.

    Args:
        df_path (Union[str, Path]): 
            The path to the CSV file to be loaded.
        drop_empty_columns (bool): 
            If True, columns that contain only null or empty values will be excluded from the resulting dictionary.
        unique_only (bool): 
            If True, filters the valid values to return only unique entries per column.
        verbose (bool): 
            If True, logs the extraction process and the resulting column count.

    Returns:
        dict[str, list[Any]]: 
            A dictionary where the keys are the column names and the values are lists of 
            the valid entries found in those columns.
    """
    df, df_name = load_dataframe(
        df_path=df_path, 
        kind="polars",
        empty_as_nan=True,
        verbose=False
    )
    
    output_dict: dict[str, list[Any]] = {}
    
    for col in df.columns:
        series = df.get_column(col).drop_nulls()
        
        if unique_only:
            series = series.unique(maintain_order=True)
            
        valid_values = series.to_list()
        
        if valid_values:
            output_dict[col] = valid_values
        elif not drop_empty_columns:
            output_dict[col] = []

    if verbose:
        _LOGGER.info(f"📒 Extracted dictionary from '{df_name}' for {len(output_dict)} columns.")
        
    return output_dict


def load_dataframe_with_schema(
    df_path: Union[str, Path],
    schema: "FeatureSchema",
    all_strings: bool = False,
    empty_as_nan: bool = True,
    extra_cols: Optional[list[str]] = None,
    order: Literal["strict", "first", "any"] = "strict",
    verbose: int = 3
) -> tuple[pd.DataFrame, str]:
    """
    Loads a validated CSV file and returns its features in schema order.

    Blank records after the header are preserved in single-column files
    and rejected in multicolumn files.
    All columns outside the schema are dropped unless explicitly listed in
    extra_cols. Include target columns in extra_cols to retain them.

    Args:
        df_path (str | Path): Path to the CSV file.
        schema (FeatureSchema): Required features and their output order.
        all_strings (bool): Read all columns as strings.
        empty_as_nan (bool): Convert whitespace-only strings to NaN. Set to False
            with all_strings=True to preserve empty strings and literal missing-value tokens.
        extra_cols (list[str] | None): Additional required columns to keep after
            the features, in the specified order. If None, only features are kept.
        order (Literal["strict", "first", "any"]): For N features, "strict" (default)
            requires the first N columns in schema order. "first" allows any
            permutation of those features in the first N columns. "any" allows
            features in any position.
        verbose (int): Log dropped columns at level 1 and file loading at level 2 or higher.

    Returns:
        tuple[pd.DataFrame, str]: The selected columns and the file stem.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If CSV validation fails, a required column is missing, names
            are invalid or duplicated, or the input violates the selected feature order.
    """
    df, df_name = load_dataframe(
        df_path=df_path,
        kind="pandas",
        all_strings=all_strings,
        empty_as_nan=empty_as_nan,
        verbose=verbose >= 2
    )

    df_validated = _reorganize_columns_to_schema(
        df=df,
        schema=schema,
        order=order,
        extra_cols=extra_cols,
        drop_unexpected_cols=True,
        verbose=verbose
    )
    return df_validated, df_name


def yield_dataframes_from_dir(datasets_dir: Union[str,Path], 
                              empty_as_nan: bool=True,
                              verbose: bool=True):
    """
    Iterates over all CSV files in a given directory, loading each into a Pandas DataFrame.

    Parameters:
        datasets_dir (str | Path): The path to the directory containing `.csv` dataset files.
        empty_as_nan (bool): If True, converts empty strings to NaN before loading.

    Yields:
        Tuple: ([pd.DataFrame, str])
            - The loaded pandas DataFrame.
            - The base name of the file (without extension).

    Notes:
    - Files are expected to have a `.csv` extension.
    - CSV files are read using UTF-8 encoding.
    - Output is streamed via a generator to support lazy loading of multiple datasets.
    """
    datasets_path = make_fullpath(datasets_dir)
    files_dict = list_csv_paths(datasets_path, verbose=verbose, raise_on_empty=True)
    for df_name, df_path in files_dict.items():
        df: pd.DataFrame
        df, _ = load_dataframe(df_path, 
                               kind="pandas",
                               empty_as_nan=empty_as_nan,
                               verbose=verbose)
        yield df, df_name


def save_dataframe_filename(df: Union[pd.DataFrame, pl.DataFrame], 
                            save_dir: Union[str,Path], 
                            filename: str, 
                            empty_as_nan: bool=True,
                            verbose: int=3) -> None:
    """
    Save a pandas or Polars DataFrame to a CSV file.

    Validate the temporary CSV before publishing it. If validation fails,
    raise ValueError and leave any existing destination unchanged.

    Args:
        df (Union[pd.DataFrame, pl.DataFrame]): 
            The DataFrame to save.
        save_dir (Union[str, Path]): 
            The directory where the CSV file will be saved.
        filename (str): 
            The CSV filename. The '.csv' extension will be added if missing.
        empty_as_nan (bool):
            If True, converts empty strings to NaN (for pandas) or Null (for polars) before saving.
        verbose (int): 
            Verbosity level for logging.
                - 0: Error level
                - 1: Warning level
                - 2: Info level
                - 3: Detailed process info
    """
    # This check works for both pandas and polars
    if df.shape[0] == 0:
        # Warning instead of error to allow graceful skipping
        _LOGGER.warning(f"Attempting to save an empty DataFrame: '{filename}'. Process Skipped.")
        return
    
    # Create the directory if it doesn't exist
    save_path = make_fullpath(save_dir, make=True, enforce="directory")
    
    # Clean the filename
    filename = sanitize_filename(filename)
    
    # Case-insensitive check to prevent '.CSV.csv'
    if not filename.lower().endswith('.csv'):
        filename += '.csv'
        
    output_path = save_path / filename
        
    # --- Type-specific saving logic ---
    if isinstance(df, pd.DataFrame):
        if empty_as_nan:
            # Transform empty strings to np.nan before saving (ignore object columns that are not strings)
            str_cols = df.select_dtypes(include=['string']).columns
            if not str_cols.empty:
                df_to_save = df.copy()
                df_to_save[str_cols] = df_to_save[str_cols].replace(r'^\s*$', np.nan, regex=True)
            else:
                df_to_save = df
        else:
            df_to_save = df
    elif isinstance(df, pl.DataFrame):
        if empty_as_nan:
            # Transform empty strings to Null
            df_to_save = df.with_columns(
                pl.when(pl.col(pl.String).str.strip_chars() == "")
                .then(None)
                .otherwise(pl.col(pl.String))
                .name.keep()
            )
        else:
            df_to_save = df
    else:
        # This error handles cases where an unsupported type is passed
        _LOGGER.error(f"Unsupported DataFrame type: {type(df)}. Must be pandas or polars.")
        raise TypeError()

    with atomic_output(output_path, overwrite=True) as temporary:
        if isinstance(df_to_save, pd.DataFrame):
            df_to_save.to_csv(temporary, index=False, encoding='utf-8')
        else:
            df_to_save.write_csv(temporary)

        result = _validate_csv(temporary)
        if result.error is not None:
            message = result.error.replace(str(temporary), str(output_path))
            _LOGGER.error(message)
            raise ValueError(message)
    
    if verbose >= 2:
        _LOGGER.info(f"💾 Saved dataset: '{filename}' with shape: {df_to_save.shape}")


def save_dataframe(df: Union[pd.DataFrame, pl.DataFrame], 
                   full_path: Path, 
                   empty_as_nan: bool=True,
                   verbose: int=3) -> None:
    """
    Saves a DataFrame to a specified full path.

    This function is a wrapper for `save_dataframe_filename()`. It takes a
    single `pathlib.Path` object pointing to a `.csv` file.

    Args:
        df (Union[pd.DataFrame, pl.DataFrame]): The pandas or polars DataFrame to save.
        full_path (Path): The complete file path, including the filename and `.csv` extension, where the DataFrame will be saved.
        empty_as_nan (bool): If True, converts empty strings to NaN (for pandas) or Null (for polars) before saving.
        verbose (int): Verbosity level for logging.
            - 0: Error level
            - 1: Warning level
            - 2: Info level
            - 3: Detailed process info
    """
    if not isinstance(full_path, Path) or not full_path.suffix.endswith(".csv"):
        message = 'A path object pointing to a .csv file must be provided.'
        _LOGGER.error(message)
        raise ValueError(message)

    save_dataframe_filename(df=df, 
                            save_dir=full_path.parent,
                            filename=full_path.name,
                            empty_as_nan=empty_as_nan,
                            verbose=verbose)


def save_dataframe_with_schema(
    df: pd.DataFrame,
    full_path: Path,
    schema: "FeatureSchema",
    empty_as_nan: bool = True,
    extra_cols: Optional[list[str]] = None,
    order: Literal["strict", "first", "any"] = "strict",
    verbose: int = 3
) -> None:
    """
    Validates a pandas DataFrame and saves its features in schema order to a CSV file.

    All columns outside the schema are dropped from the saved file unless
    explicitly listed in extra_cols. Include target columns in extra_cols to
    retain them. The input DataFrame is unchanged.

    Args:
        df (pd.DataFrame): The DataFrame to save.
        full_path (Path): Destination path with the .csv extension.
        schema (FeatureSchema): Required features and their output order.
        empty_as_nan (bool): Convert whitespace-only strings to NaN before saving.
        extra_cols (list[str] | None): Additional required columns to keep after
            the features, in the specified order. If None, only features are kept.
        order (Literal["strict", "first", "any"]): For N features, "strict" (default)
            requires the first N columns in schema order. "first" allows any
            permutation of those features in the first N columns. "any" allows
            features in any position.
        verbose (int): Log dropped columns at level 1 and file saving at level 2 or higher.

    Raises:
        ValueError: If the path is invalid, a required column is missing, names
            are invalid or duplicated, or the input violates the selected feature order.
    """
    if not isinstance(full_path, Path) or not full_path.suffix.endswith(".csv"):
        message = 'A path object pointing to a .csv file must be provided.'
        _LOGGER.error(message)
        raise ValueError(message)

    df_to_save = _reorganize_columns_to_schema(
        df=df,
        schema=schema,
        order=order,
        extra_cols=extra_cols,
        drop_unexpected_cols=True,
        verbose=verbose
    )

    save_dataframe_filename(
        df=df_to_save,
        save_dir=full_path.parent,
        filename=full_path.name,
        empty_as_nan=empty_as_nan,
        verbose=verbose
    )
