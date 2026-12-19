import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path
from typing import Literal, Union, Optional, overload

from ..schema import FeatureSchema
from ..schema._schema_validation import _reorganize_columns_to_schema

from ..path_manager import make_fullpath, sanitize_filename
from .._core import get_logger
from .._helpers import atomic_output


_LOGGER = get_logger("Parquet Save/Load")


__all__ = [
    "load_parquet_dataframe",
    "load_parquet_header",
    "load_parquet_with_schema",
    "save_parquet_dataframe_filename",
    "save_parquet_dataframe",
    "save_parquet_with_schema"
]


# Overload 1: When kind='pandas'
@overload
def load_parquet_dataframe(
    df_path: Union[str, Path], 
    use_columns: Optional[list[str]] = None, 
    kind: Literal["pandas"] = "pandas",
    empty_as_nan: bool = True,
    verbose: bool = True
) -> tuple[pd.DataFrame, str]:
    ...

# Polars with use_columns supplied, including a positional kind.
@overload
def load_parquet_dataframe(
    df_path: Union[str, Path],
    use_columns: Optional[list[str]],
    kind: Literal["polars"],
    empty_as_nan: bool = True,
    verbose: bool = True
) -> tuple[pl.DataFrame, str]:
    ...

# When use_columns is omitted, kind must be supplied by name.
@overload
def load_parquet_dataframe(
    df_path: Union[str, Path],
    *,
    kind: Literal["polars"],
    empty_as_nan: bool = True,
    verbose: bool = True
) -> tuple[pl.DataFrame, str]:
    ...

def load_parquet_dataframe(
    df_path: Union[str, Path], 
    use_columns: Optional[list[str]] = None,
    kind: Literal["pandas", "polars"] = "pandas",
    empty_as_nan: bool = True,
    verbose: bool = True
) -> Union[tuple[pd.DataFrame, str], tuple[pl.DataFrame, str]]:
    """
    Load a Parquet file into a DataFrame and extract its base name.

    Can load data as either a pandas or a polars DataFrame.

    Args:
        df_path (str, Path): 
            The path to the Parquet file.
        use_columns (list[str] | None):
            If provided, only these columns will be loaded from the Parquet file.
        kind ("pandas", "polars"): 
            The type of DataFrame to load. Defaults to "pandas".
        empty_as_nan (bool):
            If True, converts empty strings to NaN (for pandas) or Null (for polars).
        verbose (bool):
            If True, logs the loading process and the resulting shape.

    Returns:
        (Tuple[DataFrame, str]):
            A tuple containing the loaded DataFrame (either pandas or polars)
            and the base name of the file (without extension).
            
    Raises:
        FileNotFoundError: If the file does not exist at the given path.
        ValueError: If the DataFrame is empty or an invalid 'kind' is provided.
        TypeError: If the loaded object is not of the expected DataFrame type.
    """
    path = make_fullpath(df_path, enforce="file")
    df_name = path.stem

    try:
        if kind == "pandas":
            df_pandas = pd.read_parquet(path, engine='pyarrow', columns=use_columns)
            if not isinstance(df_pandas, pd.DataFrame):
                _LOGGER.error(f"Loaded object is not a pandas DataFrame. Got type: {type(df_pandas)}")
                raise TypeError()
                
            if empty_as_nan:
                # Replace empty strings in string columns with NaN, object dtype columns are not considered for safe replacement in parquet.
                str_cols = df_pandas.select_dtypes(include=['string']).columns
                if not str_cols.empty:
                    df_pandas[str_cols] = df_pandas[str_cols].replace(r'^\s*$', np.nan, regex=True)
                    
            df = df_pandas

        elif kind == "polars":
            df_polars = pl.read_parquet(path, columns=use_columns)
            
            if empty_as_nan:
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

    if df.shape[0] == 0:
        message = f"DataFrame '{df_name}' loaded from '{path}' is empty."
        _LOGGER.error(message)
        raise ValueError(message)

    if verbose:
        _LOGGER.info(f"💾 Loaded {kind.upper()} parquet dataset: '{df_name}' with shape: {df.shape}")
    
    return df, df_name # type: ignore


def load_parquet_header(df_path: Union[str, Path], verbose: int = 3) -> tuple[str, ...]:
    """
    Loads the header of a Parquet file and returns the column names as a tuple of strings.
    
    Args:
        df_path (str, Path): The path to the Parquet file.
        verbose (int): Logs the loaded header information.

    Returns:
        tuple[str, ...]: A tuple of column names.
    """
    path = make_fullpath(df_path, enforce="file")
    try:
        # Polars lazy scanning is extremely fast for reading just the schema from the metadata
        header_tuple = tuple(pl.scan_parquet(path).columns)
    except Exception as e:
        _LOGGER.error(f"Failed to load header from '{path}': {e}")
        raise
    
    if not header_tuple:
        if verbose >= 1:
            _LOGGER.warning(f"No columns found in the Parquet file '{path}'. The header is empty.")
        return tuple()
    
    if verbose >= 3:
        header_str = '\n\t'.join(header_tuple)
        _LOGGER.info(f"📃 Loaded header with {len(header_tuple)} columns from '{path}':\n\t{header_str}")
    elif verbose >= 2:
        _LOGGER.info(f"📃 Loaded header with {len(header_tuple)} columns.")
    
    return header_tuple


def load_parquet_with_schema(
    df_path: Union[str, Path],
    schema: "FeatureSchema",
    empty_as_nan: bool = True,
    extra_cols: Optional[list[str]] = None,
    order: Literal["strict", "first", "any"] = "strict",
    verbose: int = 3
) -> tuple[pd.DataFrame, str]:
    """
    Loads a Parquet file and returns its features in schema order.

    All columns outside the schema are dropped unless explicitly listed in
    extra_cols. Include target columns in extra_cols to retain them.

    Args:
        df_path (str | Path): Path to the Parquet file.
        schema (FeatureSchema): Required features and their output order.
        empty_as_nan (bool): Convert whitespace-only strings to NaN.
        order (Literal["strict", "first", "any"]): For N features, "strict" (default)
            requires the first N columns in schema order. "first" allows any
            permutation of those features in the first N columns. "any" allows
            features in any position.
        extra_cols (list[str] | None): Additional required columns to keep after
            the features, in the specified order. If None, only features are kept.
        verbose (int): Log dropped columns at level 1 and file loading at level 2 or higher.

    Returns:
        tuple[pd.DataFrame, str]: The selected columns and the file stem.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a required column is missing, names are invalid or
            duplicated, or the input violates the selected feature order.
    """
    try:
        df, df_name = load_parquet_dataframe(
            df_path=df_path,
            use_columns=None,
            kind="pandas",
            empty_as_nan=empty_as_nan,
            verbose=verbose >= 2
        )
    except Exception as e:
        _LOGGER.error(f"Failed during initial load for schema validation: {e}")
        raise

    df_validated = _reorganize_columns_to_schema(
        df=df,
        schema=schema,
        order=order,
        extra_cols=extra_cols,
        drop_unexpected_cols=True,
        verbose=verbose
    )
    return df_validated, df_name


def save_parquet_dataframe_filename(
    df: Union[pd.DataFrame, pl.DataFrame], 
    save_dir: Union[str, Path], 
    filename: str, 
    empty_as_nan: bool = True,
    verbose: int = 3
) -> None:
    """
    Saves a pandas or polars DataFrame to a Parquet file.

    Args:
        df (Union[pd.DataFrame, pl.DataFrame]): 
            The DataFrame to save.
        save_dir (Union[str, Path]): 
            The directory where the Parquet file will be saved.
        filename (str): 
            The Parquet filename. The '.parquet' extension will be added if missing.
        empty_as_nan (bool):
            If True, converts empty strings to NaN (for pandas) or Null (for polars) before saving.
        verbose (int): 
            Verbosity level for logging.
                - 0: Error level
                - 1: Warning level
                - 2: Info level
                - 3: Detailed process info
    """
    if df.shape[0] == 0:
        _LOGGER.warning(f"Attempting to save an empty DataFrame: '{filename}'. Process Skipped.")
        return
    
    save_path = make_fullpath(save_dir, make=True, enforce="directory")
    filename = sanitize_filename(filename)
    
    if not filename.lower().endswith('.parquet'):
        filename += '.parquet'
        
    output_path = save_path / filename
        
    if isinstance(df, pd.DataFrame):
        if empty_as_nan:
            # Replace empty strings in string columns with NaN before saving, object dtype columns are not considered for safe replacement in parquet.
            str_cols = df.select_dtypes(include=['string']).columns
            if not str_cols.empty:
                df_to_save = df.copy()
                df_to_save[str_cols] = df_to_save[str_cols].replace(r'^\s*$', np.nan, regex=True)
            else:
                df_to_save = df
        else:
            df_to_save = df
            
        with atomic_output(output_path, overwrite=True) as temporary:
            df_to_save.to_parquet(temporary, engine='pyarrow', index=False)
        
    elif isinstance(df, pl.DataFrame):
        if empty_as_nan:
            df_to_save = df.with_columns(
                pl.when(pl.col(pl.String).str.strip_chars() == "")
                .then(None)
                .otherwise(pl.col(pl.String))
                .name.keep()
            )
        else:
            df_to_save = df
            
        with atomic_output(output_path, overwrite=True) as temporary:
            df_to_save.write_parquet(temporary)
        
    else:
        _LOGGER.error(f"Unsupported DataFrame type: {type(df)}. Must be pandas or polars.")
        raise TypeError()
    
    if verbose >= 2:
        _LOGGER.info(f"💾 Saved parquet dataset: '{filename}' with shape: {df_to_save.shape}")


def save_parquet_dataframe(
    df: Union[pd.DataFrame, pl.DataFrame], 
    full_path: Path, 
    empty_as_nan: bool = True,
    verbose: int = 3
) -> None:
    """
    Saves a DataFrame to a specified full path.

    This function is a wrapper for `save_parquet_dataframe_filename()`. It takes a
    single `pathlib.Path` object pointing to a `.parquet` file.

    Args:
        df (Union[pd.DataFrame, pl.DataFrame]): The pandas or polars DataFrame to save.
        full_path (Path): The complete file path, including the filename and `.parquet` extension, where the DataFrame will be saved.
        empty_as_nan (bool): If True, converts empty strings to NaN (for pandas) or Null (for polars) before saving.
        verbose (int): Verbosity level for logging.
            - 0: Error level
            - 1: Warning level
            - 2: Info level
            - 3: Detailed process info
    """
    if not isinstance(full_path, Path) or not full_path.suffix.endswith(".parquet"):
        message = 'A path object pointing to a .parquet file must be provided.'
        _LOGGER.error(message)
        raise ValueError(message)

    save_parquet_dataframe_filename(
        df=df, 
        save_dir=full_path.parent,
        filename=full_path.name,
        empty_as_nan=empty_as_nan,
        verbose=verbose
    )


def save_parquet_with_schema(
    df: pd.DataFrame,
    full_path: Path,
    schema: "FeatureSchema",
    empty_as_nan: bool = True,
    extra_cols: Optional[list[str]] = None,
    order: Literal["strict", "first", "any"] = "strict",
    verbose: int = 3,
) -> None:
    """
    Validates a pandas DataFrame and saves its features in schema order to a Parquet file.

    All columns outside the schema are dropped from the saved file unless
    explicitly listed in extra_cols. Include target columns in extra_cols to
    retain them. The input DataFrame is unchanged.

    Args:
        df (pd.DataFrame): The DataFrame to save.
        full_path (Path): Destination path with the .parquet extension.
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
    if not isinstance(full_path, Path) or not full_path.suffix.endswith(".parquet"):
        message = 'A path object pointing to a .parquet file must be provided.'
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

    save_parquet_dataframe_filename(
        df=df_to_save,
        save_dir=full_path.parent,
        filename=full_path.name,
        empty_as_nan=empty_as_nan,
        verbose=verbose
    )
