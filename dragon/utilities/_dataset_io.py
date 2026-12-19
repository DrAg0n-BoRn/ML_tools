import pandas as pd
from pathlib import Path
from typing import Union
from collections.abc import Iterator

from .._dataset_preparation import _iter_target_subsets

from .._core import get_logger
from ..path_manager import make_fullpath, list_csv_paths, sanitize_filename

from ._utility_save_load import load_dataframe, load_dataframe_header, save_dataframe_filename


_LOGGER = get_logger("Dataset Preparation")


__all__ = [
    "distribute_dataset_by_target",
    "train_dataset_orchestrator"
]


def distribute_dataset_by_target(
    df_or_path: Union[pd.DataFrame, str, Path],
    target_columns: list[str],
    verbose: bool = False
) -> Iterator[tuple[str, pd.DataFrame]]:
    """
    Yields one DataFrame per target in source column order.

    Missing target columns are skipped. Each subset drops only rows missing its
    own target and keeps the original index, including rows with missing features.
    A target with no observed values yields an empty DataFrame.

    Parameters:
        df_or_path (pd.DataFrame | str | Path): Source DataFrame or CSV file.
        target_columns (list[str]): Target names to exclude from the features.
        verbose (bool): Whether to print each target name and subset shape.

    Yields:
        The target name and a DataFrame with the features followed by that target.

    Raises:
        ValueError: If any feature or target column name is duplicated.
    """
    if isinstance(df_or_path, (str, Path)):
        df, _ = load_dataframe(df_or_path)
    else:
        df = df_or_path

    for target, subset in _iter_target_subsets(df, target_columns):
        if verbose:
            print(f"Target: '{target}' - Dataframe shape: {subset.shape}")
        yield target, subset


def _plan_dataset_outputs(
    list_of_dirs: list[Union[str, Path]],
    target_columns: list[str],
    safe_mode: bool
) -> list[tuple[Path, dict[str, str]]]:
    """Skip files with invalid headers and check output names for collisions before writing."""
    all_dir_paths: list[Path] = []
    for directory in list_of_dirs:
        dir_path = make_fullpath(directory)
        if not dir_path.is_dir():
            _LOGGER.error(f"'{directory}' is not a directory.")
            raise OSError()
        all_dir_paths.append(dir_path)

    jobs: list[tuple[Path, dict[str, str]]] = []
    destinations: dict[str, Path] = {}
    for df_dir in all_dir_paths:
        prefix = f"{df_dir.name}_" if safe_mode else ""
        for df_name, df_path in list_csv_paths(df_dir).items():
            try:
                header = load_dataframe_header(df_path, verbose=0)
            except Exception as e:
                _LOGGER.error(f"Failed to read the header of '{df_path}': {e}")
                continue

            filenames: dict[str, str] = {}
            for target in header:
                if target not in target_columns:
                    continue
                filename = sanitize_filename(f"{prefix}{target}_{df_name}")
                if not filename.lower().endswith(".csv"):
                    filename += ".csv"
                key = filename.casefold()
                if key in destinations:
                    message = f"Duplicate output '{filename}' for '{destinations[key]}' and '{df_path}'."
                    _LOGGER.error(message)
                    raise ValueError(message)
                destinations[key] = df_path
                filenames[target] = filename
            jobs.append((df_path, filenames))

    return jobs


def train_dataset_orchestrator(list_of_dirs: list[Union[str, Path]],
                               target_columns: list[str],
                               save_dir: Union[str, Path],
                               safe_mode: bool = False):
    """
    Saves single-target CSV datasets from multiple source directories.

    Each file follows the row selection rules of distribute_dataset_by_target().
    Files with invalid headers, including blank or duplicate column names, are logged and skipped.
    Missing target columns and subsets with no observed target values are skipped.
    Duplicate output names raise ValueError before any files are written.

    Parameters:
        list_of_dirs (list[str | Path]): Directories containing source CSV files.
        target_columns (list[str]): Target names to split into separate files.
        save_dir (str | Path): Destination directory for the single-target datasets.
        safe_mode (bool): Prefix each filename with its source directory name.
    """
    jobs = _plan_dataset_outputs(list_of_dirs, target_columns, safe_mode)
    total_saved = 0
    for df_path, filenames in jobs:
        try:
            for target, df in distribute_dataset_by_target(df_path, target_columns, verbose=False):
                if df.empty:
                    continue
                save_dataframe_filename(df=df, save_dir=save_dir, filename=filenames[target])
                total_saved += 1
        except Exception as e:
            _LOGGER.error(f"Failed to process file '{df_path}'. Reason: {e}")

    _LOGGER.info(f"{total_saved} single-target datasets were created.")
