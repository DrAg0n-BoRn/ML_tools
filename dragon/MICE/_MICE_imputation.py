import pandas as pd
from pathlib import Path
from typing import Optional, Union

from ..utilities import load_dataframe
from ..math_utilities import threshold_binary_values

from ..path_manager import make_fullpath, list_csv_paths
from .._core import get_logger

from ._kernel import _complete_datasets
from ._dragon_mice import (
    _save_imputed_datasets,
    get_convergence_diagnostic,
    get_imputed_distributions,
)

_LOGGER = get_logger("MICE")


__all__ = [
    "apply_mice",
    "run_mice_pipeline",
]


def apply_mice(df: pd.DataFrame, df_name: str, binary_columns: Optional[list[str]]=None, resulting_datasets: int=1, iterations: int=20, random_state: int=101):
    
    valid_columns = []
    for name in binary_columns or []:
        if name in df.columns:
            valid_columns.append(name)
        else:
            _LOGGER.warning(f"Binary column '{name}' is missing from the dataset.")

    def _threshold_columns(imputed_df: pd.DataFrame) -> pd.DataFrame:
        for name in valid_columns:
            imputed_df[name] = threshold_binary_values(imputed_df[name])
        return imputed_df

    _LOGGER.info("MICE imputation running...")
    return _complete_datasets(df, df_name, resulting_datasets, iterations, random_state, _threshold_columns)


def _get_na_column_names(df: pd.DataFrame):
    return [col for col in df.columns if df[col].isna().any()]


def run_mice_pipeline(df_path_or_dir: Union[str,Path], target_columns: list[str], 
                      save_datasets_dir: Union[str,Path], save_metrics_dir: Union[str,Path], 
                      binary_columns: Optional[list[str]]=None,
                      resulting_datasets: int=1, 
                      iterations: int=20, 
                      random_state: int=101):
    """
    DEPRECATED: Use DragonMICE class instead.
    
    Call functions in sequence for each dataset in the provided path or directory:
        1. Load dataframe
        2. Apply MICE
        3. Save imputed dataset(s)
        4. Save convergence metrics
        5. Save distribution metrics
        
    Target columns must be skipped from the imputation. Binary columns will be thresholded after imputation.
    """
    # Check paths
    save_datasets_path = make_fullpath(save_datasets_dir, make=True)
    save_metrics_path = make_fullpath(save_metrics_dir, make=True)
    
    input_path = make_fullpath(df_path_or_dir)
    if input_path.is_file():
        all_file_paths = [input_path]
    else:
        all_file_paths = list(list_csv_paths(input_path, raise_on_empty=True).values())
    
    for df_path in all_file_paths:
        df: pd.DataFrame
        df, df_name = load_dataframe(df_path=df_path, kind="pandas") # type: ignore
        
        df, df_targets = _skip_targets(df, target_columns)
        
        kernel, imputed_datasets, imputed_dataset_names = apply_mice(df=df, df_name=df_name, binary_columns=binary_columns, resulting_datasets=resulting_datasets, iterations=iterations, random_state=random_state)
        
        _save_imputed_datasets(save_dir=save_datasets_path, imputed_datasets=imputed_datasets, df_targets=df_targets, imputed_dataset_names=imputed_dataset_names)
        
        imputed_column_names = _get_na_column_names(df=df)
        
        get_convergence_diagnostic(kernel=kernel, imputed_dataset_names=imputed_dataset_names, column_names=imputed_column_names, root_dir=save_metrics_path)
        
        get_imputed_distributions(kernel=kernel, df_name=df_name, root_dir=save_metrics_path, column_names=imputed_column_names)


def _skip_targets(df: pd.DataFrame, target_cols: list[str]):
    valid_targets = [col for col in target_cols if col in df.columns]
    df_targets = df[valid_targets]
    df_feats = df.drop(columns=valid_targets)
    return df_feats, df_targets

