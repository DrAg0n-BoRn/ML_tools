import pandas as pd
import numpy as np
from typing import Union, Optional, Literal
from pathlib import Path
from scipy.stats import wasserstein_distance, ks_2samp

from ..schema._feature_schema import FeatureSchema
from ..schema._schema_validation import _resolve_schema_columns
from ..utilities import load_dataframe, save_dataframe_filename
from ..data_exploration import plot_value_distributions_multi, show_null_columns

from .._core import get_logger
from ..path_manager import make_fullpath


_LOGGER = get_logger("Imputation Evaluator")


__all__ = ["DragonImputationEvaluator"]


def _load_evaluation_frame(data: Union[pd.DataFrame, Path, str], name: str) -> pd.DataFrame:
    """Copy a DataFrame or check the original CSV header before pandas renames duplicates."""
    if isinstance(data, pd.DataFrame):
        return data.copy()

    path = make_fullpath(data, enforce="file")
    header = pd.read_csv(path, header=None, nrows=1, dtype=str, na_filter=False).iloc[0]
    duplicates = header[header.duplicated()].unique().tolist()
    if duplicates:
        message = f"Duplicate column names in {name} CSV header '{path.name}': {duplicates}"
        _LOGGER.error(message)
        raise ValueError(message)

    frame, _ = load_dataframe(path, kind="pandas", verbose=False)
    return frame


class DragonImputationEvaluator:
    """
    Compares original and imputed values using the original column order.
    Both inputs must have the same unique columns and identical row indices
    in the same order. The evaluator never reorders rows.
    """
    def __init__(
        self,
        df_original: Union[pd.DataFrame, Path, str],
        df_imputed: Union[pd.DataFrame, Path, str],
        categorical_schema: Union[FeatureSchema, list[int], list[str], None] = None
    ):
        """
        Aligns the imputed columns and identifies missing values in the original data.
        Both CSV headers are checked for duplicates before pandas can rename them.
        CSV rows are compared by position, so the files must have the same row order.

        Args:
            df_original (pd.DataFrame | Path | str): Original DataFrame or CSV with missing values.
            df_imputed (pd.DataFrame | Path | str): Imputed DataFrame or CSV containing
                exactly the original columns in any order.
            categorical_schema (FeatureSchema | list[int] | list[str] | None):
                - FeatureSchema object (only its categorical features are required)
                - list of column positions in df_original
                - list of categorical column names
                - None (if no categorical columns are present)

        Raises:
            ValueError: If columns are missing, unexpected or duplicated, row indices
                differ, or a declared categorical name or position is unavailable.
            TypeError: If categorical_schema has an unsupported type or mixes names and positions.
        """
        self.df_original = _load_evaluation_frame(df_original, "original")
        self.df_imputed = _load_evaluation_frame(df_imputed, "imputed")

        # 1. Validate both inputs against the original columns.
        original_cols = self.df_original.columns
        imputed_cols = self.df_imputed.columns
        result = _resolve_schema_columns(imputed_cols.to_list(), original_cols.to_list(), order="any")
        if result.duplicate_cols:
            message = f"Duplicate column names in the original or imputed DataFrame: {result.duplicate_cols}"
            _LOGGER.error(message)
            raise ValueError(message)

        if result.missing_cols or result.unexpected_cols:
            message = ("Imputed DataFrame columns differ from the original. "
                       f"Missing: {result.missing_cols}. Unexpected: {result.unexpected_cols}.")
            _LOGGER.error(message)
            raise ValueError(message)

        if not result.ordered_cols:
            # The schema helper expects named features. Pandas also permits integer labels.
            if (not original_cols.is_unique or not imputed_cols.is_unique
                    or len(original_cols) != len(imputed_cols) or not original_cols.isin(imputed_cols).all()):
                message = "Original and imputed DataFrames must have the same unique column labels."
                _LOGGER.error(message)
                raise ValueError(message)

        if not self.df_original.index.equals(self.df_imputed.index):
            message = "Original and imputed DataFrames must have the same row indices in the same order."
            _LOGGER.error(message)
            raise ValueError(message)

        if not original_cols.equals(imputed_cols):
            self.df_imputed = self.df_imputed.reindex(columns=original_cols)
        
        # report loaded DataFrame shapes
        _LOGGER.info(f"Loaded DataFrames:\n\t- Original DataFrame shape: {self.df_original.shape}\n\t- Imputed DataFrame shape: {self.df_imputed.shape}")

        # 2. Parse Categorical Schema and Categorical Features
        self.categorical_cols = self._validate_schema(categorical_schema)
        self.continuous_cols = [
            c for c in self.df_original.columns if c not in self.categorical_cols
        ]

        # 3. State Tracking
        # Boolean mask where True indicates a missing value in the original data
        self.missing_mask = self.df_original.isnull()
        
        # Identify columns that actually had missing values imputed
        self.imputed_cols: list[str] = self.missing_mask.columns[self.missing_mask.any()].tolist()

    def _validate_schema(self, cat_schema: Union[FeatureSchema, list[int], list[str], None]) -> list[str]:
        """
        Resolves categorical names or positions against the original columns.
        Missing categorical columns raise ValueError. Non-integer imputed categories trigger a warning.
        """
        cols = self.df_original.columns.tolist()
        
        if cat_schema is None:
            return []
            
        categorical_names = []
        
        # Handle FeatureSchema object
        if isinstance(cat_schema, FeatureSchema):
            categorical_names = list(cat_schema.categorical_feature_names)
            
        # Handle lists (integers or strings)
        elif isinstance(cat_schema, list):
            if len(cat_schema) == 0:
                return []
            
            if all(isinstance(x, int) for x in cat_schema):
                try:
                    categorical_names: list[str] = [cols[i] for i in cat_schema] # type: ignore
                except IndexError as e:
                    message = "One or more column indices in 'categorical_schema' are out of bounds."
                    _LOGGER.error(message)
                    raise ValueError(message) from e
                    
            elif all(isinstance(x, str) for x in cat_schema):
                categorical_names: list[str] = cat_schema  # type: ignore
            else:
                _LOGGER.error("Categorical schema list must contain either all integers or all strings.")
                raise TypeError()
        else:
            _LOGGER.error("Categorical schema must be a FeatureSchema, list of ints, list of strings, or None.")
            raise TypeError()

        missing_cols = [name for name in categorical_names if name not in self.df_original.columns]
        if missing_cols:
            message = f"Categorical columns declared in 'categorical_schema' not found in the data: {missing_cols}"
            _LOGGER.error(message)
            raise ValueError(message)

        # Validation: check if categorical columns in imputed df are integers where expected
        for cat_col in categorical_names:
            if not pd.api.types.is_integer_dtype(self.df_imputed[cat_col]):
                _LOGGER.warning(
                    f"Categorical column '{cat_col}' in imputed DataFrame is not an integer type. "
                    f"Current type: {self.df_imputed[cat_col].dtype}. Consider rounding/casting."
                )

        return categorical_names

    def plot_missing_overview(
        self,
        save_dir: Union[str, Path],
        plot_filename: str = "Original Dataset",
        use_all_columns: bool = False,
        round_digits: int = 2
    ) -> pd.DataFrame:
        """
        Plots and summarizes the missing data profile of the original dataset.
        
        Args:
            save_dir (Union[str, Path]): Directory to save the plot.
            plot_filename (str): Title for the plot, also used for the saved plot filename.
            use_all_columns (bool): If True, include all columns in the summary; otherwise, only columns with missing values.
            round_digits (int): Number of decimal places to round percentages in the summary.
        
        Returns:
            pd.DataFrame: A DataFrame summarizing missing values in each column.
        
        """
        return show_null_columns(
            df=self.df_original,
            round_digits=round_digits,
            plot_to_dir=save_dir,
            plot_filename=plot_filename,
            use_all_columns=use_all_columns
        )

    def plot_overall_distributions(
        self,
        save_dir: Union[str, Path],
        columns: Optional[list[str]] = None,
        only_imputed_columns: bool = True,
        max_categories: int = 20,
        font_scaling: float = 1.5,
        mode: Literal["count", "percentage"] = "percentage",
        palette: str = "tab10"
    ) -> None:
        """
        Compares the total distribution of original data against the full imputed dataset.
        
        Args:
            save_dir (str | Path): Directory path to save the plots.
            columns (list[str] | None): Specific columns to plot. If None, all columns are considered. Overrides `only_imputed_columns` if provided.
            only_imputed_columns (bool): If True, only columns that had missing values imputed will be plotted.
            max_categories (int): The maximum number of unique categories a categorical feature can have to be plotted.
            font_scaling (float): Scaling factor for all fonts in the generated plots.
            mode (Literal["count", "percentage"]): Whether to plot absolute counts or relative percentages.
            palette (str): The name of the matplotlib/seaborn color palette to use for differentiating categories.
        
        <br>
    
        ### [Seaborn Color Palettes](https://www.practicalpythonfordatascience.com/ap_seaborn_palette)
        """
        target_cols = self._get_target_columns(columns, only_imputed_columns)
        if not target_cols:
            _LOGGER.warning("No columns to plot for overall distribution comparison.")
            return

        named_dfs = {
            "Original": self.df_original[target_cols],
            "Imputed": self.df_imputed[target_cols]
        }

        plot_value_distributions_multi(
            named_dataframes=named_dfs,
            save_dir=save_dir,
            max_categories=max_categories,
            font_scaling=font_scaling,
            mode=mode,
            palette=palette
        )

    def plot_imputed_vs_observed(
        self,
        save_dir: Union[str, Path],
        columns: Optional[list[str]] = None,
        max_categories: int = 20,
        font_scaling: float = 1.5,
        mode: Literal["count", "percentage"] = "percentage",
        palette: str = "tab10"
    ) -> None:
        """
        Compares the observed (naturally present) values against the newly imputed 
        (synthesized) values exclusively.
        
        Args:
            save_dir (str | Path): Directory path to save the plots.
            columns (list[str] | None): Specific columns to plot. If None, all columns with missing values are considered.
            max_categories (int): The maximum number of unique categories a categorical feature can have to be plotted.
            font_scaling (float): Scaling factor for all fonts in the generated plots.
            mode (Literal["count", "percentage"]): Whether to plot absolute counts or relative percentages.
            palette (str): The name of the matplotlib/seaborn color palette to use for differentiating categories.
        
        <br>
        
        ### [Seaborn Color Palettes](https://www.practicalpythonfordatascience.com/ap_seaborn_palette)
        """
        target_cols = self._get_target_columns(columns, only_imputed_columns=True)
        if not target_cols:
            _LOGGER.warning("No columns with missing values found to compare observed vs imputed.")
            return

        # df_original naturally contains only the observed values
        df_observed = self.df_original[target_cols]
        
        # Mask df_imputed to keep only the values that were originally missing
        df_imputed_only = self.df_imputed[target_cols].where(self.missing_mask[target_cols], np.nan)

        named_dfs = {
            "Observed": df_observed,
            "Imputed Values Only": df_imputed_only
        }

        plot_value_distributions_multi(
            named_dataframes=named_dfs,
            save_dir=save_dir,
            max_categories=max_categories,
            font_scaling=font_scaling,
            mode=mode,
            palette=palette
        )

    def _get_target_columns(
        self, 
        columns: Optional[list[str]], 
        only_imputed_columns: bool
    ) -> list[str]:
        """
        Helper method to resolve which columns should be included in plotting.
        """
        if columns is not None:
            invalid_cols = [c for c in columns if c not in self.df_original.columns]
            if invalid_cols:
                _LOGGER.error(f"Columns not found in DataFrame: {invalid_cols}")
                raise ValueError()
            return columns
            
        if only_imputed_columns:
            return self.imputed_cols
            
        return self.df_original.columns.tolist()
    
    def evaluate_continuous(self, save_dir: Union[Path, str]) -> pd.DataFrame:
        """
        Calculates distribution and statistical metrics comparing the observed 
        values against the imputed values for continuous columns.
        
        Args:
            save_dir (Union[Path, str]): Directory to save the metrics DataFrame as a CSV file.
        
        Returns:
            pd.DataFrame: A DataFrame containing metrics for each continuous feature.
        """
        metrics = []
        target_cols = [c for c in self.imputed_cols if c in self.continuous_cols]
        
        columns = [
            "Feature", "Observed Mean", "Imputed Mean", "Mean Shift",
            "Observed Std", "Imputed Std", "Std Shift",
            "Wasserstein Distance", "KS Statistic", "KS p-value"
        ]
        if not target_cols:
            _LOGGER.warning("No continuous columns with missing values found for metric calculation. Returning empty DataFrame.")
            return pd.DataFrame(columns=columns).set_index("Feature")
        
        for col in target_cols:
            obs_vals = self.df_original[col].dropna()
            imp_vals = self.df_imputed.loc[self.missing_mask[col], col].dropna()

            if obs_vals.empty or imp_vals.empty:
                missing = "observed" if obs_vals.empty else "imputed"
                _LOGGER.warning(f"Skipping '{col}': no {missing} values available for comparison.")
                continue
                
            obs_mean, imp_mean = obs_vals.mean(), imp_vals.mean()
            obs_std, imp_std = obs_vals.std(), imp_vals.std()
            
            # Wasserstein Distance (Earth Mover's Distance)
            wd = wasserstein_distance(obs_vals, imp_vals)
            
            # Kolmogorov-Smirnov Test (Distribution similarity)
            ks_stat, p_value = ks_2samp(obs_vals, imp_vals)
            
            metrics.append({
                "Feature": col,
                "Observed Mean": obs_mean,
                "Imputed Mean": imp_mean,
                "Mean Shift": abs(obs_mean - imp_mean),
                "Observed Std": obs_std,
                "Imputed Std": imp_std,
                "Std Shift": abs(obs_std - imp_std),
                "Wasserstein Distance": wd,
                "KS Statistic": ks_stat,
                "KS p-value": p_value
            })
        
        df_metrics = pd.DataFrame(metrics, columns=columns)
        if df_metrics.empty:
            return df_metrics.set_index("Feature")
        
        try:
            save_dataframe_filename(
                df=df_metrics,
                save_dir=save_dir,
                filename="continuous_metrics_imputation.csv",
                verbose=1
            )
        except Exception as e:
            _LOGGER.error(f"Failed to save continuous metrics DataFrame: {e}")
        else:
            _LOGGER.info(f"Continuous metrics DataFrame saved successfully to '{save_dir}'.")
            
        return df_metrics.set_index("Feature")

    def evaluate_categorical(self, save_dir: Union[Path, str]) -> pd.DataFrame:
        """
        Calculates distribution metrics comparing the observed values against 
        the imputed values for categorical columns.
        
        Args:
            save_dir (Union[Path, str]): Directory to save the metrics DataFrame as a CSV file.
        
        Returns:
            pd.DataFrame: A DataFrame containing metrics for each categorical feature.
        """
        metrics = []
        target_cols = [c for c in self.imputed_cols if c in self.categorical_cols]
        
        columns = [
            "Feature", "Total Categories", "Total Variation Distance"
        ]
        if not target_cols:
            _LOGGER.warning("No categorical columns with missing values found for metric calculation. Returning empty DataFrame.")
            return pd.DataFrame(columns=columns).set_index("Feature")
        
        for col in target_cols:
            obs_vals = self.df_original[col].dropna()
            imp_vals = self.df_imputed.loc[self.missing_mask[col], col].dropna()

            if obs_vals.empty or imp_vals.empty:
                missing = "observed" if obs_vals.empty else "imputed"
                _LOGGER.warning(f"Skipping '{col}': no {missing} values available for comparison.")
                continue
                
            obs_freq = obs_vals.value_counts(normalize=True)
            imp_freq = imp_vals.value_counts(normalize=True)
            
            # Align indices using pandas native align method
            obs_freq, imp_freq = obs_freq.align(imp_freq, fill_value=0)
            
            # Total Variation Distance (TVD)
            tvd = 0.5 * np.sum(np.abs(obs_freq - imp_freq))
            
            metrics.append({
                "Feature": col,
                "Total Categories": len(obs_freq),
                "Total Variation Distance": tvd
            })
        
        df_metrics = pd.DataFrame(metrics, columns=columns)
        if df_metrics.empty:
            return df_metrics.set_index("Feature")
        
        try:
            save_dataframe_filename(
                df=df_metrics,
                save_dir=save_dir,
                filename="categorical_metrics_imputation.csv",
                verbose=1
            )
        except Exception as e:
            _LOGGER.error(f"Failed to save categorical metrics DataFrame: {e}")
        else:
            _LOGGER.info(f"Categorical metrics DataFrame saved successfully to '{save_dir}'.")
            
        return df_metrics.set_index("Feature")

    def __repr__(self) -> str:
        """Returns a concise string representation of the evaluator's state."""
        total_cols = len(self.df_original.columns)
        n_imputed = len(self.imputed_cols)
        n_cat = len(self.categorical_cols)
        n_cont = len(self.continuous_cols)
        return (
            f"DragonImputationEvaluator("
            f"total_features={total_cols}, "
            f"imputed_features={n_imputed}, "
            f"continuous={n_cont}, "
            f"categorical={n_cat})"
        )
