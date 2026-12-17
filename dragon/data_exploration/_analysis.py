import pandas as pd
from typing import Optional, Union
from pathlib import Path
import numpy as np
import re
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker

from ..path_manager import make_fullpath, sanitize_filename
from .._core import get_logger


_LOGGER = get_logger("Data Exploration: Analysis")


__all__ = [
    "summarize_dataframe",
    "match_and_filter_columns_by_regex",
    "check_class_balance",
]


def summarize_dataframe(df: pd.DataFrame, round_digits: int = 2):
    """
    Returns a summary DataFrame with data types, non-null counts, number of unique values,
    missing value percentage, and basic statistics for each column.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        round_digits (int): Decimal places to round numerical statistics.

    Returns:
        pd.DataFrame: Summary table.
    """
    summary = pd.DataFrame({
        'Data Type': df.dtypes,
        'Completeness %': (df.notnull().mean() * 100).round(2), # type: ignore
        'Unique Values': df.nunique(),
        # 'Missing %': (df.isnull().mean() * 100).round(2)
    })

    # For numeric columns, add summary statistics
    numeric_cols = df.select_dtypes(include='number').columns
    if not numeric_cols.empty:
        stats = df[numeric_cols].describe(percentiles=[.10, .25, .50, .70, .80, .90])
        
        summary_numeric = stats.T[
            ['mean', 'std', 'min', '10%', '25%', '50%', '70%', '80%', '90%', 'max']
        ].round(round_digits)
        summary = summary.join(summary_numeric, how='left')

    print(f"DataFrame Shape: {df.shape}")
    return summary


def match_and_filter_columns_by_regex(
    df: pd.DataFrame,
    pattern: str,
    case_sensitive: bool = False,
    escape_pattern: bool = False
) -> tuple[pd.DataFrame, list[str]]:
    """
    Return a tuple of (filtered DataFrame, matched column names) based on a regex pattern.

    Parameters:
        df (pd.DataFrame): The DataFrame to search.
        pattern (str): The regex pattern to match column names (use a raw string).
        case_sensitive (bool): Whether matching is case-sensitive.
        escape_pattern (bool): If True, the pattern is escaped with `re.escape()` to treat it literally.

    Returns:
        (Tuple[pd.DataFrame, list[str]]): A DataFrame filtered to matched columns, and a list of matching column names.
    """
    if escape_pattern:
        pattern = re.escape(pattern)

    mask = df.columns.str.contains(pattern, case=case_sensitive, regex=True)
    matched_columns = df.columns[mask].to_list()
    filtered_df = df.loc[:, mask]
    
    _LOGGER.info(f"{len(matched_columns)} columns match the regex pattern '{pattern}'.")
    
    # if filtered df is a series, convert to dataframe
    if isinstance(filtered_df, pd.Series):
        filtered_df = filtered_df.to_frame()

    return filtered_df, matched_columns


def check_class_balance(
    df: pd.DataFrame,
    target: Union[str, list[str]],
    plot_to_dir: Optional[Union[str, Path]] = None,
    color: str = 'lightgreen',
) -> pd.DataFrame:
    """
    Analyzes the class balance for classification targets.

    Handles two cases:
    1. Single Column (Binary/Multi-class): Calculates frequency of each unique value.
    2. List of Columns (Multi-label Binary): Calculates the frequency of positive values (1) per column.

    Args:
        df (pd.DataFrame): The input DataFrame.
        target (str | list[str]): The target column name (for single/multi-class classification) 
                                  or list of column names (for multi-label-binary classification).
        plot_to_dir (str | Path | None): Directory to save the balance plot.
        color (str): Matplotlib color for the bars in the plot.

    Returns:
        pd.DataFrame: Summary table of counts and percentages.
    """
    # Early fail for empty DataFrame and handle list of targets with only one item
    if df.empty:
        _LOGGER.error("Input DataFrame is empty.")
        raise ValueError()
    
    # validate matplotlib color
    if not mcolors.is_color_like(color):
        _LOGGER.error(f"Invalid color '{color}' provided for plotting.")
        raise ValueError()
    
    if isinstance(target, list):
        if len(target) == 0:
            _LOGGER.error("Target list is empty.")
            raise ValueError()
        elif len(target) == 1:
            target = target[0]  # Simplify to single column case
    
    # Early validation for missing columns and type checking
    if isinstance(target, str):
        if target not in df.columns:
            _LOGGER.error(f"Target column '{target}' not found in DataFrame.")
            raise ValueError()
    elif isinstance(target, list):
        missing_cols = [t for t in target if t not in df.columns]
        if missing_cols:
            _LOGGER.error(f"Target columns not found: {missing_cols}")
            raise ValueError()
    else:
        _LOGGER.error("Target must be a string or a list of strings.")
        raise TypeError()

    # Case 1: Single Target (Binary or Multi-class)
    if isinstance(target, str):
        # Calculate stats
        counts = df[target].value_counts(dropna=False).sort_index()
        percents = df[target].value_counts(normalize=True, dropna=False).sort_index() * 100
        
        summary = pd.DataFrame({
            'Count': counts,
            'Percentage': percents.round(2)
        })
        summary.index.name = "Class"
        
        # Plotting
        if plot_to_dir:
            try:
                save_path = make_fullpath(plot_to_dir, make=True, enforce="directory")
                
                plt.figure(figsize=(10, 6))
                # Convert index to str to handle numeric classes cleanly on x-axis
                x_labels = summary.index.astype(str)
                bars = plt.bar(x_labels, summary['Count'], color=color, edgecolor='black', alpha=0.7)
                
                plt.title(f"Class Balance: {target}")
                plt.xlabel("")
                plt.ylabel("Count")
                
                plt.gca().yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
                
                plt.grid(axis='y', linestyle='--', alpha=0.5)
                
                # Add percentage labels on top of bars
                for bar, pct in zip(bars, summary['Percentage']):
                    height = bar.get_height()
                    plt.text(bar.get_x() + bar.get_width()/2, height, 
                             f'{pct:.1f}%', ha='center', va='bottom', fontsize=10)
                    
                # remove top and right spines for a cleaner look
                plt.gca().spines['top'].set_visible(False)
                plt.gca().spines['right'].set_visible(False)
                
                plt.tight_layout()
                # Generate filename using sanitized target name
                plot_filename = f"Class_Balance_{sanitize_filename(target)}.svg"
                
                plt.savefig(save_path / plot_filename, format='svg', bbox_inches="tight")
                plt.close()
                _LOGGER.info(f"Saved class balance plot: '{plot_filename}'")
            except Exception as e:
                _LOGGER.error(f"Failed to plot class balance. Error: {e}")
                plt.close()

        return summary

    # Case 2: Multi-label (List of binary columns)
    elif isinstance(target, list):
        stats = []
        for col in target:
            # Assume 0/1 or False/True. Sum gives the count of positives.
            # We enforce numeric to be safe
            try:
                numeric_series = pd.to_numeric(df[col], errors='coerce').fillna(0)
                pos_count = numeric_series.sum()
                total_count = len(df)
                pct = (pos_count / total_count) * 100
            except Exception:
                _LOGGER.warning(f"Column '{col}' could not be processed as numeric. Assuming 0 positives.")
                pos_count = 0
                pct = 0.0

            stats.append({
                'Label': col,
                'Positive_Count': int(pos_count),
                'Positive_Percentage': round(pct, 2)
            })
            
        summary = pd.DataFrame(stats).set_index("Label").sort_values("Positive_Percentage", ascending=True)
        
        # Plotting
        if plot_to_dir:
            try:
                save_path = make_fullpath(plot_to_dir, make=True, enforce="directory")
                
                # Dynamic height for many labels
                height = max(6, len(target) * 0.4)
                plt.figure(figsize=(10, height))
                
                bars = plt.barh(summary.index, summary['Positive_Percentage'], color=color, edgecolor='black', alpha=0.7)
                
                plt.title(f"Multi-label Binary Class Balance")
                plt.xlabel("Positive Class Percentage (%)")
                plt.xlim(0, 100)
                plt.grid(axis='x', linestyle='--', alpha=0.5)
                
                # Add count labels at the end of bars
                for bar, _count in zip(bars, summary['Positive_Count']):
                    width = bar.get_width()
                    plt.text(width + 1, bar.get_y() + bar.get_height()/2, f'{width:.1f}%', ha='left', va='center', fontsize=9)
                
                # remove top and right spines for a cleaner look
                plt.gca().spines['top'].set_visible(False)
                plt.gca().spines['right'].set_visible(False)
                
                plt.tight_layout()
                
                # generate filename based on all target column names
                combined_targets = "_".join([sanitize_filename(t) for t in target])
                full_filename = f"Class_Balance_{combined_targets}.svg"
                
                plt.savefig(save_path / full_filename, format='svg', bbox_inches="tight")
                plt.close()
                _LOGGER.info(f"Saved multi-label balance plot: '{full_filename}'")
            except Exception as e:
                _LOGGER.error(f"Failed to plot class balance. Error: {e}")
                plt.close()

        return summary.sort_values("Positive_Percentage", ascending=False)
