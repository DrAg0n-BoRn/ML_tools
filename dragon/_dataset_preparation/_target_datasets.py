import pandas as pd
from typing import Iterator


__all__ = [
    "_iter_target_subsets",
    "train_dataset_yielder"
]


def _iter_target_subsets(
    df: pd.DataFrame,
    target_columns: list[str]
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield one target at a time in source column order, keeping rows labeled for that target."""
    requested = set(target_columns)
    targets = [col for col in df.columns if col in requested]
    features = [col for col in df.columns if col not in requested]

    for target in targets:
        subset = df.loc[:, features + [target]].dropna(subset=[target])
        yield target, subset


def train_dataset_yielder(
    df: pd.DataFrame,
    target_cols: list[str]
) -> Iterator[tuple[pd.DataFrame, pd.Series, list[str], str]]:
    """
    Yields the shared features and each target series in the requested order.

    All requested targets present in the DataFrame are excluded from the features.
    Missing columns are skipped. Rows with missing target or feature values are
    retained so that the original index stays aligned across targets.

    Yields:
        A tuple of the feature DataFrame, target Series, feature names and target name.
    """
    valid_targets = [col for col in target_cols if col in df.columns]
    df_features = df.drop(columns=valid_targets)
    feature_names = df_features.columns.to_list()

    for target_col in valid_targets:
        yield df_features, df[target_col], feature_names, target_col
