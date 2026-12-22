from collections.abc import Callable
from numbers import Integral
from typing import NamedTuple, Self

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset, TensorDataset

from .._dataset_preparation import _split_classification_indices
from ..schema import FeatureSchema

from .._core import get_logger


_LOGGER = get_logger("Dragon Text Dataset")


def _prepare_data(pandas_df: pd.DataFrame,
                  text_column: str,
                  target_column: str,
                  class_map: dict[str, int],
                  num_classes: int,
                  verbose: int) -> tuple[list[str], np.ndarray]:
    """Validate the source rows and encode labels before running the tokenizer."""
    if not isinstance(pandas_df, pd.DataFrame):
        message = "pandas_df must be a pandas DataFrame."
        _LOGGER.error(message)
        raise TypeError(message)
    if pandas_df.empty or pandas_df.columns.nlevels != 1 or not pandas_df.columns.is_unique:
        message = "pandas_df must be nonempty and have unique, single-level column names."
        _LOGGER.error(message)
        raise ValueError(message)
    if not isinstance(verbose, int) or verbose < 0:
        message = "verbose must be a nonnegative integer."
        _LOGGER.error(message)
        raise ValueError(message)

    columns = (text_column, target_column)
    if not all(isinstance(name, str) and name.strip() for name in columns) or text_column == target_column:
        message = "text_column and target_column must be distinct, nonempty strings."
        _LOGGER.error(message)
        raise ValueError(message)
    missing = [name for name in columns if name not in pandas_df.columns]
    if missing:
        message = f"Missing required columns in pandas_df: {missing}."
        _LOGGER.error(message)
        raise ValueError(message)
    if verbose >= 1 and len(pandas_df.columns) > 2:
        extra = pandas_df.columns.difference(columns, sort=False).tolist()
        _LOGGER.warning(f"Ignoring extra columns: {extra}.")

    class_count = 2 if num_classes == 1 else num_classes
    if (not isinstance(class_map, dict) or len(class_map) != class_count
            or not all(isinstance(name, str) and name.strip() and type(idx) is int
                       for name, idx in class_map.items())
            or set(class_map.values()) != set(range(class_count))):
        message = f"class_map must map {class_count} distinct class names to IDs 0 through {class_count - 1}."
        _LOGGER.error(message)
        raise ValueError(message)

    texts = pandas_df[text_column].tolist()
    labels = np.empty(len(texts), dtype=np.int64)
    for i, (text, label) in enumerate(zip(texts, pandas_df[target_column])):
        if not isinstance(text, str) or not text.strip():
            message = f"Expected a nonempty string in '{text_column}' at row position {i}."
            _LOGGER.error(message)
            raise ValueError(message)
        if isinstance(label, str) and label in class_map:
            labels[i] = class_map[label]
        elif isinstance(label, Integral) and not isinstance(label, bool) and 0 <= label < class_count:
            labels[i] = int(label)
        else:
            message = (f"Unknown class label {label!r} in '{target_column}' at row position {i}. "
                       "Use a class name or integer ID from class_map.")
            _LOGGER.error(message)
            raise ValueError(message)
    return texts, labels


class _TextClassificationDataset(Subset):
    """A view of tokenized rows with source indices and metadata for DragonTrainer."""

    def __init__(self,
                 dataset: TensorDataset,
                 positions: np.ndarray,
                 index: pd.Index,
                 schema: FeatureSchema,
                 target_column: str,
                 class_map: dict[str, int]):
        super().__init__(dataset, positions.tolist())
        self.row_index = index.take(positions)
        self.class_map = class_map.copy()
        self.target_names = [target_column]
        self.schema = schema
        self.feature_scaler = None
        self.target_scaler = None


class _TextDatasets(NamedTuple):
    """Three disjoint views of a single tokenized DataFrame."""

    train_dataset: _TextClassificationDataset
    validation_dataset: _TextClassificationDataset
    test_dataset: _TextClassificationDataset

    @classmethod
    def from_dataframe(cls,
                       pandas_df: pd.DataFrame,
                       text_column: str,
                       target_column: str,
                       class_map: dict[str, int],
                       validation_size: float | None,
                       test_size: float | None,
                       random_state: int,
                       stratify: bool,
                       verbose: int,
                       tokenize: Callable[[list[str]], torch.Tensor],
                       num_classes: int,
                       vocab_size: int) -> Self:
        """Validate and split rows before encoding them with the classifier's tokenizer."""
        texts, labels = _prepare_data(pandas_df, text_column, target_column, class_map, num_classes, verbose)
        train, validation, test = _split_classification_indices(
            labels, validation_size, test_size, random_state, stratify
        )

        input_ids = tokenize(texts)
        dataset = TensorDataset(input_ids, torch.from_numpy(labels))
        # The training tensor has one unscaled categorical vocabulary ID per position.
        positions = tuple(f"input_id_{i}" for i in range(input_ids.shape[1]))
        schema = FeatureSchema(feature_names=positions, continuous_feature_names=(),
                               categorical_feature_names=positions,
                               categorical_index_map=dict.fromkeys(range(len(positions)), vocab_size),
                               categorical_mappings=None)

        def subset(rows: np.ndarray) -> _TextClassificationDataset:
            return _TextClassificationDataset(dataset, rows, pandas_df.index, schema, target_column, class_map)

        if verbose >= 2:
            _LOGGER.info(f"Text dataset: {len(train)} training, {len(validation)} validation and {len(test)} test rows.")
        return cls(subset(train), subset(validation), subset(test))
