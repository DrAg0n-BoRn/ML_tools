from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd

from .._core import get_logger
from .._helpers._filenames import _resolve_finalizedfile
from .._ensemble_common._artifact import load_finalizedfile
from .._ensemble_common._features import Backend, CategoricalInput, Task, prepare_features


_LOGGER = get_logger("Ensemble Inference")


__all__ = [
    "DragonEnsembleInference",
]


class DragonEnsembleInference:
    """
    Predicts one target from named features using a finalized tree estimator.

    Args:
        filepath (str | Path): Ensemble FinalizedFile written by the trainer.
    """

    def __init__(self, filepath: str | Path) -> None:
        artifact = load_finalizedfile(filepath)
        self.model = artifact.model
        self.task: Task = artifact.task
        self.backend: Backend = artifact.backend
        self.target = artifact.target
        self.schema = artifact.schema
        self.classes = artifact.classes
        self.categorical_input: CategoricalInput = artifact.categorical_input

    @classmethod
    def from_finalizedfile(cls, filepath: str | Path) -> Self:
        """
        Loads an estimator, its feature schema, and its original class labels.

        Args:
            filepath (str | Path): Trusted ensemble joblib file, or a trusted directory
                containing exactly one file whose name starts with "DragonFinalizedFile".

        Returns:
            Self: An inference handler ready to predict from named input columns.
        """
        return cls(_resolve_finalizedfile(filepath))

    def predict(self, features: Mapping[str, Any] | pd.Series | pd.DataFrame) -> Any:
        """
        Predicts one regression value or one original class label.

        Args:
            features (Mapping | pd.Series | pd.DataFrame): Feature names and values for
                one sample. A DataFrame must contain exactly one row.

        Returns:
            Any: The predicted value or class label.
        """
        if isinstance(features, pd.Series):
            frame = features.to_frame().T
        elif isinstance(features, Mapping):
            frame = pd.DataFrame([features])
        elif isinstance(features, pd.DataFrame):
            frame = features
        else:
            message = "predict() requires a mapping, a Series indexed by feature name, or a one-row DataFrame."
            _LOGGER.error(message)
            raise TypeError(message)
        if len(frame) != 1:
            message = "predict() requires exactly one row. Use predict_batch() to predict multiple rows."
            _LOGGER.error(message)
            raise ValueError(message)
        return self.predict_batch(frame).iloc[0]

    def predict_batch(self, features: pd.DataFrame) -> pd.Series:
        """
        Predicts the saved target for every input row in order.

        Args:
            features (pd.DataFrame): Input features with named columns. Required
                columns are selected in the training order using the saved FeatureSchema.

        Returns:
            pd.Series: Predictions named for the target, with the input row index.
                Classification predictions use the original training labels.
        """
        frame = prepare_features(features, self.schema, self.backend, categorical_input=self.categorical_input)
        return self._predict_prepared(frame)

    def _predict_prepared(self, frame: pd.DataFrame) -> pd.Series:
        """Returns original labels or regression values from a backend-ready frame."""
        values = np.asarray(self.model.predict(frame)).reshape(-1) if len(frame) else np.empty(0)
        if values.size != len(frame):
            message = "The fitted estimator must return one prediction per input row."
            _LOGGER.error(message)
            raise ValueError(message)
        if self.classes is not None:
            # CatBoost may return a column vector. Some estimators return integer IDs as floats.
            ids = pd.RangeIndex(len(self.classes)).get_indexer(pd.Index(values))
            if np.any(ids < 0):
                message = "The classifier predicted a class ID outside the saved class mapping."
                _LOGGER.error(message)
                raise ValueError(message)
            values = pd.Index(self.classes, tupleize_cols=False).take(ids).to_numpy()
        return pd.Series(values, index=frame.index, name=self.target)

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Predicts the probability of each original class for every input row.

        Args:
            features (pd.DataFrame): Named input features in the training representation.

        Returns:
            pd.DataFrame: Probabilities with the input row index and one named column
                per class, ordered as the stored class labels.

        Raises:
            ValueError: If the finalized model is a regressor.
        """
        _, probabilities = self._prepare_and_predict_proba(features)
        return probabilities

    def predict_batch_with_proba(self, features: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
        """
        Predicts the estimator's class decisions and class probabilities in one prepared batch.

        Args:
            features (pd.DataFrame): Named input features in the training representation.

        Returns:
            tuple[pd.Series, pd.DataFrame]: Original class labels and one probability
                column per saved class, both aligned with the input index.

        Raises:
            ValueError: If the finalized model is a regressor.
        """
        frame, probabilities = self._prepare_and_predict_proba(features)
        return self._predict_prepared(frame), probabilities

    def _prepare_and_predict_proba(self, features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Retains the prepared frame for a caller also requesting native class decisions."""
        if self.classes is None:
            message = "predict_proba() requires a classification FinalizedFile."
            _LOGGER.error(message)
            raise ValueError(message)
        frame = prepare_features(features, self.schema, self.backend, categorical_input=self.categorical_input)
        shape = (len(frame), len(self.classes))
        probabilities = np.asarray(self.model.predict_proba(frame)) if len(frame) else np.empty(shape)
        if probabilities.shape != shape:
            message = "The classifier returned a probability matrix inconsistent with the saved classes."
            _LOGGER.error(message)
            raise ValueError(message)
        # Column i of predict_proba corresponds to model.classes_[i].
        class_order = np.argsort(self.model.classes_)
        columns = pd.Index(self.classes, tupleize_cols=False)
        return frame, pd.DataFrame(probabilities[:, class_order], index=frame.index, columns=columns)
