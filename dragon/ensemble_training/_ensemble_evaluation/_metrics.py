from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss

from ..._core import get_logger
from ...evaluation import classification_metrics, regression_metrics
from ...evaluation._eval_regression import _calculate_1d_metrics


_LOGGER = get_logger("Ensemble Evaluation")


def _class_ids(model: Any, n_classes: int) -> np.ndarray:
    """Returns class IDs in the order used by the fitted estimator's outputs."""
    ids = np.asarray(model.classes_)
    if ids.ndim != 1 or not np.array_equal(np.sort(ids), np.arange(n_classes)):
        message = "The fitted estimator's classes do not match the training class map."
        _LOGGER.error(message)
        raise ValueError(message)
    return ids.astype(int)


def evaluate_model(
    model: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    task: Literal["classification", "regression"],
    class_names: Sequence[Any] | None,
    save_dir: str | Path | None = None,
) -> dict[str, float]:
    """Scores one fitted model and optionally writes the shared Dragon reports."""
    predictions = np.asarray(model.predict(X)).reshape(-1)
    if task == "regression":
        scores = _calculate_1d_metrics(y, predictions)
        if save_dir is not None:
            regression_metrics(y, predictions, save_dir)
        return {name: float(value) for name, value in scores.items()}

    if class_names is None or len(class_names) < 2:
        message = "Classification evaluation requires the fitted mapping for at least two classes."
        _LOGGER.error(message)
        raise ValueError(message)
    ids = _class_ids(model, len(class_names))
    probabilities = np.asarray(model.predict_proba(X))
    if probabilities.shape != (len(y), len(ids)):
        message = "Expected one probability per sample and training class."
        _LOGGER.error(message)
        raise ValueError(message)
    # Dragon's evaluator and sklearn log_loss expect ascending encoded class IDs.
    probabilities = probabilities[:, np.argsort(ids)]
    labels = np.arange(len(ids))
    scores = {
        "Accuracy": float(accuracy_score(y, predictions)),
        "Macro F1": float(f1_score(y, predictions, labels=labels, average="macro", zero_division=0)),
        "Log Loss": float(log_loss(y, probabilities, labels=labels)),
    }
    if save_dir is not None:
        names = [str(label) for label in class_names]
        if len(set(names)) != len(names):
            names = [f"{label!r} (class {i})" for i, label in enumerate(class_names)]
        class_map = {name: i for i, name in enumerate(names)}
        classification_metrics(save_dir, y, predictions, y_prob=probabilities, class_map=class_map)
    return scores
