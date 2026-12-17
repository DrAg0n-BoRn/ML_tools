from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .._core import get_logger
from .._helpers._filenames import _validate_filename
from ..schema import FeatureSchema
from ..serde import deserialize_object
from ..serde._serde import _write_joblib
from ._features import Backend, CategoricalInput, Task, validate_schema


_LOGGER = get_logger("Ensemble FinalizedFile")
_FORMAT = "dragon.ensemble"
_VERSION = 1


@dataclass(frozen=True)
class _EnsembleArtifact:
    """Contents of a validated, single-model ensemble FinalizedFile."""

    model: Any
    backend: Backend
    task: Task
    schema: FeatureSchema
    target: str
    classes: tuple[Any, ...] | None
    categorical_input: CategoricalInput


def _require(condition: bool, message: str) -> None:
    if not condition:
        _LOGGER.error(message)
        raise ValueError(message)


def _parse_artifact(payload: dict[str, Any]) -> _EnsembleArtifact:
    _require(payload.get("format") == _FORMAT, "Expected a Dragon ensemble FinalizedFile.")
    _require(type(payload.get("version")) is int and payload["version"] == _VERSION,
             f"Unsupported ensemble FinalizedFile version: {payload.get('version')!r}.")
    required = {"model", "backend", "task", "schema", "target", "classes", "categorical_input"}
    missing = required.difference(payload)
    _require(not missing, f"Ensemble FinalizedFile is missing fields: {sorted(missing)}.")

    backend, task = payload["backend"], payload["task"]
    _require(backend in ("xgboost", "lightgbm", "catboost"), f"Unknown ensemble backend: {backend!r}.")
    _require(task in ("regression", "classification"), f"Unknown ensemble task: {task!r}.")
    mode = payload["categorical_input"]
    _require(mode in ("raw", "encoded"), f"Unknown categorical input mode: {mode!r}.")
    _require(isinstance(payload["schema"], dict), "The ensemble FinalizedFile must contain a FeatureSchema dictionary.")
    schema = FeatureSchema.from_dict(payload["schema"])
    validate_schema(schema)

    target = payload["target"]
    _require(isinstance(target, str) and bool(target) and target not in schema.feature_names,
             "The saved target must be a nonempty name outside the input schema.")
    model = payload["model"]
    _require(callable(getattr(model, "predict", None)), "The saved estimator must implement predict().")
    model_names = getattr(model, "feature_names_in_", None)
    if model_names is None:
        model_names = getattr(model, "feature_name_" if backend == "lightgbm" else "feature_names_", None)
    if model_names is not None:
        names = tuple(model_names)
        expected_names = schema.feature_names
        # LightGBM can store spaces in DataFrame column names as underscores.
        matches_lightgbm = backend == "lightgbm" and names == tuple(name.replace(" ", "_") for name in expected_names)
        _require(names == expected_names or matches_lightgbm,
                 "The estimator's fitted feature names or order differ from the saved FeatureSchema.")
    else:
        # CatBoost preserves feature_names_ across joblib loading but can reset
        # n_features_in_ to zero. Prefer the full ordered names whenever available.
        width = getattr(model, "n_features_in_", None)
        _require(width is None or width == len(schema.feature_names),
                 "The estimator's input width differs from the saved FeatureSchema.")

    classes = payload["classes"]
    if task == "classification":
        _require(isinstance(classes, (tuple, list)) and len(classes) >= 2,
                 "A classifier requires at least two saved class labels.")
        classes = tuple(classes)
        labels = pd.Index(classes, tupleize_cols=False)
        _require(labels.is_unique and not labels.hasnans, "Saved class labels must be unique and nonmissing.")
        _require(callable(getattr(model, "predict_proba", None)), "The classifier must implement predict_proba().")
        ids = np.asarray(getattr(model, "classes_", None))
        _require(ids.ndim == 1 and np.array_equal(np.sort(ids), np.arange(len(classes))),
                 "The fitted classifier's class IDs do not match the saved labels.")
    else:
        _require(classes is None, "A regression FinalizedFile must have classes=None.")

    return _EnsembleArtifact(model, backend, task, schema, target, classes, mode)


def save_finalizedfile(path: str | Path, *, model: Any, backend: Backend, task: Task,
                       schema: FeatureSchema, target: str, classes: tuple[Any, ...] | None,
                       categorical_input: CategoricalInput = "raw") -> Path:
    """Publishes the fitted estimator and its prediction metadata together in one joblib file."""
    destination = Path(path).expanduser()
    _validate_filename(destination.name, ".joblib")
    destination = destination.resolve()
    payload = {
        "format": _FORMAT,
        "version": _VERSION,
        "model": model,
        "backend": backend,
        "task": task,
        "schema": schema.to_dict(),
        "target": target,
        "classes": classes,
        "categorical_input": categorical_input,
    }
    _parse_artifact(payload)
    _write_joblib(payload, destination, verbose=False, raise_on_error=True)
    return destination


def load_finalizedfile(path: str | Path) -> _EnsembleArtifact:
    """Restores and validates a versioned ensemble FinalizedFile from a trusted source."""
    payload = deserialize_object(path, expected_type=dict, verbose=False)
    return _parse_artifact(payload)
