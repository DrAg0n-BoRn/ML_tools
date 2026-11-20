"""Create an ensemble trainer's feature schema and backend estimators."""

from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any

import pandas as pd
from pandas.api import types as ptypes

from .._core import get_logger
from .._ensemble_common._features import Backend, Task, _check_frame, _invalid
from ..schema import FeatureSchema, finalize_feature_schema


_LOGGER = get_logger("Ensemble Models")

_ESTIMATORS = {
    "xgboost": {"classification": "XGBClassifier", "regression": "XGBRegressor"},
    "lightgbm": {"classification": "LGBMClassifier", "regression": "LGBMRegressor"},
    "catboost": {"classification": "CatBoostClassifier", "regression": "CatBoostRegressor"},
}


def derive_schema(frame: pd.DataFrame, categorical_features: Sequence[str] | None = None) -> FeatureSchema:
    """Builds an ordered schema and categorical vocabularies from training rows."""
    _check_frame(frame)
    if categorical_features is None:
        categorical_features = [
            str(name) for name, dtype in frame.dtypes.items()
            if isinstance(dtype, pd.CategoricalDtype) or ptypes.is_string_dtype(dtype)
            or ptypes.is_object_dtype(dtype) or ptypes.is_bool_dtype(dtype)
        ]
    if isinstance(categorical_features, str):
        raise _invalid("Pass categorical_features as a sequence of column names.")
    names = list(categorical_features)
    if not all(isinstance(name, str) for name in names) or len(set(names)) != len(names):
        raise _invalid("Categorical feature names must be unique strings.")
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise _invalid(f"Categorical features missing from the training frame: {missing}.")

    mappings: dict[str, dict[str, int]] = {}
    for name in names:
        observed = frame[name].dropna().drop_duplicates()
        levels = sorted(observed.map(str).tolist())
        if len(set(levels)) != len(levels):
            raise _invalid(f"Distinct values of '{name}' have the same string label. Normalize the column before fitting.")
        mappings[name] = {label: index for index, label in enumerate(levels)}
    return finalize_feature_schema(frame, mappings or None)


def build_estimator(
    backend: Backend,
    task: Task,
    *,
    random_state: int,
    model_params: Mapping[str, Any] | None,
    balance: bool,
    categorical_features: Sequence[str] = (),
) -> Any:
    """Creates a fresh estimator and imports only the requested backend."""
    if backend not in _ESTIMATORS or task not in ("regression", "classification"):
        raise _invalid(f"Unsupported ensemble backend '{backend}' or task '{task}'.")
    options = dict(model_params or {})
    weight_options = {
        "xgboost": {"scale_pos_weight"},
        "lightgbm": {"class_weight", "is_unbalance", "unbalance", "scale_pos_weight"},
        "catboost": {"class_weights", "auto_class_weights", "scale_pos_weight"},
    }
    if balance and (task != "classification" or weight_options[backend].intersection(options)):
        raise _invalid("Automatic balancing requires classification and cannot be combined with explicit class weights.")
    if not {"seed", "random_state", "random_seed"}.intersection(options):
        options["random_seed" if backend == "catboost" else "random_state"] = random_state
    if backend == "xgboost" and categorical_features:
        options.setdefault("tree_method", "hist")
        if not options.setdefault("enable_categorical", True):
            raise _invalid("XGBoost requires enable_categorical=True for categorical features.")
    elif backend == "lightgbm":
        if not {"verbose", "verbosity"}.intersection(options):
            options["verbosity"] = -1
    elif backend == "catboost":
        if "cat_features" in options:
            raise _invalid("Declare CatBoost categorical features through categorical_features or the FeatureSchema.")
        options["cat_features"] = list(categorical_features)
        options.setdefault("allow_writing_files", False)
        if not {"verbose", "verbose_eval", "silent", "logging_level"}.intersection(options):
            options["verbose"] = False
    try:
        library = import_module(backend)
    except ModuleNotFoundError as exc:
        if exc.name != backend:
            raise
        message = f"The '{backend}' backend is unavailable. Install the '{backend}' package to train this model."
        _LOGGER.error(message)
        raise ModuleNotFoundError(message, name=backend) from exc
    estimator_class = getattr(library, _ESTIMATORS[backend][task])
    return estimator_class(**options)
