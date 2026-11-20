from collections.abc import Mapping
from functools import partial
from numbers import Integral, Real
from typing import Literal, get_args

import pandas as pd
from pandas.api import types as ptypes

from .._core import get_logger
from ..schema import FeatureSchema


_LOGGER = get_logger("Ensemble Models")

Backend = Literal["xgboost", "lightgbm", "catboost"]
Task = Literal["classification", "regression"]
CategoricalInput = Literal["raw", "encoded"]


def _invalid(message: str) -> ValueError:
    _LOGGER.error(message)
    return ValueError(message)


def _check_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        message = "Ensemble features must be supplied as a pandas DataFrame."
        _LOGGER.error(message)
        raise TypeError(message)
    if frame.columns.empty or not all(isinstance(name, str) and name for name in frame.columns):
        raise _invalid("Features must have nonempty string column names.")
    if not frame.columns.is_unique:
        repeated = frame.columns[frame.columns.duplicated()].unique().tolist()
        raise _invalid(f"Duplicate column names in ensemble input: {repeated}.")


def validate_schema(schema: FeatureSchema) -> None:
    """Checks that feature groups and categorical vocabularies describe the same ordered input."""
    if not isinstance(schema, FeatureSchema):
        message = "schema must be a FeatureSchema."
        _LOGGER.error(message)
        raise TypeError(message)
    names = schema.feature_names
    if not names or not all(isinstance(name, str) and name for name in names) or len(set(names)) != len(names):
        raise _invalid("The feature schema requires nonempty, unique string feature names.")
    categorical = schema.categorical_feature_names
    groups = (*categorical, *schema.continuous_feature_names, *(schema.embedding_feature_names or ()))
    if not all(isinstance(name, str) for name in groups) or len(groups) != len(set(groups)) or set(groups) != set(names):
        raise _invalid("Every feature must belong to exactly one categorical, continuous, or embedding group.")

    mappings = schema.categorical_mappings or {}
    cardinalities = schema.categorical_index_map or {}
    if not isinstance(mappings, Mapping) or not isinstance(cardinalities, Mapping):
        raise _invalid("Categorical mappings and index cardinalities must be dictionaries.")
    if not set(mappings).issubset(categorical):
        raise _invalid("The schema contains category mappings for undeclared categorical features.")
    positions = {index for index, name in enumerate(names) if name in categorical}
    if not set(cardinalities).issubset(positions):
        raise _invalid("The schema contains categorical indices outside its categorical feature positions.")
    for index in positions:
        name = names[index]
        mapping = mappings.get(name)
        count = cardinalities.get(index)
        if count is not None and (isinstance(count, bool) or not isinstance(count, Integral) or int(count) < 0):
            raise _invalid(f"Invalid category cardinality for '{name}'.")
        if mapping is None:
            if count is None:
                raise _invalid(f"Feature '{name}' requires categorical mappings or an index cardinality.")
            continue
        if not isinstance(mapping, dict) or not all(
            isinstance(key, str) and isinstance(code, Integral) and not isinstance(code, bool)
            for key, code in mapping.items()
        ):
            raise _invalid(f"Category mappings for '{name}' must map string labels to integer codes.")
        if len(set(mapping.values())) != len(mapping) or (count is not None and count != len(mapping)):
            raise _invalid(f"Duplicate codes or inconsistent category cardinality for '{name}'.")


def _raw_label(value: object, mapping: dict[str, int]) -> str:
    """Matches a raw label even when pandas promotes integer categories to floats to store NaN."""
    label = str(value)
    if label in mapping or isinstance(value, bool):
        return label
    if isinstance(value, Integral):
        return f"{int(value)}.0"
    if isinstance(value, Real):
        number = float(value)
        if number.is_integer():
            return str(int(number))
    return label


def prepare_features(
    frame: pd.DataFrame,
    schema: FeatureSchema,
    backend: Backend,
    *,
    categorical_input: CategoricalInput = "raw",
) -> pd.DataFrame:
    """
    Selects the saved feature order and prepares native categorical columns.

    Raw columns contain category labels. Encoded columns contain integer codes from
    the schema, or zero-based codes when only a cardinality is available. Unknown and
    missing categories share a missing value. CatBoost receives a reserved string for it.
    """
    _check_frame(frame)
    if backend not in get_args(Backend) or categorical_input not in ("raw", "encoded"):
        raise _invalid("Unknown ensemble backend or categorical input mode.")
    missing = [name for name in schema.feature_names if name not in frame.columns]
    if missing:
        raise _invalid(f"Missing required ensemble features: {missing}.")
    result = frame.loc[:, list(schema.feature_names)].copy()
    mappings = schema.categorical_mappings or {}
    for index, name in enumerate(schema.feature_names):
        values = result[name]
        if name not in schema.categorical_feature_names:
            if ptypes.is_datetime64_any_dtype(values.dtype) or ptypes.is_timedelta64_dtype(values.dtype):
                raise _invalid(f"Convert datetime or timedelta feature '{name}' to numeric values before fitting.")
            try:
                numeric = pd.to_numeric(values, errors="raise")
            except (TypeError, ValueError) as exc:
                raise _invalid(f"Feature '{name}' must be numeric or declared categorical.") from exc
            if ptypes.is_complex_dtype(numeric.dtype):
                raise _invalid(f"Feature '{name}' contains complex numbers.")
            if isinstance(numeric.dtype, pd.api.extensions.ExtensionDtype):
                numeric = numeric.astype("float64")
            result[name] = numeric
            continue

        mapping = mappings.get(name)
        if mapping is None:
            if categorical_input == "raw":
                raise _invalid(f"Raw category labels for '{name}' require a schema mapping.")
            cardinality = (schema.categorical_index_map or {})[index]
            mapping = {str(code): code for code in range(cardinality)}
        levels = sorted(mapping, key=mapping.__getitem__)
        if categorical_input == "encoded":
            try:
                codes = pd.to_numeric(values, errors="raise")
                if not codes.dropna().mod(1).eq(0).all():
                    raise ValueError("Non-integral code")
            except (TypeError, ValueError) as exc:
                raise _invalid(f"Encoded categorical feature '{name}' must contain integer codes.") from exc
            labels = codes.map({code: label for label, code in mapping.items()})
        else:
            labels = values.map(partial(_raw_label, mapping=mapping), na_action="ignore")
        categories = pd.Categorical(labels, categories=pd.Index(levels, dtype="string"))
        if backend == "catboost":
            missing_label = "__DRAGON_MISSING__"
            while missing_label in mapping:
                missing_label += "_"
            result[name] = pd.Series(categories, index=frame.index).astype("string").fillna(missing_label).astype(object)
        else:
            result[name] = categories
    return result
