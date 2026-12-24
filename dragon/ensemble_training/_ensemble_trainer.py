from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .._core import get_logger
from .._helpers import _validate_csv
from ..path_manager import make_fullpath
from ..schema import FeatureSchema
from ..schema._schema_validation import _resolve_schema_columns

from .._ensemble_common._artifact import save_finalizedfile
from .._ensemble_common._features import Backend, CategoricalInput, Task, prepare_features, validate_schema
from ._backends import build_estimator, derive_schema
from ._sampling import ClassBalance, training_sample


_LOGGER = get_logger("Ensemble Trainer")
__all__ = ["DragonEnsembleTrainer"]


@dataclass
class _FittedRun:
    target: str
    schema: FeatureSchema
    classes: tuple[Any, ...] | None
    models: dict[Backend, Any]
    splits: dict[str, tuple[pd.DataFrame, np.ndarray]]


def _invalid(message: str) -> ValueError:
    _LOGGER.error(message)
    return ValueError(message)


def _csv_class_labels(values: pd.Series) -> pd.Series:
    """Restores ordinary numeric or boolean class types while preserving distinct text labels."""
    if values.hasnans:
        return values
    labels = values.drop_duplicates()
    folded = labels.str.lower()
    if folded.isin(("true", "false")).all() and folded.is_unique:
        return values.map(dict(zip(labels, folded == "true", strict=True)))
    numeric = pd.to_numeric(labels, errors="coerce")
    if numeric.notna().all() and numeric.is_unique and (numeric.astype(str) == labels).all():
        return values.map(dict(zip(labels, numeric, strict=True)))
    return values


class DragonEnsembleTrainer:
    """
    Fits and compares tree estimators on a common split for one tabular target.

    Args:
        task (str): 'regression' or 'classification'. A classification target may have
            two or more classes.
        models (str | Sequence[str]): One backend or a sequence of 'xgboost',
            'lightgbm', and 'catboost'. Defaults to XGBoost and LightGBM.
        schema (FeatureSchema | None): Existing predictor schema. Only its ordered
            features enter the models. Dense, lexical and statistical columns are
            numeric predictors. Without a schema, all columns except the named
            target are predictors and category mappings are learned on training rows.
        categorical_features (Sequence[str] | None): Categorical feature names when
            building a schema. By default, string, object, category and boolean
            columns are categorical. Use an empty sequence for numeric-only data.
        categorical_input (str): 'raw' for original category labels or 'encoded'
            for integer codes from a supplied schema. Applies to training and inference.
        model_params (Mapping | None): Estimator options keyed by backend name,
            e.g. {'catboost': {'iterations': 200}}.
        validation_size (float): Fraction of all rows held out for model comparison.
        test_size (float): Fraction reserved for final evaluation. Zero disables it.
        random_state (int): Seed for splitting, sampling, and default backend seeds.
        class_balance (str | None): None, 'by_model' for inverse-frequency weights,
            'RAND_OVERSAMPLE', 'RAND_UNDERSAMPLE', 'SMOTE', or 'ADASYN'. Balancing
            applies only to training rows. Synthetic sampling requires numeric predictors.
        verbose (bool): If True, logs the data split and training progress.
    """

    def __init__(
        self,
        task: Task,
        models: Backend | Sequence[Backend] = ("xgboost", "lightgbm"),
        *,
        schema: FeatureSchema | None = None,
        categorical_features: Sequence[str] | None = None,
        categorical_input: CategoricalInput = "raw",
        model_params: Mapping[Backend, Mapping[str, Any]] | None = None,
        validation_size: float = 0.2,
        test_size: float = 0.2,
        random_state: int = 101,
        class_balance: ClassBalance = None,
        verbose: bool = True,
    ) -> None:
        selected = (models,) if isinstance(models, str) else tuple(models)
        if task not in ("regression", "classification"):
            raise _invalid("task must be 'regression' or 'classification'.")
        if not selected or any(name not in ("xgboost", "lightgbm", "catboost") for name in selected):
            raise _invalid("Select at least one of 'xgboost', 'lightgbm', or 'catboost'.")
        if len(set(selected)) != len(selected):
            raise _invalid("Each backend may be selected only once.")
        if not (0 < validation_size < 1 and 0 <= test_size < 1 and validation_size + test_size < 1):
            raise _invalid("validation_size must be positive, test_size nonnegative, and their sum less than 1.")
        if class_balance not in (None, "by_model", "RAND_OVERSAMPLE", "RAND_UNDERSAMPLE", "SMOTE", "ADASYN"):
            raise _invalid(f"Unknown class_balance strategy: {class_balance!r}.")
        if class_balance is not None and task != "classification":
            raise _invalid("class_balance is available only for classification.")
        if schema is not None:
            validate_schema(schema)
            if categorical_features is not None:
                raise _invalid("The supplied FeatureSchema already defines the categorical features.")
        if categorical_input not in ("raw", "encoded") or (categorical_input == "encoded" and schema is None):
            raise _invalid("Use 'raw' categorical input, or 'encoded' with an existing FeatureSchema.")
        if isinstance(categorical_features, str):
            raise _invalid("Pass categorical_features as a sequence of column names.")
        if model_params and set(model_params).difference(selected):
            raise _invalid("model_params contains a backend that was not selected in models.")

        self._task: Task = task
        self._models: tuple[Backend, ...] = selected
        self._schema = deepcopy(schema)
        self._categorical_features = tuple(categorical_features) if categorical_features is not None else None
        self._categorical_input: CategoricalInput = categorical_input
        self._model_params = deepcopy(dict(model_params or {}))
        self._validation_size = validation_size
        self._test_size = test_size
        self._random_state = random_state
        self._class_balance: ClassBalance = class_balance
        self._verbose = verbose
        self._run: _FittedRun | None = None

    def _fitted(self) -> _FittedRun:
        if self._run is None:
            message = "Call fit() successfully before using the trained ensemble."
            _LOGGER.error(message)
            raise RuntimeError(message)
        return self._run

    @property
    def schema(self) -> FeatureSchema:
        """Returns the fitted FeatureSchema, including the ordered model input names."""
        return deepcopy(self._fitted().schema)

    def _split(self, y: pd.Series) -> dict[str, np.ndarray]:
        rows = np.arange(len(y))

        def partition(indices: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
            stratify = y.iloc[indices] if self._task == "classification" else None
            try:
                train, holdout = train_test_split(indices, test_size=size, random_state=self._random_state, stratify=stratify)
            except ValueError as exc:
                raise _invalid(f"Cannot split these {len(indices)} rows with a holdout of {size}. "
                               f"Check sample counts, class frequencies, validation_size, and test_size. {exc}") from exc
            return np.asarray(train), np.asarray(holdout)

        splits = {}
        if self._test_size:
            rows, splits["test"] = partition(rows, ceil(len(y) * self._test_size))
        splits["train"], splits["validation"] = partition(rows, ceil(len(y) * self._validation_size))
        return splits

    def _read_csv(self, filepath: str | Path, target: str) -> pd.DataFrame:
        """Validate the CSV header and all records before pandas reads raw categories and target labels."""
        path = make_fullpath(filepath, enforce="file")
        result = _validate_csv(path)
        if result.error is not None:
            raise _invalid(result.error)

        categories = self._schema.categorical_feature_names if self._schema else self._categorical_features
        # A converter also preserves literal labels such as "NA" in declared raw predictors.
        converters = {name: str for name in (categories or ())
                      if self._categorical_input == "raw" and name != target}
        class_dtype = {target: str} if self._task == "classification" else None
        frame = pd.read_csv(path, converters=converters, dtype=class_dtype,
                            skiprows=result.leading_blank_lines, skip_blank_lines=result.skip_blank_lines)
        if frame.empty:
            raise _invalid(f"The ensemble CSV '{path}' contains no data rows.")
        text_columns = frame.select_dtypes(include=["object", "string"]).columns
        if len(text_columns):
            frame[text_columns] = frame[text_columns].replace(r"^\s*$", np.nan, regex=True)
        if self._task == "classification" and target in frame.columns:
            frame[target] = _csv_class_labels(frame[target])
        if self._verbose:
            _LOGGER.info(f"Loaded ensemble CSV '{path.name}' with shape {frame.shape}.")
        return frame

    def fit(self, data: pd.DataFrame | str | Path, target: str) -> Self:
        """
        Fits every selected backend on the same training rows for one target.

        With a supplied schema, all predictors and the target must be present
        before splitting. Columns may appear in any order. Predictors follow
        schema order and unrelated columns are ignored.

        Without a schema, every column except the target is a predictor.
        The schema and categorical mappings are learned from training rows only.

        Args:
            data (pd.DataFrame | str | Path): Named table or uncompressed UTF-8 CSV path.
                CSV column names must be unique and nonblank. Each record must contain
                as many fields as the header, including any empty fields.
                Declare raw categorical predictors through schema or categorical_features
                to preserve CSV labels such as '001' and 'NA'. Blank fields are missing.
                If the table contains other outcomes, supply a predictor schema or omit them.
            target (str): Name of exactly one target column anywhere in the table.
                CSV classification uses numeric labels when converting back to text preserves
                every spelling, and booleans when true/false spellings are unambiguous.
                Other labels retain their text, including '01' alongside '1'. CSV targets
                use pandas' default null markers.

        Returns:
            Self: The fitted trainer. A successful refit replaces the previous run.

        Raises:
            ValueError: If CSV validation fails, the CSV has no data rows, columns
                are duplicated, a required predictor or the target is missing, or
                the target appears in the predictor schema.
        """
        if not isinstance(target, str) or not target:
            raise _invalid("target must be a single, nonempty column name.")
        if isinstance(data, (str, Path)):
            data = self._read_csv(data, target)
        if not isinstance(data, pd.DataFrame):
            message = "data must be a pandas DataFrame or a CSV path."
            _LOGGER.error(message)
            raise TypeError(message)
        if self._schema is None:
            if not data.columns.is_unique or target not in data.columns:
                raise _invalid(f"The input requires unique column names and a target column named {target!r}.")
            features = data.drop(columns=[target])
        else:
            if target in self._schema.feature_names:
                raise _invalid(f"The target {target!r} appears in the predictor schema.")
            result = _resolve_schema_columns(
                columns=data.columns.to_list(),
                feature_names=self._schema.feature_names,
                order="any",
                extra_cols=[target]
            )
            if result.duplicate_cols:
                raise _invalid(f"Duplicate column names in ensemble input: {result.duplicate_cols}.")
            if result.missing_cols:
                raise _invalid(f"Missing required ensemble columns: {result.missing_cols}.")

            # The resolver places the declared target after the predictors.
            features = data.loc[:, result.ordered_cols[:-1]]

        y = data[target]
        if not isinstance(y, pd.Series):
            raise _invalid(f"Target {target!r} must select exactly one column.")
        if y.isna().any():
            raise _invalid(f"Target {target!r} contains missing values.")
        if self._task == "classification" and y.nunique() < 2:
            raise _invalid("Classification requires at least two distinct target values.")
        indices = self._split(y)
        schema = self._schema or derive_schema(features.iloc[indices["train"]], self._categorical_features)
        validate_schema(schema)

        classes = None
        if self._task == "classification":
            encoder = LabelEncoder().fit(y.iloc[indices["train"]].to_numpy())
            class_labels = np.asarray(encoder.classes_)
            if len(class_labels) != y.nunique():
                raise _invalid("Some classes are absent from training. Increase the training share or add class examples.")
            values = np.asarray(encoder.transform(y.to_numpy()))
            classes = tuple(class_labels.tolist())
        else:
            if pd.api.types.is_datetime64_any_dtype(y.dtype) or pd.api.types.is_timedelta64_dtype(y.dtype):
                raise _invalid(f"Convert regression target {target!r} to an explicit numeric unit before fitting.")
            numeric_target = np.asarray(pd.to_numeric(y, errors="raise"))
            if np.iscomplexobj(numeric_target):
                raise _invalid(f"Regression target {target!r} contains complex numbers.")
            values = numeric_target.astype(np.float64, copy=False)
            if not np.isfinite(values).all():
                raise _invalid(f"Regression target {target!r} must contain only finite values.")

        splits = {name: (features.iloc[rows], values[rows]) for name, rows in indices.items()}
        train_frame, train_y = splits["train"]
        if self._verbose:
            sizes = {name: len(rows) for name, rows in indices.items()}
            _LOGGER.info(f"Fitting {target!r} with split sizes {sizes}.")
        fitted = {}
        for backend in self._models:
            X = prepare_features(train_frame, schema, backend, categorical_input=self._categorical_input)
            train_X, sampled_y, kwargs = training_sample(
                X, train_y, class_balance=self._class_balance, random_state=self._random_state,
                has_categoricals=bool(schema.categorical_feature_names),
            )
            estimator = build_estimator(
                backend, self._task, random_state=self._random_state, model_params=self._model_params.get(backend),
                balance=self._class_balance == "by_model", categorical_features=schema.categorical_feature_names,
            )
            if self._verbose:
                _LOGGER.info(f"Training {backend} for {target!r}.")
            estimator.fit(train_X, sampled_y, **kwargs)
            fitted[backend] = estimator
        self._run = _FittedRun(target, schema, classes, fitted, splits)
        return self

    def _select_model(self, model: Backend | None) -> Backend:
        models = self._fitted().models
        if model is None:
            if len(models) == 1:
                return next(iter(models))
            raise _invalid(f"Select one of the fitted models: {list(models)}.")
        if model not in models:
            raise _invalid(f"Model {model!r} was not fitted. Available models: {list(models)}.")
        return model

    def evaluate(self, *, model: Backend | None = None, split: Literal["validation", "test"] = "validation",
                 save_dir: str | Path | None = None) -> pd.DataFrame:
        """
        Compares fitted models on held-out rows, with optional Dragon reports.

        Args:
            model (str | None): Backend to evaluate. Defaults to all fitted backends.
            split (str): 'validation' for comparison or 'test' for final scoring.
            save_dir (str | Path | None): If supplied, writes reports under split/model.

        Returns:
            pd.DataFrame: One row per backend, indexed by model name.
        """
        from ._ensemble_evaluation._metrics import evaluate_model

        run = self._fitted()
        if split not in ("validation", "test") or split not in run.splits:
            raise _invalid(f"No held-out {split!r} split is available for this run.")
        frame, y = run.splits[split]
        results = {}
        for backend in (run.models if model is None else (self._select_model(model),)):
            X = prepare_features(frame, run.schema, backend, categorical_input=self._categorical_input)
            directory = Path(save_dir) / split / backend if save_dir is not None else None
            results[backend] = evaluate_model(run.models[backend], X, y, task=self._task,
                                              class_names=run.classes, save_dir=directory)
        return pd.DataFrame.from_dict(results, orient="index").rename_axis("model")

    def shap_importance(self, *, model: Backend | None = None, max_samples: int | None = None,
                        save_dir: str | Path | None = None) -> pd.DataFrame:
        """
        Explains validation predictions with named tree SHAP contributions.

        Args:
            model (str | None): Fitted backend. Optional for a single-model run.
            max_samples (int | None): Optional cap on the number of validation rows.
            save_dir (str | Path | None): Destination for the table and plots.

        Returns:
            pd.DataFrame: Ranked mean absolute contributions per feature and output.
        """
        from ._ensemble_evaluation._tree_shap import tree_shap

        backend = self._select_model(model)
        run = self._fitted()
        frame, _ = run.splits["validation"]
        if max_samples is not None:
            if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1:
                raise _invalid("max_samples must be a positive integer.")
            if len(frame) > max_samples:
                frame = frame.sample(n=max_samples, random_state=self._random_state)
        X = prepare_features(frame, run.schema, backend, categorical_input=self._categorical_input)
        return tree_shap(run.models[backend], X, class_names=run.classes, save_dir=save_dir)

    def learning_curve(self, *, model: Backend | None = None, cv: int = 5,
                       save_dir: str | Path | None = None) -> pd.DataFrame:
        """
        Measures training and validation scores on growing subsets of the training split.

        Args:
            model (str | None): Fitted backend. Optional for a single-model run.
            cv (int): Number of cross-validation folds.
            save_dir (str | Path | None): Destination for the curve table and plot.

        Returns:
            pd.DataFrame: Sample counts and mean and standard deviation of scores.
        """
        from ._ensemble_evaluation._learning_curve import model_learning_curve

        backend = self._select_model(model)
        run = self._fitted()
        frame, y = run.splits["train"]
        X = prepare_features(frame, run.schema, backend, categorical_input=self._categorical_input)
        return model_learning_curve(run.models[backend], X, y, task=self._task, cv=cv,
                                    random_state=self._random_state, class_balance=self._class_balance,
                                    has_categoricals=bool(run.schema.categorical_feature_names), save_dir=save_dir)

    def finalize(self, path: str | Path, *, model: Backend | None = None) -> Path:
        """
        Saves one fitted estimator and its inference metadata as an ensemble FinalizedFile.

        Args:
            path (str | Path): Destination joblib file.
            model (str | None): Fitted backend to save. Optional for a single-model run.

        Returns:
            Path: Absolute path to the finalized file.
        """
        backend = self._select_model(model)
        run = self._fitted()
        return save_finalizedfile(path, model=run.models[backend], backend=backend, task=self._task,
                                  schema=run.schema, target=run.target, classes=run.classes,
                                  categorical_input=self._categorical_input)
