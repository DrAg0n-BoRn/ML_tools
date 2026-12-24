import torch
import pandas
from typing import Literal, Union, Optional

from ..scaler import DragonScaler
from ..schema import FeatureSchema
from ..schema._schema_validation import _resolve_schema_columns

from .._core import get_logger
from ..keys._keys import MLTaskKeys

from ._base_datasetmaster import _BaseTabularDataset, _PytorchDataset


_LOGGER = get_logger("DragonDataset")


__all__ = [
    "DragonDataset",
    "DragonDatasetMulti"
]


# Single target dataset
class DragonDataset(_BaseTabularDataset):
    """
    Prepares numerical features in schema order and infers a single target.

    All schema features must be present and may appear in any order. The one
    column outside the schema is the target. Autoencoders use a zero-valued
    dummy target and ignore extra columns with a warning when verbose >= 1.
    Binary and multiclass classification splits preserve class proportions
    by default. Other tasks always use random splits.
    """
    def __init__(self,
                 pandas_df: pandas.DataFrame,
                 schema: FeatureSchema,
                 kind: Literal["regression", "binary classification", "multiclass classification", "diffusion", "autoencoder"],
                 feature_scaler: Union[Literal["fit"], Literal["none"], DragonScaler] = "fit",
                 target_scaler: Union[Literal["fit"], Literal["none"], DragonScaler] = "fit",
                 validation_size: Optional[float] = 0.2,
                 test_size: Optional[float] = 0.1,
                 class_map: Optional[dict[str,int]]=None,
                 random_state: int = 42,
                 verbose: int = 2,
                 stratify: bool = True):
        """
        Args:
            pandas_df (pandas.DataFrame):
                The pre-processed numerical DataFrame with unique column names.
            schema (FeatureSchema):
                Required features and their order in the input tensors.
            kind (str): 
                The type of ML task. Must be one of:
                - "regression"
                - "binary classification"
                - "multiclass classification"
                - "diffusion"
                - "autoencoder"
            validation_size (float | None):
                The proportion of the *original* dataset to allocate to the validation split.
            test_size (float | None): 
                The proportion of the dataset to allocate to the test split.
            class_map (dict[str,int] | None): Optional class map for the target classes in classification tasks. Can be set later using `.set_class_map()`.
            random_state (int): 
                The seed for the random number of generator for reproducibility.
            feature_scaler (str | DragonScaler): "fit" standardizes ordinary continuous
                features and generated columns listed in scale_features using only
                training rows. "none" skips scaling. A fitted DragonScaler must
                match schema.scalable_indices in order.
            target_scaler: Strategy for target scaling. ONLY applies for "regression" tasks.
            verbose (int): Verbosity level for logging.
                - 0: Errors only
                - 1: Warnings
                - 2: Info
                - 3: Detailed process info
            stratify (bool):
                For binary and multiclass classification, preserve the observed
                class proportions as closely as possible in each enabled split.
                Both holdout counts round up independently from the original
                row count. Set False for random split behavior.
                Other tasks ignore this parameter.

        Raises:
            ValueError: If features are missing, names are duplicated, or a task
                other than autoencoder has zero or multiple target columns. Also
                raised if a stratified split cannot include every observed class
                or the supplied feature scaler is incompatible with the schema.
        """
        super().__init__()
        
        validation_size = validation_size or 0.0
        test_size = test_size or 0.0
        
        # --- Validation for split sizes ---
        if (validation_size + test_size) >= 1.0:
            _LOGGER.error(f"The sum of validation_size ({validation_size}) and test_size ({test_size}) must be less than 1.0.")
            raise ValueError()
        elif validation_size < 0.0 or test_size < 0.0:
            _LOGGER.error("Split sizes cannot be negative.")
            raise ValueError()
        
        self.validation_split = validation_size
        self.test_split = test_size
        
        # --- 1. Validate features before inferring the target ---
        result = _resolve_schema_columns(pandas_df.columns.to_list(), schema.feature_names, order="any")
        if not result.ordered_cols:
            message = "The schema must define at least one feature and all feature names must be nonempty strings."
            _LOGGER.error(message)
            raise ValueError(message)

        if result.missing_cols:
            message = f"Schema Mismatch: Missing required features: {result.missing_cols}"
            _LOGGER.error(message)
            raise ValueError(message)

        if result.duplicate_cols:
            message = f"Schema Mismatch: Duplicate column names: {result.duplicate_cols}"
            _LOGGER.error(message)
            raise ValueError(message)

        self._feature_names = result.ordered_cols

        # --- 2. Infer the single target or create a dummy target for autoencoders ---
        target_cols = result.unexpected_cols
        if kind == MLTaskKeys.AUTOENCODER:
            if target_cols and verbose >= 1:
                _LOGGER.warning(f"Ignoring extra columns for autoencoder: {target_cols}")

            target_name = "dummy_target"
            self._target_names = [target_name]
            self._id = "autoencoder"
            target_series = pandas.Series(0.0, index=pandas_df.index, name=target_name)
        else:
            if not target_cols:
                message = "No target column found. The schema's features match the DataFrame's columns exactly."
                _LOGGER.error(message)
                raise ValueError(message)
            if len(target_cols) > 1:
                message = f"Ambiguous target. Found {len(target_cols)} columns not in the schema: {target_cols}. One target required."
                _LOGGER.error(message)
                raise ValueError(message)

            target_name = target_cols[0]
            self._target_names = [target_name]
            self._id = target_name
            target_series = pandas_df[target_name]
        
        # --- 3. Split Data ---
        features_df = pandas_df[self._feature_names]
        is_classification = kind in (MLTaskKeys.BINARY_CLASSIFICATION, MLTaskKeys.MULTICLASS_CLASSIFICATION)
        
        X_train, X_val, X_test, y_train, y_val, y_test = self._perform_random_splits(
            features_df, target_series, test_size, validation_size, random_state,
            stratify=stratify if is_classification else False
        )
        del features_df, target_series, pandas_df
        
        # --- label_dtype logic ---
        if kind in [MLTaskKeys.REGRESSION, MLTaskKeys.DIFFUSION, MLTaskKeys.BINARY_CLASSIFICATION, MLTaskKeys.AUTOENCODER]:
            label_dtype = torch.float32
        elif kind == MLTaskKeys.MULTICLASS_CLASSIFICATION:
            label_dtype = torch.int64
        else:
            _LOGGER.error(f"Invalid 'kind' {kind}.")
            raise ValueError()
        # update the instance attribute for kind
        self.kind = kind

        # --- 4. Scale Features ---
        X_train_final, X_val_final, X_test_final = self._prepare_feature_scaler(
            feature_scaler, X_train, X_val, X_test, schema, verbose
        )
        del X_train, X_val, X_test

        # --- 5. Scale Targets (Regression, and Diffusion Only) ---
        if kind in [MLTaskKeys.REGRESSION, MLTaskKeys.DIFFUSION]:
            y_train_final, y_val_final, y_test_final = self._apply_target_scaling_logic(
                target_scaler, y_train, y_val, y_test, verbose
            )
        else:
            # No scaling for Classification targets or Autoencoder (features only)
            y_train_final = self._owned_tensor(y_train, dtype=label_dtype)
            y_val_final = self._owned_tensor(y_val, dtype=label_dtype)
            y_test_final = self._owned_tensor(y_test, dtype=label_dtype)
        del y_train, y_val, y_test

        # --- 6. Create Datasets ---
        self._train_ds = _PytorchDataset(X_train_final, y_train_final, labels_dtype=label_dtype, feature_names=self._feature_names, target_names=self._target_names)
        del X_train_final, y_train_final
        self._val_ds = _PytorchDataset(X_val_final, y_val_final, labels_dtype=label_dtype, feature_names=self._feature_names, target_names=self._target_names)
        del X_val_final, y_val_final
        self._test_ds = _PytorchDataset(X_test_final, y_test_final, labels_dtype=label_dtype, feature_names=self._feature_names, target_names=self._target_names)
        del X_test_final, y_test_final
        
        # --- 7. Attach scalers to datasets ---
        self._attach_scalers_to_datasets()
        
        # --- 8. Set class map if classification ---
        if is_classification:
            if class_map is None:
                if verbose >= 1:
                    _LOGGER.warning("No class map provided for classification task at initialization. Use `.set_class_map()`.")
                self.class_map = dict()
            else:
                self.set_class_map(class_map, verbose=verbose)
        else:
            self.class_map = dict()

    def set_class_map(self, class_map: dict[str, int], 
                      force_overwrite: bool=False,
                      verbose: int = 2) -> None:
        if self.kind not in [MLTaskKeys.BINARY_CLASSIFICATION, MLTaskKeys.MULTICLASS_CLASSIFICATION]:
            if verbose >= 1:
                _LOGGER.warning("Class Map is for classifications tasks only.")
            return
        
        if self.class_map:
            warning_message = "Class map was previously set."
            if not force_overwrite:
                warning_message += " Use `force_overwrite=True` to set new values."
                if verbose >= 1:
                    _LOGGER.warning(warning_message)
                return
            else:
                warning_message += ". Setting new values..."
                if verbose >= 1:
                    _LOGGER.warning(warning_message)
        
        self.class_map = class_map
        try:
            sorted_items = sorted(class_map.items(), key=lambda item: item[1])
            class_list = [item[0] for item in sorted_items]
        except Exception as exc:
            message = f"Could not sort class_map. Expected a dict[str, int]. Error: {exc}"
            _LOGGER.error(message)
            raise TypeError(message) from exc
        else:
            self.classes = class_list
        
        if self._train_ds:
            self._train_ds._classes, self._train_ds._class_map = class_list, class_map
        if self._val_ds:
            self._val_ds._classes, self._val_ds._class_map = class_list, class_map
        if self._test_ds:
            self._test_ds._classes, self._test_ds._class_map = class_list, class_map
        
        if verbose >= 3:
            _LOGGER.info(f"Class map set for dataset '{self.id}' and its subsets:\n{class_map}")
        elif verbose >= 2:
            _LOGGER.info(f"Class map set for dataset '{self.id}' and its subsets.")
    
    @property
    def number_of_classes(self) -> int:
        if self.kind not in [MLTaskKeys.BINARY_CLASSIFICATION, MLTaskKeys.MULTICLASS_CLASSIFICATION]:
            _LOGGER.warning("Number of classes is only applicable for classification tasks.")
            return 0
        return len(self.class_map)

    def __repr__(self) -> str:
        s = f"<{self.__class__.__name__} (ID: '{self.id}')>\n"
        s = f"  Kind: {self.kind}\n"
        s += f"  Target: {self.target_names[0]}\n"
        s += f"  Features: {self.number_of_features}\n"
        s += f"  Feature Scaler: {'Fitted' if self.feature_scaler else 'None'}\n"
        s += f"  Target Scaler: {'Fitted' if self.target_scaler else 'None'}\n"
        
        if self._train_ds:
            s += f"  Train Samples: {len(self._train_ds)}\n"
        if self._val_ds:
            s += f"  Validation Samples: {len(self._val_ds)}\n"
        if self._test_ds:
            s += f"  Test Samples: {len(self._test_ds)}\n"
        return s


# --- Multi-Target Class ---
class DragonDatasetMulti(_BaseTabularDataset):
    """
    Prepares numerical data for multitarget regression or multilabel classification.

    Features and targets may appear anywhere in the input. Features follow schema
    order and targets follow target_columns order. Unrelated columns are ignored
    with a warning when verbose >= 1.
    """
    def __init__(self,
                 pandas_df: pandas.DataFrame,
                 target_columns: list[str],
                 schema: FeatureSchema,
                 kind: Literal["multitarget regression", "multilabel binary classification"],
                 feature_scaler: Union[Literal["fit"], Literal["none"], DragonScaler] = "fit",
                 target_scaler: Union[Literal["fit"], Literal["none"], DragonScaler] = "fit",
                 validation_size: Optional[float] = 0.2,
                 test_size: Optional[float] = 0.1,
                 random_state: int = 42,
                 verbose: int = 2):
        """
        Args:
            pandas_df (pandas.DataFrame):
                The pre-processed numerical DataFrame with unique column names.
            target_columns (list[str]):
                One or more unique target names in the desired label order.
                Targets must be separate from the schema features.
            schema (FeatureSchema):
                Required features and their order in the input tensors.
            kind (str):
                The type of multi-target ML task. Must be one of:
                - "multitarget regression"
                - "multilabel binary classification"
            validation_size (float | None):
                The proportion of the dataset to allocate to the validation split.
            test_size (float | None): 
                The proportion of the dataset to allocate to the test split.
            random_state (int): 
                The seed for the random number generator for reproducibility.
            feature_scaler (str | DragonScaler): "fit" standardizes ordinary continuous
                features and generated columns listed in scale_features using only
                training rows. "none" skips scaling. A fitted DragonScaler must
                match schema.scalable_indices in order.
            target_scaler: Strategy for target scaling (Regression only).
            verbose (int): Verbosity level for logging.
                - 0: Errors only
                - 1: Warnings
                - 2: Info
                - 3: Detailed process info

        Raises:
            ValueError: If target_columns is empty, a required column is missing,
                names are invalid or duplicated, a target overlaps with a feature,
                or the supplied feature scaler is incompatible with the schema.
        """
        super().__init__()
        
        validation_size = validation_size or 0.0
        test_size = test_size or 0.0
        
        if (validation_size + test_size) >= 1.0:
            _LOGGER.error(f"The sum of validation_size ({validation_size}) and test_size ({test_size}) must be less than 1.0.")
            raise ValueError()
        elif validation_size < 0.0 or test_size < 0.0:
            _LOGGER.error("Split sizes cannot be negative.")
            raise ValueError()

        if kind not in [MLTaskKeys.MULTITARGET_REGRESSION, MLTaskKeys.MULTILABEL_BINARY_CLASSIFICATION]:
            _LOGGER.error(f"Invalid 'kind' {kind}.")
            raise ValueError()
        # update the instance attribute for kind
        self.kind = kind
        
        self.validation_split = validation_size
        self.test_split = test_size
        
        # --- 1. Validate features and declared targets ---
        if not target_columns:
            message = "target_columns must contain at least one target column."
            _LOGGER.error(message)
            raise ValueError(message)

        result = _resolve_schema_columns(
            columns=pandas_df.columns.to_list(),
            feature_names=schema.feature_names,
            order="any",
            extra_cols=target_columns
        )
        if not result.ordered_cols:
            message = "The schema requires at least one feature. Feature and target names must be nonempty strings."
            _LOGGER.error(message)
            raise ValueError(message)

        if result.missing_cols:
            message = f"Missing required feature or target columns: {result.missing_cols}"
            _LOGGER.error(message)
            raise ValueError(message)

        if result.duplicate_cols:
            overlap = [name for name in target_columns if name in schema.feature_names]
            if overlap:
                message = f"Features and targets are not mutually exclusive. Overlap: {overlap}"
            else:
                message = f"Duplicate column names: {result.duplicate_cols}"
            _LOGGER.error(message)
            raise ValueError(message)

        if result.unexpected_cols and verbose >= 1:
            _LOGGER.warning(f"Columns in DataFrame but not in schema or targets: {result.unexpected_cols}")

        # --- 2. Preserve schema feature order and requested target order ---
        n_features = len(schema.feature_names)
        self._feature_names = result.ordered_cols[:n_features]
        self._target_names = result.ordered_cols[n_features:]
        self._id = f"{len(self._target_names)}-targets"

        # --- 3. Split Data ---
        features_df = pandas_df[self._feature_names]
        target_df = pandas_df[self._target_names]
        
        X_train, X_val, X_test, y_train, y_val, y_test = self._perform_random_splits(
            features_df, target_df, test_size, validation_size, random_state
        )
        del features_df, target_df, pandas_df
        
        label_dtype = torch.float32 

        # --- 4. Scale Features ---
        X_train_final, X_val_final, X_test_final = self._prepare_feature_scaler(
            feature_scaler, X_train, X_val, X_test, schema, verbose
        )
        del X_train, X_val, X_test

        # --- 5. Scale Targets ---
        if kind == MLTaskKeys.MULTITARGET_REGRESSION:
            y_train_final, y_val_final, y_test_final = self._apply_target_scaling_logic(
                target_scaler, y_train, y_val, y_test, verbose
            )
        else:
            y_train_final = self._owned_tensor(y_train, dtype=label_dtype)
            y_val_final = self._owned_tensor(y_val, dtype=label_dtype)
            y_test_final = self._owned_tensor(y_test, dtype=label_dtype)
        del y_train, y_val, y_test

        # --- 6. Create Datasets ---
        self._train_ds = _PytorchDataset(X_train_final, y_train_final, labels_dtype=label_dtype, feature_names=self._feature_names, target_names=self._target_names)
        del X_train_final, y_train_final
        self._val_ds = _PytorchDataset(X_val_final, y_val_final, labels_dtype=label_dtype, feature_names=self._feature_names, target_names=self._target_names)
        del X_val_final, y_val_final
        self._test_ds = _PytorchDataset(X_test_final, y_test_final, labels_dtype=label_dtype, feature_names=self._feature_names, target_names=self._target_names)
        del X_test_final, y_test_final
        
        # --- 7. Attach scalers to datasets ---
        self._attach_scalers_to_datasets()

    def __repr__(self) -> str:
        s = f"<{self.__class__.__name__} (ID: '{self.id}')>\n"
        s += f"  Kind: {self.kind}\n"
        s += f"  Targets: {self.number_of_targets}\n"
        s += f"  Features: {self.number_of_features}\n"
        s += f"  Feature Scaler: {'Fitted' if self.feature_scaler else 'None'}\n"
        s += f"  Target Scaler: {'Fitted' if self.target_scaler else 'None'}\n"
        
        if self._train_ds:
            s += f"  Train Samples: {len(self._train_ds)}\n"
        if self._val_ds:
            s += f"  Validation Samples: {len(self._val_ds)}\n"
        if self._test_ds:
            s += f"  Test Samples: {len(self._test_ds)}\n"
        return s

