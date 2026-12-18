import torch
from torch.utils.data import Dataset
import pandas
import numpy
from typing import Literal, Union, Optional
from pathlib import Path
from abc import ABC, abstractmethod
from collections import Counter

from ..scaler import DragonScaler
from ..schema import FeatureSchema
from ..schema._schema_validation import _resolve_schema_columns

from ..IO import save_json
from ..path_manager import make_fullpath
from .._core import get_logger
from ..keys._keys import DatasetKeys, MLTaskKeys, ScalerKeys, SchemaKeys

from ._base_datasetmaster import _BaseDatasetMaker


_LOGGER = get_logger("Sequence Dataset")


__all__ = [
    "_PytorchSequenceDataset",
    "_BaseSequenceDataset"
]


class _PytorchSequenceDataset(Dataset):
    """
    Memory-efficient sequence Dataset that mirrors the _PytorchDataset API.
    Maintains overlapping windows as lightweight numpy strided views rather 
    than materializing dense PyTorch tensors in memory.
    """
    def __init__(self, 
                 features: numpy.ndarray, 
                 labels: numpy.ndarray,
                 labels_dtype: torch.dtype,
                 features_dtype: torch.dtype = torch.float32,
                 feature_names: Optional[list[str]] = None,
                 target_names: Optional[list[str]] = None,
                 target_types: Optional[dict[str, str]] = None):
        
        # 1. Store as lightweight numpy views instead of torch.tensor()
        # This prevents the initial RAM explosion.
        self._features_np = features
        self._labels_np = labels
        
        self.features_dtype = features_dtype
        self.labels_dtype = labels_dtype
        
        self._target_types = target_types
        
        self._feature_names = feature_names
        self._target_names = target_names
        self._class_map: dict[str, dict[str, int]] = dict()
        self._feature_scaler: Optional[DragonScaler] = None
        self._target_scaler: Optional[DragonScaler] = None
        
    def __len__(self):
        return len(self._features_np)

    def __getitem__(self, index):
        # 2. Lazily cast to tensor only when the Dataloader fetches a batch.
        # This guarantees we only materialize the memory required for a single batch.
        x = torch.tensor(self._features_np[index], dtype=self.features_dtype)
        y = torch.tensor(self._labels_np[index], dtype=self.labels_dtype)
        return x, y
    
    @property
    def features(self) -> torch.Tensor:
        return torch.as_tensor(self._features_np, dtype=self.features_dtype)
    
    @property
    def labels(self) -> torch.Tensor:
        return torch.as_tensor(self._labels_np, dtype=self.labels_dtype)
        
    @property
    def feature_names(self) -> list[str]:
        if self._feature_names is not None:
            return self._feature_names
        else:
            _LOGGER.error(f"Dataset {self.__class__} has not been initialized with any feature names.")
            raise AttributeError()
        
    @property
    def target_names(self) -> list[str]:
        if self._target_names is not None:
            return self._target_names
        else:
            _LOGGER.error(f"Dataset {self.__class__} has not been initialized with any target names.")
            raise AttributeError()
    
    @property
    def target_types(self) -> dict[str, str]:
        if self._target_types is not None:
            return self._target_types
        else:
            _LOGGER.error(f"Dataset {self.__class__} has not been initialized with target types.")
            raise AttributeError()
    
    @property
    def feature_scaler(self) -> Optional[DragonScaler]:
        return self._feature_scaler
    
    @property
    def target_scaler(self) -> Optional[DragonScaler]:
        return self._target_scaler
    
    @property
    def class_map(self) -> dict[str, dict[str, int]]:
        return self._class_map


class _BaseSequenceDataset(_BaseDatasetMaker, ABC):
    """
    Abstract base class for sequence datasets.
    Handles shared chronological splitting, scaling, and validation logic.

    The schema includes the targets. Input columns may appear in any order.
    Features follow schema order and labels follow the order in targets.
    Columns outside the schema are ignored with a warning when verbose >= 1.

    Validation and test target windows belong entirely to their own splits.
    Sequence-to-sequence subsets need at least sequence_length held-out rows
    to produce one full target window. A split with H rows yields
    max(H - sequence_length + 1, 0) windows. Requested shorter holdouts
    raise ValueError; splits disabled with 0 or None remain allowed.
    """
    def __init__(self, 
                 pandas_df: pandas.DataFrame,
                 targets: list[str],
                 schema: FeatureSchema,
                 prediction_mode: Literal["exogenous-sequence-to-value", 
                                          "exogenous-sequence-to-sequence", 
                                          "autoregressive-sequence-to-value",
                                          "autoregressive-sequence-to-sequence"],
                 sequence_length: int,
                 feature_scaler: Union[Literal["fit"], Literal["none"], DragonScaler] = "fit",
                 validation_size: Optional[float] = 0.2,
                 test_size: Optional[float] = 0.1,
                 verbose: int = 2):
        """
        Validates sequence data before chronological splitting, scaling, and windowing.
        
        Args:
            pandas_df (pandas.DataFrame): Chronological rows with unique column names.
            targets (list[str]): One or more unique schema columns in the desired label order.
            schema (FeatureSchema): Required columns, including targets, in feature order.
            prediction_mode (str): The prediction mode for the dataset. This determines how windows are created:
                - exogenous tasks exclude the targets from the input windows.
                - autoregressive tasks include the targets in the input windows for feedback.
                - sequence-to-sequence predicts a full sequence of outputs.
                - sequence-to-value predicts each target at the next time step.
            sequence_length (int): The length of the input sequences (window size).
            feature_scaler (str | DragonScaler): "fit" to fit a new scaler, "none" for no scaling, or an existing DragonScaler instance.
            validation_size (float | None): Fraction of data to use for validation.
            test_size (float | None): Fraction of data to use for testing.
            verbose (int): Verbosity level for logging (0: errors only, 1: warnings, 2: info, 3: detailed).

        Raises:
            ValueError: If required columns are missing, names are duplicated in the
                DataFrame, schema or targets, or targets are empty or outside the schema.
            TypeError: If a target column is not numeric.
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
        
        if sequence_length <= 0:
            _LOGGER.error(f"sequence_length must be strictly greater than 0. Received: {sequence_length}")
            raise ValueError()
        
        if not targets:
            message = "The 'targets' list cannot be empty. You must specify at least one target column."
            _LOGGER.error(message)
            raise ValueError(message)
        
        if prediction_mode not in MLTaskKeys.ALL_SEQUENCE_TASKS:
            _LOGGER.error(f"Unrecognized prediction mode: '{prediction_mode}'. Valid modes are: {MLTaskKeys.ALL_SEQUENCE_TASKS}")
            raise ValueError()

        self.prediction_mode = prediction_mode
        self.sequence_length = sequence_length
        self.validation_split = validation_size
        self.test_split = test_size
        
        # --- 1. Validate the full schema, including the sequence targets ---
        result = _resolve_schema_columns(pandas_df.columns.to_list(), schema.feature_names, order="any")
        if not result.ordered_cols:
            message = "The schema must define at least one feature and all feature names must be nonempty strings."
            _LOGGER.error(message)
            raise ValueError(message)

        if result.missing_cols:
            message = f"Required FeatureSchema columns not found in DataFrame: {result.missing_cols}"
            _LOGGER.error(message)
            raise ValueError(message)

        if result.duplicate_cols:
            message = f"Schema Mismatch: Duplicate column names: {result.duplicate_cols}"
            _LOGGER.error(message)
            raise ValueError(message)

        duplicate_targets = [name for name, count in Counter(targets).items() if count > 1]
        if duplicate_targets:
            message = f"Duplicate target names: {duplicate_targets}"
            _LOGGER.error(message)
            raise ValueError(message)

        feature_indices = {name: i for i, name in enumerate(result.ordered_cols)}
        missing_targets = [name for name in targets if name not in feature_indices]
        if missing_targets:
            message = f"Targets not found in FeatureSchema: {missing_targets}"
            _LOGGER.error(message)
            raise ValueError(message)

        if result.unexpected_cols and verbose >= 1:
            _LOGGER.warning(f"Ignoring columns outside the FeatureSchema: {result.unexpected_cols}")

        self._feature_names = result.ordered_cols
        self._target_names = list(targets)
        self._id = f"Seq_{len(self._target_names)}targets"
        self._target_indices = [feature_indices[name] for name in self._target_names]
        
        # Determine target types based on schema
        self._target_types = {
            t: DatasetKeys.TARGET_CATEGORICAL if t in schema.categorical_feature_names else DatasetKeys.TARGET_CONTINUOUS
            for t in self._target_names
        }
        
        # Populate class_map for categorical targets
        self.class_map: dict[str, dict[str, int]] = {}
        self.classes = list() 

        if schema.categorical_mappings:
            for target_col in self._target_names:
                if self._target_types[target_col] == DatasetKeys.TARGET_CATEGORICAL:
                    if target_col in schema.categorical_mappings:
                        self.class_map[target_col] = schema.categorical_mappings[target_col]
                    elif verbose >= 1:
                        _LOGGER.warning(f"Categorical target '{target_col}' lacks a mapping in FeatureSchema.categorical_mappings.")

        # --- 2. Chronological Splitting ---
        # Align column order with schema strictly
        features_df = pandas_df[self._feature_names]
        
        if features_df.isna().any().any():
            _LOGGER.error("Input DataFrame contains NaN values in the required feature columns. Please impute or drop missing values before generating the dataset.")
            raise ValueError()
        
        # Verify that all target columns have a numeric dtype
        for t in self._target_names:
            if not pandas.api.types.is_numeric_dtype(features_df[t]):
                _LOGGER.error(f"Target column '{t}' is not numeric. Ensure categorical targets are numerically encoded before dataset creation.")
                raise TypeError()
        
        total_size = len(features_df)
        
        test_split_idx = int(total_size * (1 - test_size))
        val_split_idx = int(total_size * (1 - test_size - validation_size))
        
        # Early fail
        if val_split_idx <= self.sequence_length:
            _LOGGER.error(
                f"The training split size ({val_split_idx} rows) must be strictly greater than "
                f"the sequence length ({self.sequence_length}). Provide more data, reduce the "
                f"sequence length, or decrease the validation/test split percentages."
            )
            raise ValueError()

        # Report actual held-out rows, excluding the earlier input history.
        if self.prediction_mode in [MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_SEQUENCE,
                                    MLTaskKeys.EXOGENOUS_SEQUENCE_SEQUENCE]:
            for split_name, split_size, holdout_rows in [
                ("validation", self.validation_split, test_split_idx - val_split_idx),
                ("test", self.test_split, total_size - test_split_idx)
            ]:
                if split_size > 0 and holdout_rows < self.sequence_length:
                    _LOGGER.error(
                        f"The {split_name} holdout contains {holdout_rows} rows, but "
                        f"sequence-to-sequence evaluation requires at least "
                        f"sequence_length={self.sequence_length} rows for one full target window. "
                        f"Increase {split_name}_size to include at least {self.sequence_length} "
                        f"held-out rows, or reduce sequence_length to fit within the holdout."
                    )
                    raise ValueError()
        
        # Train sequence
        X_train = features_df.iloc[:val_split_idx]
        
        # Last sequence from dataset
        if total_size >= self.sequence_length:
            # Own just the last window; a view could retain the whole input frame.
            self._last_dataset_sequence = features_df.iloc[-self.sequence_length:].to_numpy(dtype=numpy.float32, copy=True)
        else:
            _LOGGER.error("The total dataset size is smaller than the specified sequence length. Cannot extract a valid last sequence.")
            raise ValueError()
        
        # Sequence-to-value targets follow a full input window. Sequence-to-sequence
        # targets are shifted by one row, so only one earlier input row is needed for the first target window to start at the held-out boundary.
        history_rows = self._evaluation_history_rows
        start_val = max(0, val_split_idx - history_rows) if self.validation_split > 0 else val_split_idx
        start_test = max(0, test_split_idx - history_rows) if self.test_split > 0 else test_split_idx
        
        X_val = features_df.iloc[start_val : test_split_idx]
        X_test = features_df.iloc[start_test :]
        
        # Placeholder for the shared signature; feature fitting ignores labels.
        dummy_y = pandas.Series(dtype=numpy.float32)
        
        # --- 3. Scale Features and derive a custom Target Scaler ---
        X_train_np, X_val_np, X_test_np = self._apply_feature_scaling_logic(
            feature_scaler, X_train, dummy_y, X_val, X_test, torch.float32, schema, verbose
        )
        
        # Shared helpers return private float32 tensors. NumPy views keep their
        # storage alive for windowing without copying or exposing caller buffers.
        X_train_np = X_train_np.numpy()
        X_val_np = X_val_np.numpy()
        X_test_np = X_test_np.numpy()
        del X_train, X_val, X_test, features_df, dummy_y, pandas_df
        
        # Extract target scaler
        if self.feature_scaler and self.feature_scaler.mean_ is not None and self.feature_scaler.std_ is not None:
            continuous_targets = []
            target_means = []
            target_stds = []
            
            # Map absolute feature indices to relative target indices
            for relative_idx, abs_idx in enumerate(self._target_indices):
                if self.feature_scaler.continuous_feature_indices and abs_idx in self.feature_scaler.continuous_feature_indices:
                    scaler_idx = self.feature_scaler.continuous_feature_indices.index(abs_idx)
                    continuous_targets.append(relative_idx)
                    target_means.append(self.feature_scaler.mean_[scaler_idx].item())
                    target_stds.append(self.feature_scaler.std_[scaler_idx].item())
            
            if continuous_targets:
                # Create a dedicated target scaler scoped ONLY to the model's output size
                self.target_scaler = DragonScaler(
                    mean=torch.tensor(target_means),
                    std=torch.tensor(target_stds),
                    continuous_feature_indices=continuous_targets
                )
            else:
                self.target_scaler = None
        else:
            self.target_scaler = None
            
        # --- 4. Generate Windows ---
        self._train_ds: Optional[_PytorchSequenceDataset] = self._create_windowed_dataset(X_train_np, verbose=verbose)
        del X_train_np
        self._val_ds: Optional[_PytorchSequenceDataset] = self._create_windowed_dataset(X_val_np, verbose=verbose)
        del X_val_np
        self._test_ds: Optional[_PytorchSequenceDataset] = self._create_windowed_dataset(X_test_np, verbose=verbose)
        del X_test_np

        # Update shapes
        self._X_train_shape = torch.Size(self._train_ds._features_np.shape) if self._train_ds else (0,0)
        self._X_val_shape = torch.Size(self._val_ds._features_np.shape) if self._val_ds else (0,0)
        self._X_test_shape = torch.Size(self._test_ds._features_np.shape) if self._test_ds else (0,0)

        self._attach_scalers_to_datasets()

        if verbose >= 2:
            _LOGGER.info("Multivariate feature and label windows successfully generated.")

    @abstractmethod
    def _create_windowed_dataset(self, data: numpy.ndarray, verbose: int = 3) -> _PytorchSequenceDataset:
        """Abstract method to define logic for window striding and feature extraction."""
        pass

    @property
    def _evaluation_history_rows(self) -> int:
        """Returns the input history needed before a held-out target split."""
        if self.prediction_mode in [MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_SEQUENCE,
                                    MLTaskKeys.EXOGENOUS_SEQUENCE_SEQUENCE]:
            return 1
        return self.sequence_length
    
    @property
    def last_dataset_sequence(self) -> numpy.ndarray:
        """
        Returns the final unscaled window of the entire dataset (initial sequence in inference).
        """
        return self._last_dataset_sequence
    
    @property
    def target_types(self) -> dict[str, str]:
        """
        Returns the target types for the dataset. 
                
        Mapping of target names to their types, either 'continuous' or 'categorical'.
        """
        return self._target_types

    def save_dataset_bundle(self, directory: Union[str, Path], verbose: bool = True) -> None:
        """
        Saves the train, validation, and test sets along with all metadata 
        to a single .pth file using dictionary serialization.
        
        Args:
            directory (Union[str, Path]): The directory where the bundle will be saved. 
                Parent directories will be created automatically if they do not exist.
            verbose (bool): Whether to output log messages indicating a successful save.
        """
        save_path = make_fullpath(directory, make=True, enforce="directory")
        safe_mode = self.prediction_mode.replace("-", "_").replace(" ", "_")
        
        dataset_name_suffix = f"{self._id}_{safe_mode}"
        filename = f"{DatasetKeys.DATASET_FILENAME}_{dataset_name_suffix}.pth"
        filepath = save_path / filename

        bundle = {
            SchemaKeys.SCHEMA_DICT: self.schema.to_dict() if self.schema is not None else None,
            DatasetKeys.TRAIN_SUBSET: {
                "features": self.train_dataset.features if self._train_ds else None, # type: ignore
                "labels": self.train_dataset.labels if self._train_ds else None # type: ignore
            },
            DatasetKeys.VALIDATION_SUBSET: {
                "features": self.validation_dataset.features if self._val_ds else None, # type: ignore
                "labels": self.validation_dataset.labels if self._val_ds else None # type: ignore
            },
            DatasetKeys.TEST_SUBSET: {
                "features": self.test_dataset.features if self._test_ds else None, # type: ignore
                "labels": self.test_dataset.labels if self._test_ds else None # type: ignore
            },
            DatasetKeys.FEATURE_NAMES: self.feature_names,
            DatasetKeys.TARGET_NAMES: self.target_names,
            DatasetKeys.TARGET_TYPES: self.target_types,
            DatasetKeys.VALIDATION_SPLIT: self.validation_split,
            DatasetKeys.TEST_SPLIT: self.test_split,
            DatasetKeys.PREDICTION_MODE: self.prediction_mode,
            DatasetKeys.SEQUENCE_LENGTH: self.sequence_length,
            DatasetKeys.EVALUATION_HISTORY_ROWS: self._evaluation_history_rows,
            DatasetKeys.ID: self.id,
            ScalerKeys.FEATURE_SCALER: self.feature_scaler._get_state() if self.feature_scaler else None,
            ScalerKeys.TARGET_SCALER: self.target_scaler._get_state() if self.target_scaler else None,
            DatasetKeys.CLASS_MAP: self.class_map,
            DatasetKeys.CLASSES: list(), # vestige from base class, not used in sequence datasets
            DatasetKeys.LAST_SEQUENCE: self.last_dataset_sequence
        }
        
        torch.save(bundle, filepath)
        if verbose:
            _LOGGER.info(f"Sequence dataset bundle saved to '{filepath.name}'.")
        
        ### Save JSON report ###
        report_filename = f"{DatasetKeys.JSON_REPORT_PREFIX}_{dataset_name_suffix}.json"
        train_split = round(1.0 - self.validation_split - self.test_split, 2)

        report_data = {
            "dataset_id": self.id,
            "prediction_mode": self.prediction_mode,
            "sequence_length": self.sequence_length,
            "number_of_features": self.number_of_features,
            "number_of_targets": self.number_of_targets,
            "feature_names": self.feature_names,
            "target_names": self.target_names,
            "target_types": self.target_types,
            "split_sizes": {
                "train": train_split,
                "validation": self.validation_split,
                "test": self.test_split
            },
            "number_of_windows": {
                "train": self._X_train_shape[0],
                "validation": self._X_val_shape[0],
                "test": self._X_test_shape[0]
            },
            "class_map": self.class_map,
            "scalers": {
                "feature_scaler": self.feature_scaler is not None,
                "target_scaler": self.target_scaler is not None
            }
        }

        save_json(
            data=report_data,
            directory=save_path,
            filename=report_filename,
            verbose=verbose
        )

    @classmethod
    def from_bundle(cls, filepath: Union[str, Path], verbose: bool = True) -> '_BaseSequenceDataset':
        """
        Alternative constructor to instantiate a dataset object from a saved bundle.
        
        Bypasses standard initialization to reconstruct the entire state from a `.pth` 
        file. This includes restoring metadata, reloading `DragonScaler` states, and 
        rebuilding the Custom Dataset instances for the train, validation, and test 
        subsets. If a directory is provided instead of a file, it will attempt to 
        automatically resolve the `.pth` file using the default naming pattern.
        
        Restores the class map on each reconstructed subset. 
        
        Args:
            filepath (Union[str, Path]): The direct path to the `.pth` file, or a 
                directory containing exactly one matching dataset bundle.
            verbose (bool): Whether to log the loading process.
        
        Returns:
            DragonDatasetSequence: An instance of the class fully populated with the loaded datasets, scalers, and metadata.
        """
        target_filepath = make_fullpath(filepath, make=False)
        
        if not target_filepath.is_file():
            if target_filepath.is_dir():
                expected_pattern = f"{DatasetKeys.DATASET_FILENAME}_Seq_*.pth"
                matching_files = list(target_filepath.glob(expected_pattern))
                if not matching_files:
                    _LOGGER.error(f"No files matching pattern '{expected_pattern}' found in directory '{target_filepath}'.")
                    raise FileNotFoundError()
                elif len(matching_files) > 1:
                    _LOGGER.error(f"Multiple files matching pattern '{expected_pattern}' found in directory '{target_filepath}'. Please specify the exact file to load.")
                    raise FileNotFoundError()
                else:
                    target_filepath = matching_files[0]
            else:
                _LOGGER.error(f"Provided path '{target_filepath}' is neither a valid file nor a directory.")
                raise FileNotFoundError()
            
        bundle = torch.load(target_filepath, weights_only=False, map_location='cpu')
        instance = cls.__new__(cls)
        
        # Attributes
        instance._train_ds = None
        instance._val_ds = None
        instance._test_ds = None
        instance._X_train_shape = (0,0)
        instance._X_val_shape = (0,0)
        instance._X_test_shape = (0,0)
        instance._y_train_shape = (0,)
        instance._y_val_shape = (0,)
        instance._y_test_shape = (0,)

        # Metadata
        instance.prediction_mode = bundle.get(DatasetKeys.PREDICTION_MODE)
        instance.sequence_length = bundle.get(DatasetKeys.SEQUENCE_LENGTH)
        instance.validation_split = bundle.get(DatasetKeys.VALIDATION_SPLIT, 0.0)
        instance.test_split = bundle.get(DatasetKeys.TEST_SPLIT, 0.0)
        schema_data = bundle.get(SchemaKeys.SCHEMA_DICT)
        instance.schema = FeatureSchema.from_dict(schema_data) if schema_data is not None else None
        instance._feature_names = list(instance.schema.feature_names) if instance.schema is not None else bundle.get(DatasetKeys.FEATURE_NAMES, [])
        instance._target_names = bundle.get(DatasetKeys.TARGET_NAMES, [])
        instance._id = bundle.get(DatasetKeys.ID, "")
        instance.class_map = bundle.get(DatasetKeys.CLASS_MAP, {})
        instance.classes = list() # not used in sequence datasets
        instance._target_types = bundle.get(DatasetKeys.TARGET_TYPES, {})
        instance._last_dataset_sequence = bundle.get(DatasetKeys.LAST_SEQUENCE)

        # Older bundles used sequence_length rows of history for every mode.
        saved_history_rows = bundle.get(DatasetKeys.EVALUATION_HISTORY_ROWS, instance.sequence_length)
        expected_history_rows = instance._evaluation_history_rows
        if saved_history_rows not in [expected_history_rows, instance.sequence_length]:
            _LOGGER.error(f"Unsupported evaluation history length in dataset bundle: {saved_history_rows}.")
            raise ValueError()
        windows_to_skip = saved_history_rows - expected_history_rows

        # scalers
        f_scaler_state = bundle.get(ScalerKeys.FEATURE_SCALER)
        t_scaler_state = bundle.get(ScalerKeys.TARGET_SCALER)

        if f_scaler_state:
            instance.feature_scaler = DragonScaler.load(f_scaler_state, verbose=False)
        else:
            instance.feature_scaler = None

        if t_scaler_state:
            instance.target_scaler = DragonScaler.load(t_scaler_state, verbose=False)
        else:
            instance.target_scaler = None

        # Reconstruct datasets
        def _build_ds(split_key: str):
            split_data = bundle.get(split_key)
            if split_data and split_data.get("features") is not None and split_data.get("labels") is not None:
                features = split_data["features"]
                labels = split_data["labels"]
                if split_key in [DatasetKeys.VALIDATION_SUBSET, DatasetKeys.TEST_SUBSET] and windows_to_skip:
                    removed_windows = min(windows_to_skip, len(features))
                    features = features[windows_to_skip:]
                    labels = labels[windows_to_skip:]
                    if verbose and removed_windows:
                        _LOGGER.warning(
                            f"Removed {removed_windows} leading windows from legacy '{split_key}' "
                            f"because their targets cross the split boundary. {len(features)} windows remain."
                        )
                ds = _PytorchSequenceDataset(
                    features=features.numpy(),
                    labels=labels.numpy(),
                    labels_dtype=labels.dtype,
                    features_dtype=features.dtype,
                    feature_names=instance.feature_names,
                    target_names=instance._target_names,
                    target_types=instance._target_types,
                )
                ds._class_map = instance.class_map
                ds._feature_scaler = instance.feature_scaler
                ds._target_scaler = instance.target_scaler
                setattr(ds, "schema", instance.schema)
                setattr(ds, "sequence_length", instance.sequence_length)
                setattr(ds, "last_dataset_sequence", instance.last_dataset_sequence)
                return ds, features.shape, labels.shape
            return None, (0,0), (0,)

        instance._train_ds, instance._X_train_shape, instance._y_train_shape = _build_ds(DatasetKeys.TRAIN_SUBSET)
        instance._val_ds, instance._X_val_shape, instance._y_val_shape = _build_ds(DatasetKeys.VALIDATION_SUBSET)
        instance._test_ds, instance._X_test_shape, instance._y_test_shape = _build_ds(DatasetKeys.TEST_SUBSET)

        if instance.prediction_mode in [MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_SEQUENCE,
                                       MLTaskKeys.EXOGENOUS_SEQUENCE_SEQUENCE]:
            for split_name, split_size, subset in [
                ("validation", instance.validation_split, instance._val_ds),
                ("test", instance.test_split, instance._test_ds)
            ]:
                if split_size > 0 and (subset is None or len(subset) == 0):
                    _LOGGER.error(
                        f"The loaded {split_name} dataset has no valid sequence-to-sequence windows. "
                        f"Increase {split_name}_size to include at least "
                        f"sequence_length={instance.sequence_length} held-out rows, or reduce "
                        f"sequence_length to fit within the holdout, then rebuild the dataset bundle."
                    )
                    raise ValueError()
        
        if verbose:
            _LOGGER.info(
                f"Dataset loaded from '{target_filepath.name}'.\n"
                f"{repr(instance)}"
            )
        
        return instance

    def __repr__(self) -> str:
        s = f"<{self.__class__.__name__} (ID: '{self.id}')>\n"
        s += f"  Prediction Mode: {self.prediction_mode}\n"
        s += f"  Sequence Length (Window): {self.sequence_length}\n"
        s += f"  Targets: {len(self._target_names)}\n"
        s += f"  Features: {self.number_of_features}\n"
        s += f"  Feature-Scaler: {'Present' if self.feature_scaler else 'None'}\n"
        s += f"  Target-Scaler: {'Present' if self.target_scaler else 'None'}\n"
        
        if self._train_ds: s += f"  Train Windows: {len(self._train_ds)}\n"
        if self._val_ds: s += f"  Validation Windows: {len(self._val_ds)}\n"
        if self._test_ds: s += f"  Test Windows: {len(self._test_ds)}\n"
        return s
