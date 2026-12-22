import torch
from torch.utils.data import Dataset
import pandas
import numpy
from typing import Union, Optional, Self
from abc import ABC
from pathlib import Path
from sklearn.model_selection import train_test_split

from ..IO import save_list_strings, save_json
from ..scaler import DragonScaler
from ..schema import FeatureSchema
from .._dataset_preparation import _split_classification_indices

from ..path_manager import make_fullpath, sanitize_filename
from .._core import get_logger
from ..keys._keys import DatasetKeys, ScalerKeys, SchemaKeys


_LOGGER = get_logger("DragonDataset")


__all__ = [
    "_BaseDatasetMaker",
    "_BaseTabularDataset",
    "_PytorchDataset",
]


# --- Internal Helper Class ---
class _FeatureFrameDataset(Dataset):
    """Expose training rows to DragonScaler without copying the full frame.

    The scaler ignores labels. Batched fetching retains its existing row order
    and batch size while converting only the requested rows to float32.
    """
    def __init__(self, features: pandas.DataFrame):
        self._frame = features

    def __len__(self):
        return len(self._frame)

    def __getitem__(self, index):
        values = self._frame.iloc[index:index + 1].to_numpy(dtype=numpy.float32, copy=True)
        return torch.from_numpy(values[0]), 0

    def __getitems__(self, indices):
        values = self._frame.iloc[indices].to_numpy(dtype=numpy.float32, copy=True)
        batch = torch.from_numpy(values)
        return [(row, 0) for row in batch]


class _PytorchDataset(Dataset):
    """
    Internal helper class to create a PyTorch Dataset.
    Converts numpy/pandas data into tensors for model consumption.
    """
    def __init__(self, features: Union[torch.Tensor, numpy.ndarray, pandas.DataFrame], 
                 labels: Union[torch.Tensor, numpy.ndarray, pandas.Series, pandas.DataFrame],
                 labels_dtype: torch.dtype,
                 features_dtype: torch.dtype = torch.float32,
                 feature_names: Optional[list[str]] = None,
                 target_names: Optional[list[str]] = None):
        
        if isinstance(features, torch.Tensor):
            self.features = features.to(dtype=features_dtype)
        elif isinstance(features, numpy.ndarray):
            self.features = torch.tensor(features, dtype=features_dtype)
        else: # It's a pandas.DataFrame
            self.features = torch.tensor(features.to_numpy(), dtype=features_dtype)

        if isinstance(labels, torch.Tensor):
            self.labels = labels.to(dtype=labels_dtype)
        elif isinstance(labels, numpy.ndarray):
            self.labels = torch.tensor(labels, dtype=labels_dtype)
        elif isinstance(labels, (pandas.Series, pandas.DataFrame)):
            self.labels = torch.tensor(labels.to_numpy(), dtype=labels_dtype)
        else:
            self.labels = torch.tensor(labels, dtype=labels_dtype)
            
        self._feature_names = feature_names
        self._target_names = target_names
        self._classes: list[str] = []
        self._class_map: dict[str,int] = dict()
        self._feature_scaler: Optional[DragonScaler] = None
        self._target_scaler: Optional[DragonScaler] = None
        
    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]
    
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
    def classes(self) -> list[str]:
        return self._classes
    
    @property
    def class_map(self) -> dict[str, int]:
        return self._class_map
    
    @property
    def feature_scaler(self) -> Optional[DragonScaler]:
        return self._feature_scaler
    
    @property
    def target_scaler(self) -> Optional[DragonScaler]:
        return self._target_scaler


# --- Abstract Base Class ---
class _BaseDatasetMaker[DatasetType: Dataset, ClassValue](ABC):
    """
    Abstract base class for dataset makers. Contains shared logic.
    """
    # Bound conversion/transform temporaries without adding public arguments.
    # Final datasets still reside in RAM. DragonScaler.fit keeps its own batch size.
    _PREPROCESSING_BYTES = 8 * 1024 * 1024
    _PREPROCESSING_MAX_ROWS = 8192

    def __init__(self):
        self._train_ds: Optional[DatasetType] = None
        self._val_ds: Optional[DatasetType] = None
        self._test_ds: Optional[DatasetType] = None
        
        self.schema: Optional[FeatureSchema] = None
        self.feature_scaler: Optional[DragonScaler] = None
        self.target_scaler: Optional[DragonScaler] = None
        
        self._id: Optional[str] = None
        self.kind: Optional[str] = None
        self._feature_names: list[str] = []
        self._target_names: list[str] = []
        self._X_train_shape = (0,0)
        self._X_val_shape = (0,0)
        self._X_test_shape = (0,0)
        self._y_train_shape = (0,)
        self._y_val_shape = (0,)
        self._y_test_shape = (0,)
        self.class_map: dict[str, ClassValue] = dict()
        self.classes: list[str] = list()
        self.validation_split: float = 0.0
        self.test_split: float = 0.0

    @classmethod
    def _preprocessing_rows(cls, shape: tuple, dtype: torch.dtype) -> int:
        width = int(numpy.prod(shape[1:])) if len(shape) > 1 else 1
        itemsize = torch.empty((), dtype=dtype).element_size()
        return max(1, min(cls._PREPROCESSING_MAX_ROWS,
                          cls._PREPROCESSING_BYTES // max(1, width * itemsize)))

    @classmethod
    def _owned_tensor(cls, data, dtype: torch.dtype = torch.float32,
                      scaler: Optional[DragonScaler] = None,
                      ensure_2d: bool = False) -> torch.Tensor:
        """Copy rows into final, private CPU storage with bounded temporaries.

        Never share a caller's pandas/NumPy buffers with a finished dataset.
        Tensor results can be passed directly to _PytorchDataset, which already
        accepts tensors without copying when the dtype matches.
        """
        shape = tuple(data.shape)
        if ensure_2d and len(shape) == 1:
            shape = (shape[0], 1)
        result = torch.empty(shape, dtype=dtype, device="cpu")
        numpy_dtype = result.numpy().dtype
        rows = cls._preprocessing_rows(shape, dtype)
        for start in range(0, len(data), rows):
            stop = min(start + rows, len(data))
            if isinstance(data, (pandas.Series, pandas.DataFrame)):
                values = data.iloc[start:stop].to_numpy(dtype=numpy_dtype, copy=True)
                batch = torch.from_numpy(values)
            elif isinstance(data, torch.Tensor):
                batch = data[start:stop].to(device="cpu", dtype=dtype)
            else:
                values = numpy.array(data[start:stop], dtype=numpy_dtype, copy=True)
                batch = torch.from_numpy(values)
            if ensure_2d and batch.ndim == 1:
                batch = batch.reshape(-1, 1)
            if scaler is not None:
                batch = scaler.transform(batch)
            result[start:stop].copy_(batch)
        return result

    @classmethod
    def _scale_owned_tensor(cls, data: torch.Tensor, scaler: DragonScaler) -> torch.Tensor:
        """Reuse private target storage after fitting, never mutate caller data."""
        rows = cls._preprocessing_rows(tuple(data.shape), data.dtype)
        for start in range(0, len(data), rows):
            chunk = data[start:start + rows]
            chunk.copy_(scaler.transform(chunk))
        return data

    def _prepare_feature_scaler(self, 
                        X_train: pandas.DataFrame, 
                        y_train: Union[pandas.Series, pandas.DataFrame], 
                        X_val: pandas.DataFrame,
                        X_test: pandas.DataFrame, 
                        label_dtype: torch.dtype, 
                        schema: FeatureSchema,
                        verbose:int = 3) -> tuple[torch.Tensor, ...]:
        """Internal helper to fit and apply a DragonScaler for FEATURES using a FeatureSchema."""
        continuous_feature_indices: Optional[list[int]] = None

        # Get continuous feature indices *from the schema*
        if schema.continuous_feature_names:
            if verbose >= 3:
                _LOGGER.info("Getting continuous feature indices from schema.")
            try:
                # Convert columns to a standard list for .index()
                train_cols_list = X_train.columns.to_list()
                # Map names from schema to column indices in the training DataFrame
                continuous_feature_indices = [train_cols_list.index(name) for name in schema.continuous_feature_names]
            except ValueError as e: 
                _LOGGER.error(f"Feature name from schema not found in training data columns:\n{e}")
                raise ValueError()
        else:
            if verbose >= 2:
                _LOGGER.info("No continuous features listed in schema. Feature scaler will not be fitted.")

        # continuous_feature_indices is derived
        if self.feature_scaler is None and continuous_feature_indices:
            if verbose >= 3:
                _LOGGER.info("Fitting a new DragonScaler on training features.")
            temp_train_ds = _FeatureFrameDataset(X_train)
            self.feature_scaler = DragonScaler.fit(temp_train_ds, continuous_feature_indices, verbose=verbose)
            del temp_train_ds

        if self.feature_scaler and self.feature_scaler.mean_ is not None:
            if verbose >= 3:
                _LOGGER.info("Applying scaler transformation to train, validation, and test feature sets.")
            return tuple(self._owned_tensor(frame, scaler=self.feature_scaler) for frame in (X_train, X_val, X_test))
        
        if verbose >= 2:
            _LOGGER.info("Feature scaling transformation complete.")

        return tuple(self._owned_tensor(frame) for frame in (X_train, X_val, X_test))
    
    def _prepare_target_scaler(self,
                               y_train: Union[pandas.Series, pandas.DataFrame],
                               y_val: Union[pandas.Series, pandas.DataFrame],
                               y_test: Union[pandas.Series, pandas.DataFrame],
                               verbose: int = 3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Internal helper to fit and apply a DragonScaler for TARGETS."""
        
        # Keep the existing full-tensor target statistic calculation. Reuse this
        # owned tensor as the final training labels after the fit has completed.
        y_train_tensor = self._owned_tensor(y_train, ensure_2d=True)

        if self.target_scaler is None:
            if verbose >= 3:
                _LOGGER.info("Fitting a new DragonScaler on training targets.")
            self.target_scaler = DragonScaler.fit_tensor(y_train_tensor, verbose=verbose)
            
        if self.target_scaler and self.target_scaler.mean_ is not None:
            if verbose >= 3:
                 _LOGGER.info("Applying scaler transformation to train, validation, and test targets.")
            self._scale_owned_tensor(y_train_tensor, self.target_scaler)
            y_val_tensor = self._owned_tensor(y_val, scaler=self.target_scaler, ensure_2d=True)
            y_test_tensor = self._owned_tensor(y_test, scaler=self.target_scaler, ensure_2d=True)
            return y_train_tensor, y_val_tensor, y_test_tensor
        
        if verbose >= 2:
            _LOGGER.info("Target scaling transformation complete.")

        return (y_train_tensor, self._owned_tensor(y_val, ensure_2d=True),
                self._owned_tensor(y_test, ensure_2d=True))
    
    def _perform_random_splits(self, features_df: pandas.DataFrame, 
                               target_data: Union[pandas.Series, pandas.DataFrame], 
                               test_size: float, 
                               validation_size: float, 
                               random_state: int,
                               stratify: bool = False) -> tuple:
        """Split aligned row positions, optionally stratifying a single classification target."""
        if stratify is False:
            # Preserve the original two-stage permutation and rounding for random splits.
            indices = numpy.arange(len(features_df))
            empty_indices = indices[:0]
            if test_size > 0.0:
                train_val_indices, test_indices = train_test_split(
                    indices, test_size=test_size, random_state=random_state
                )
            else:
                train_val_indices, test_indices = indices, empty_indices

            if validation_size > 0.0:
                val_split_size = validation_size / (1.0 - test_size)
                train_indices, val_indices = train_test_split(
                    train_val_indices, test_size=val_split_size, random_state=random_state
                )
            else:
                train_indices, val_indices = train_val_indices, empty_indices
        else:
            train_indices, val_indices, test_indices = _split_classification_indices(
                target_data.to_numpy(), validation_size, test_size, random_state, stratify
            )

        if test_size == 0.0 and validation_size == 0.0:
            X_train, y_train = features_df, target_data
        else:
            X_train, y_train = features_df.iloc[train_indices], target_data.iloc[train_indices]
        X_val, y_val = features_df.iloc[val_indices], target_data.iloc[val_indices]
        X_test, y_test = features_df.iloc[test_indices], target_data.iloc[test_indices]
            
        self._X_train_shape, self._X_val_shape, self._X_test_shape = X_train.shape, X_val.shape, X_test.shape
        self._y_train_shape, self._y_val_shape, self._y_test_shape = y_train.shape, y_val.shape, y_test.shape
        
        return X_train, X_val, X_test, y_train, y_val, y_test

    def _apply_feature_scaling_logic(self, feature_scaler_arg: Union[str, DragonScaler],
                                     X_train: pandas.DataFrame, 
                                     y_train: Union[pandas.Series, pandas.DataFrame],
                                     X_val: pandas.DataFrame, 
                                     X_test: pandas.DataFrame,
                                     label_dtype: torch.dtype, 
                                     schema: FeatureSchema, 
                                     verbose: int) -> tuple:
        self.schema = schema
        if feature_scaler_arg == "fit":
            self.feature_scaler = None
            _apply_scaling = True
        elif feature_scaler_arg == "none":
            self.feature_scaler = None
            _apply_scaling = False
        elif isinstance(feature_scaler_arg, DragonScaler):
            self.feature_scaler = feature_scaler_arg
            _apply_scaling = True
        else:
            _LOGGER.error("Invalid feature_scaler argument.")
            raise ValueError()

        if _apply_scaling:
            return self._prepare_feature_scaler(X_train, y_train, X_val, X_test, label_dtype, schema, verbose)
        else:
            if verbose >= 2:
                _LOGGER.info("Features have not been scaled as specified.")
            return tuple(self._owned_tensor(frame) for frame in (X_train, X_val, X_test))

    def _apply_target_scaling_logic(self, target_scaler_arg: Union[str, DragonScaler],
                                    y_train: Union[pandas.Series, pandas.DataFrame],
                                    y_val: Union[pandas.Series, pandas.DataFrame],
                                    y_test: Union[pandas.Series, pandas.DataFrame],
                                    verbose: int) -> tuple:
        if target_scaler_arg == "fit":
            self.target_scaler = None
            _apply_scaling = True
        elif target_scaler_arg == "none":
            self.target_scaler = None
            _apply_scaling = False
        elif isinstance(target_scaler_arg, DragonScaler):
            self.target_scaler = target_scaler_arg
            _apply_scaling = True
        else:
            _LOGGER.error("Invalid target_scaler argument.")
            raise ValueError()

        if _apply_scaling:
            return self._prepare_target_scaler(y_train, y_val, y_test, verbose)
        else:
            return tuple(self._owned_tensor(y) for y in (y_train, y_val, y_test))
    
    def _attach_scalers_to_datasets(self):
        """Helper to attach the master scalers to the child datasets."""
        for ds in [self._train_ds, self._val_ds, self._test_ds]:
            if ds is not None:
                ds._feature_scaler = self.feature_scaler # type: ignore
                ds._target_scaler = self.target_scaler # type: ignore
                setattr(ds, "schema", self.schema)
                if hasattr(self, "sequence_length"):
                    setattr(ds, "sequence_length", getattr(self, "sequence_length"))
                    setattr(ds, "last_dataset_sequence", getattr(self, "last_dataset_sequence"))

    @property
    def train_dataset(self) -> DatasetType:
        """  
        Returns the training dataset.
        """
        if self._train_ds is None: 
            _LOGGER.error("Train Dataset not yet created.")
            raise RuntimeError()
        return self._train_ds
    
    @property
    def validation_dataset(self) -> DatasetType:
        """  
        Returns the validation dataset.
        """
        if self._val_ds is None: 
            _LOGGER.error("Validation Dataset not yet created.")
            raise RuntimeError()
        return self._val_ds

    @property
    def test_dataset(self) -> DatasetType:
        """
        Returns the test dataset.
        """
        if self._test_ds is None: 
            _LOGGER.error("Test Dataset not yet created.")
            raise RuntimeError()
        return self._test_ds

    @property
    def feature_names(self) -> list[str]:
        """
        Returns a list with the feature names.
        """
        return self._feature_names
    
    @property
    def target_names(self) -> list[str]:
        """
        Returns a list with the target names.
        """
        return self._target_names
    
    @property
    def number_of_features(self) -> int:
        """  
        Returns the number of features.
        """
        return len(self._feature_names)
    
    @property
    def number_of_targets(self) -> int:
        """  
        Returns the number of targets.
        """
        return len(self._target_names)

    @property
    def id(self) -> Optional[str]:
        """  
        Returns the dataset ID if set, otherwise None.
        """
        return self._id

    @id.setter
    def id(self, dataset_id: str):
        if not isinstance(dataset_id, str): 
            _LOGGER.error("Dataset ID must be a string.")
            raise ValueError()
        self._id = dataset_id

    def dataframes_info(self) -> None:
        """  
        Prints the shapes of the dataframes after the split.
        """
        print("--- DataFrame Shapes After Split ---")
        print(f"  X_train shape: {self._X_train_shape}, y_train shape: {self._y_train_shape}")
        print(f"  X_val shape:   {self._X_val_shape}, y_val shape:   {self._y_val_shape}")
        print(f"  X_test shape:  {self._X_test_shape}, y_test shape:  {self._y_test_shape}")
        print("------------------------------------")
    
    def save_feature_names(self, directory: Union[str, Path], verbose: bool=True) -> None:
        """  
        Saves the feature names to a text file.
        
        Args:
            directory (str | Path): Directory to save the feature names.
            verbose (bool): Whether to print log messages.
        """
        save_list_strings(list_strings=self._feature_names,
                          directory=directory,
                          filename=DatasetKeys.FEATURE_NAMES,
                          verbose=verbose)
        
    def save_target_names(self, directory: Union[str, Path], verbose: bool=True) -> None:
        """  
        Saves the target names to a text file.
        
        Args:
            directory (str | Path): Directory to save the target names.
            verbose (bool): Whether to print log messages.
        """
        save_list_strings(list_strings=self._target_names,
                          directory=directory,
                          filename=DatasetKeys.TARGET_NAMES,
                          verbose=verbose)

    def save_scaler(self, directory: Union[str, Path], verbose: bool=True) -> None:
        """
        Saves both feature and target scalers (if they exist) to a single .pth file
        using a dictionary structure.
        
        Args:
            directory (str | Path): Directory to save the scaler.
            verbose (bool): Whether to print log messages.
        """
        if self.feature_scaler is None and self.target_scaler is None:
            _LOGGER.warning("No scalers (feature or target) were fitted. Skipping scaler save.")
            return

        if not self.id: 
            _LOGGER.error("Must set the dataset `id` before saving scaler.")
            raise ValueError()
        
        save_path = make_fullpath(directory, make=True, enforce="directory")
        sanitized_id = sanitize_filename(self.id)
        filename = f"{DatasetKeys.SCALER_PREFIX}{sanitized_id}.pth"
        filepath = save_path / filename
        
        # Construct the consolidated dictionary
        combined_state = {}
        
        print_message = "Saved "
        
        if self.feature_scaler:
            combined_state[ScalerKeys.FEATURE_SCALER] = self.feature_scaler._get_state()
            print_message += "feature scaler "
            
        if self.target_scaler:
            if self.feature_scaler:
                print_message += "and "
            combined_state[ScalerKeys.TARGET_SCALER] = self.target_scaler._get_state()
            print_message += "target scaler "
            
        torch.save(combined_state, filepath)
        
        if verbose:
            _LOGGER.info(f"{print_message}to '{filepath.name}'.")
            
    def save_class_map(self, directory: Union[str,Path], verbose: bool=True) -> None:
        """  
        Saves the class map dictionary to a JSON file.
        
        Args:
            directory (str | Path): Directory to save the class map.
            verbose (bool): Whether to print log messages.
        """
        if not self.class_map:
            _LOGGER.warning("No class_map defined. Skipping.")
            return
        
        log_name = f"Class_to_Index_{self.id}" if self.id else "Class_to_Index"
        
        save_json(data=self.class_map,
                  directory=directory,
                  filename=log_name,
                  verbose=False)
        
        if verbose:
            _LOGGER.info(f"Class map for '{self.id}' saved as '{log_name}.json'.")

    def save_artifacts(self, directory: Union[str, Path], verbose: bool=True) -> None:
        """
        Saves all dataset artifacts: feature names, target names, scalers, and class map (if applicable).
        
        Args:
            directory (str | Path): Directory to save artifacts.
            verbose (bool): Whether to print log messages.
        """
        self.save_feature_names(directory=directory, verbose=verbose)
        self.save_target_names(directory=directory, verbose=verbose)
        if self.feature_scaler is not None or self.target_scaler is not None:
            self.save_scaler(directory=directory, verbose=verbose)
        if self.class_map and len(self.class_map) > 0:
            self.save_class_map(directory=directory, verbose=verbose)
            

class _BaseTabularDataset(_BaseDatasetMaker[_PytorchDataset, int]):
    """Shared bundle handling for single-target and multitarget tabular datasets."""

    def save_dataset_bundle(self, directory: Union[str, Path], verbose: bool=True) -> None:
        """
        Saves the train, validation, and test sets along with all metadata 
        to a single .pth file using dictionary serialization.
        
        Aggregates the underlying tensor data, dataset splits, metadata 
        (feature/target names, classes, class maps, dataset ID), and the state 
        dictionaries of any fitted scalers into a single consolidated dictionary, 
        saving it to disk.

        Args:
            directory (Union[str, Path]): The directory where the bundle will be saved. 
                Parent directories will be created automatically if they do not exist.
            verbose (bool): Whether to output log messages indicating a successful save.
        """
        if not self.id: 
            _LOGGER.error("Must set the dataset `id` before saving the dataset bundle.")
            raise ValueError()
        
        save_path = make_fullpath(directory, make=True, enforce="directory")
        
        base_filename = DatasetKeys.DATASET_FILENAME
        sanitized_id = sanitize_filename(self.id)
        
        filename = f"{base_filename}_{sanitized_id}.pth"
        filepath = save_path / filename
        
        bundle = {
            SchemaKeys.SCHEMA_DICT: self.schema.to_dict() if self.schema is not None else None,
            DatasetKeys.TRAIN_SUBSET: {
                "features": self.train_dataset.features if self._train_ds else None,
                "labels": self.train_dataset.labels if self._train_ds else None
            },
            DatasetKeys.VALIDATION_SUBSET: {
                "features": self.validation_dataset.features if self._val_ds else None,
                "labels": self.validation_dataset.labels if self._val_ds else None
            },
            DatasetKeys.TEST_SUBSET: {
                "features": self.test_dataset.features if self._test_ds else None,
                "labels": self.test_dataset.labels if self._test_ds else None
            },
            DatasetKeys.FEATURE_NAMES: self.feature_names,
            DatasetKeys.TARGET_NAMES: self.target_names,
            DatasetKeys.CLASS_MAP: self.class_map,
            DatasetKeys.CLASSES: self.classes,
            DatasetKeys.ID: self.id,
            DatasetKeys.KIND: self.kind,
            DatasetKeys.VALIDATION_SPLIT: self.validation_split,
            DatasetKeys.TEST_SPLIT: self.test_split,
            ScalerKeys.FEATURE_SCALER: self.feature_scaler._get_state() if self.feature_scaler else None,
            ScalerKeys.TARGET_SCALER: self.target_scaler._get_state() if self.target_scaler else None
        }
        
        torch.save(bundle, filepath)
        
        if verbose:
            _LOGGER.info(f"Dataset bundle saved to '{filepath.name}'.")
            
        ### Save JSON report
        report_filename = f"{DatasetKeys.JSON_REPORT_PREFIX}_{sanitized_id}.json"
        train_split = round(1.0 - self.validation_split - self.test_split, 2)
        
        report_data = {
            "dataset_id": self.id,
            "kind": self.kind,
            "number_of_features": self.number_of_features,
            "number_of_targets": self.number_of_targets,
            "feature_names": self.feature_names,
            "target_names": self.target_names,
            "split_sizes": {
                "train": train_split,
                "validation": self.validation_split,
                "test": self.test_split
            },
            "number_of_samples": {
                "train": self._X_train_shape[0],
                "validation": self._X_val_shape[0],
                "test": self._X_test_shape[0]
            },
            "classes": self.classes,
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
    def from_bundle(cls, filepath: Union[str, Path], verbose: bool = True) -> Self:
        """
        Alternative constructor to instantiate a dataset object from a saved bundle.
        
        Bypasses standard initialization to reconstruct the entire state from a `.pth` 
        file. This includes restoring metadata, reloading `DragonScaler` states, and 
        rebuilding the Custom Dataset instances for the train, validation, and test 
        subsets. If a directory is provided instead of a file, it will attempt to 
        automatically resolve the `.pth` file using the default naming pattern.

        Args:
            filepath (Union[str, Path]): The direct path to the `.pth` file, or a 
                directory containing exactly one matching dataset bundle.
            verbose (bool): Whether to log the loading process.

        Returns:
            DragonDataset: An instance of the class fully populated with the loaded 
                datasets, scalers, and metadata.
        """
        target_filepath = make_fullpath(filepath, make=False)
        
        # check if path is a file
        if not target_filepath.is_file():
            # check if it is a directory containing a file with the expected bundle name pattern
            if target_filepath.is_dir():
                expected_pattern = f"{DatasetKeys.DATASET_FILENAME}_*.pth"
                matching_files = list(target_filepath.glob(expected_pattern))
                if not matching_files:
                    _LOGGER.error(f"No files matching pattern '{expected_pattern}' found in directory '{target_filepath}'.")
                    raise FileNotFoundError()
                elif len(matching_files) > 1:
                    _LOGGER.error(f"Multiple files matching pattern '{expected_pattern}' found in directory '{target_filepath}'. Please specify the exact file.")
                    raise FileNotFoundError()
                else:
                    target_filepath = matching_files[0]
            else:
                _LOGGER.error(f"Provided path '{target_filepath}' is neither a file nor a directory.")
                raise FileNotFoundError()
        
        bundle = torch.load(target_filepath, weights_only=False, map_location=torch.device('cpu'))
        
        # Bypass standard __init__ which expects pandas DataFrames
        instance = cls.__new__(cls)
        
        # 1. Initialize base attributes manually
        instance._train_ds = None
        instance._val_ds = None
        instance._test_ds = None
        instance.feature_scaler = None
        instance.target_scaler = None
        instance._X_train_shape = (0,0)
        instance._X_val_shape = (0,0)
        instance._X_test_shape = (0,0)
        instance._y_train_shape = (0,)
        instance._y_val_shape = (0,)
        instance._y_test_shape = (0,)
        
        # 2. Extract Metadata
        schema_data = bundle.get(SchemaKeys.SCHEMA_DICT)
        instance.schema = FeatureSchema.from_dict(schema_data) if schema_data is not None else None
        instance._feature_names = bundle.get(DatasetKeys.FEATURE_NAMES, [])
        instance._target_names = bundle.get(DatasetKeys.TARGET_NAMES, [])
        instance.class_map = bundle.get(DatasetKeys.CLASS_MAP, {})
        instance.classes = bundle.get(DatasetKeys.CLASSES, [])
        instance._id = bundle.get(DatasetKeys.ID, "")
        instance.kind = bundle.get(DatasetKeys.KIND, None)
        instance.validation_split = bundle.get(DatasetKeys.VALIDATION_SPLIT, 0.0)
        instance.test_split = bundle.get(DatasetKeys.TEST_SPLIT, 0.0)
        
        # 3. Reconstruct Scalers
        f_scaler_state = bundle.get(ScalerKeys.FEATURE_SCALER, None)
        t_scaler_state = bundle.get(ScalerKeys.TARGET_SCALER, None)
        
        if f_scaler_state:
            instance.feature_scaler = DragonScaler.load(f_scaler_state, verbose=False)
            
        if t_scaler_state:
            instance.target_scaler = DragonScaler.load(t_scaler_state, verbose=False)
            
        # 4. Reconstruct Datasets
        def _build_ds(split_key: str):
            split_data = bundle.get(split_key)
            if split_data and split_data.get("features") is not None and split_data.get("labels") is not None:
                features = split_data["features"]
                labels = split_data["labels"]
                ds = _PytorchDataset(
                    features=features,
                    labels=labels,
                    labels_dtype=labels.dtype,
                    features_dtype=features.dtype,
                    feature_names=instance._feature_names,
                    target_names=instance._target_names
                )
                ds._classes = instance.classes
                ds._class_map = instance.class_map
                ds._feature_scaler = instance.feature_scaler
                ds._target_scaler = instance.target_scaler
                setattr(ds, "schema", instance.schema)
                return ds, features.shape, labels.shape
            return None, (0,0), (0,)

        instance._train_ds, instance._X_train_shape, instance._y_train_shape = _build_ds(DatasetKeys.TRAIN_SUBSET)
        instance._val_ds, instance._X_val_shape, instance._y_val_shape = _build_ds(DatasetKeys.VALIDATION_SUBSET)
        instance._test_ds, instance._X_test_shape, instance._y_test_shape = _build_ds(DatasetKeys.TEST_SUBSET)
        
        if verbose:
            _LOGGER.info(
                f"Dataset loaded from '{target_filepath.name}'.\n"
                f"{repr(instance)}"
            )

        return instance
