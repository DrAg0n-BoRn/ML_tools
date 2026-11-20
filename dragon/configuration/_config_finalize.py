from typing import Optional
import numpy as np

from .._core import get_logger
from ..path_manager import sanitize_filename
from ..keys._keys import MLTaskKeys, MagicWords, DatasetKeys


_LOGGER = get_logger("Finalized Configuration")


__all__ = [
    # --- Finalize Configs ---
    "FinalizeBinaryClassification",
    "FinalizeBinarySegmentation",
    "FinalizeBinaryImageClassification",
    "FinalizeMultiClassClassification",
    "FinalizeMultiClassImageClassification",
    "FinalizeMultiClassSegmentation",
    "FinalizeMultiLabelBinaryClassification",
    "FinalizeMultiTargetRegression",
    "FinalizeRegression",
    "FinalizeObjectDetection",
    "FinalizeAutoregressiveSequenceSequence",
    "FinalizeAutoregressiveSequenceValue",
    "FinalizeExogenousSequenceSequence",
    "FinalizeExogenousSequenceValue",
    "FinalizeAutoencoder",
    "FinalizeTabularDiffusion"
]

# -------- Finalize classes --------
class _FinalizeModelTraining:
    """
    Base class for finalizing model training.

    This class is not intended to be instantiated directly. Instead, use one of its specific subclasses.

    Tabular, sequence and vision trainers now create a self-contained FinalizedFile.
    Model configuration, schema, scalers and the vision inference recipe are collected
    from the model and training dataset. Additional metadata is saved under custom_metadata.

    For custom datasets, **kwargs can explicitly supply schema (FeatureSchema or dict),
    feature_scaler and target_scaler (DragonScaler, state dict, or None), and
    feature_scaling_enabled / target_scaling_enabled (bool). When a custom dataset
    does not expose scalers, declare unscaled data using explicit None scalers or False flags.
    Vision datasets can supply transform_recipe (dict) and custom models can supply
    in_channels (int) when these are unavailable from the dataset and model.
    Dataset-derived constructor arguments default to None and are resolved during
    finalization. Explicit structural metadata must agree with the training dataset
    and model; an explicit forecasting window may replace the dataset's default.
    Missing required metadata is reported before writing the file. Filename and
    binary classification thresholds remain explicit user inputs.
    """
    def __init__(self,
                 filename: str,
                 **kwargs
                 ) -> None:
        self.filename = _validate_string(string=filename, attribute_name="filename", extension=".pth")
        self.target_name: Optional[str] = None
        self.target_names: Optional[list[str]] = None
        self.classification_threshold: Optional[float] = None
        self.class_map: Optional[dict[str,int]] = None
        self.initial_sequence: Optional[np.ndarray] = None
        self.sequence_length: Optional[int] = None
        self.task: str = MagicWords.UNKNOWN
        
        # Dynamically attach any extra arbitrary metadata
        for key, value in kwargs.items():
            setattr(self, key, value)


class FinalizeRegression(_FinalizeModelTraining):
    """Parameters for finalizing a single-target regression model."""
    def __init__(self,
                 filename: str,
                 target_name: Optional[str] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): The name of the file to be saved.
            target_name (str | None): Target name. None uses the training dataset's target name.
                Supply this when a custom dataset does not expose target names.
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, **kwargs)
        if target_name is not None:
            self.target_name = _validate_string(string=target_name, attribute_name="Target name")
        self.task = MLTaskKeys.REGRESSION
    
    
class FinalizeMultiTargetRegression(_FinalizeModelTraining):
    """Parameters for finalizing a multi-target regression model."""
    def __init__(self,
                 filename: str,
                 target_names: Optional[list[str]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): The name of the file to be saved.
            target_names (list[str] | None): Ordered target names. None uses the training dataset.
                Supply these in model-output order when a custom dataset lacks target names.
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, **kwargs)
        if target_names is not None:
            self.target_names = _validate_target_names(target_names)
        self.task = MLTaskKeys.MULTITARGET_REGRESSION


class FinalizeBinaryClassification(_FinalizeModelTraining):
    """Parameters for finalizing a binary classification model."""
    def __init__(self,
                 filename: str,
                 classification_threshold: float,
                 target_name: Optional[str] = None,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): The name of the file to be saved.
            classification_threshold (float): The cutoff threshold for classifying as the positive class.
            target_name (str | None): Target name. None uses the training dataset's target name.
                Supply this when a custom dataset does not expose target names.
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses the training dataset's class map. Supply this when unavailable
                from a custom dataset (e.g., {'cat': 0, 'dog': 1}).
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, **kwargs)
        if target_name is not None:
            self.target_name = _validate_string(string=target_name, attribute_name="Target name")
        self.classification_threshold = _validate_threshold(classification_threshold)
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)
        self.task = MLTaskKeys.BINARY_CLASSIFICATION


class FinalizeMultiClassClassification(_FinalizeModelTraining):
    """Parameters for finalizing a multi-class classification model."""
    def __init__(self,
                 filename: str,
                 target_name: Optional[str] = None,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): The name of the file to be saved.
            target_name (str | None): Target name. None uses the training dataset's target name.
                Supply this when a custom dataset does not expose target names.
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses the training dataset's class map. Supply this when unavailable
                from a custom dataset (e.g., {'cat': 0, 'dog': 1}).
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, **kwargs)
        if target_name is not None:
            self.target_name = _validate_string(string=target_name, attribute_name="Target name")
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)
        self.task = MLTaskKeys.MULTICLASS_CLASSIFICATION
    
    
class FinalizeBinaryImageClassification(_FinalizeModelTraining):
    """Parameters for finalizing a binary image classification model."""
    def __init__(self,
                 filename: str,
                 classification_threshold: float,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): The name of the file to be saved.
            classification_threshold (float): The cutoff threshold for
                classifying as the positive class.
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses the training dataset's class map. Supply this when unavailable
                from a custom dataset (e.g., {'cat': 0, 'dog': 1}).
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, **kwargs)
        self.classification_threshold = _validate_threshold(classification_threshold)
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)
        self.task = MLTaskKeys.BINARY_IMAGE_CLASSIFICATION


class FinalizeMultiClassImageClassification(_FinalizeModelTraining):
    """Parameters for finalizing a multi-class image classification model."""
    def __init__(self,
                 filename: str,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): The name of the file to be saved.
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses the training dataset's class map. Supply this when unavailable
                from a custom dataset (e.g., {'cat': 0, 'dog': 1}).
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, **kwargs)
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)
        self.task = MLTaskKeys.MULTICLASS_IMAGE_CLASSIFICATION
    
    
class FinalizeMultiLabelBinaryClassification(_FinalizeModelTraining):
    """Parameters for finalizing a multi-label binary classification model."""
    def __init__(self,
                 filename: str,
                 classification_threshold: float,
                 target_names: Optional[list[str]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): The name of the file to be saved.
            classification_threshold (float): The cutoff threshold for classifying as the positive class.
            target_names (list[str] | None): Ordered target names. None uses the training dataset.
                Supply these in model-output order when a custom dataset lacks target names.
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, **kwargs)
        if target_names is not None:
            self.target_names = _validate_target_names(target_names)
        self.classification_threshold = _validate_threshold(classification_threshold)
        self.task = MLTaskKeys.MULTILABEL_BINARY_CLASSIFICATION


class FinalizeBinarySegmentation(_FinalizeModelTraining):
    """Parameters for finalizing a binary segmentation model."""
    def __init__(self,
                 filename: str,
                 classification_threshold: float,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): The name of the file to be saved.
            classification_threshold (float): The cutoff threshold for classifying as the positive class (mask).
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses the training dataset's class map. Supply this when unavailable
                from a custom dataset (e.g., {'background': 0, 'object': 1}).
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, **kwargs)
        self.classification_threshold = _validate_threshold(classification_threshold)
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)
        self.task = MLTaskKeys.BINARY_SEGMENTATION
    
    
class FinalizeMultiClassSegmentation(_FinalizeModelTraining):
    """Parameters for finalizing a multi-class segmentation model."""
    def __init__(self,
                 filename: str,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): The name of the file to be saved.
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses the training dataset's class map. Supply this when unavailable.
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, **kwargs)
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)
        self.task = MLTaskKeys.MULTICLASS_SEGMENTATION


class FinalizeObjectDetection(_FinalizeModelTraining):
    """Parameters for finalizing an object detection model."""
    def __init__(self,
                 filename: str,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): The name of the file to be saved.
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses class maps from training and validation. Supply missing names
                for custom datasets (e.g., {'background': 0, 'cat': 1, 'dog': 2}).
                Foreground IDs must be positive. Zero is reserved for background.
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, **kwargs)
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)
        self.task = MLTaskKeys.OBJECT_DETECTION



class _FinalizeSequencePrediction(_FinalizeModelTraining):
    """
    Internal base class for finalizing sequence prediction models.
    Validates explicit metadata and defers omitted values to the bundle collector.
    """
    def __init__(self,
                 filename: str,
                 target_types: Optional[dict[str, str]] = None,
                 last_dataset_sequence: Optional[np.ndarray] = None,
                 *,
                 task: str,
                 sequence_length: Optional[int] = None,
                 **kwargs
                 ) -> None:
        super().__init__(filename=filename, **kwargs)
        
        self.target_types: Optional[dict[str, str]] = None
        if self.target_names is not None:
            self.target_names = _validate_target_names(self.target_names)
        if target_types is not None:
            if not isinstance(target_types, dict) or not target_types:
                _LOGGER.error("target_types must be a non-empty dictionary mapping target names to "
                              "'continuous' or 'categorical', or None to collect them automatically.")
                raise ValueError()
            names = _validate_target_names(list(target_types))
            if any(value not in (DatasetKeys.TARGET_CONTINUOUS, DatasetKeys.TARGET_CATEGORICAL)
                   for value in target_types.values()):
                _LOGGER.error("Each target type must be 'continuous' or 'categorical'.")
                raise ValueError()
            if self.target_names is not None and self.target_names != names:
                _LOGGER.error("target_names must match the names and ordering in target_types.")
                raise ValueError()
            self.target_names = names
            self.target_types = target_types.copy()

        if sequence_length is not None and (type(sequence_length) is not int or sequence_length <= 0):
            _LOGGER.error("sequence_length must be a positive integer or None.")
            raise ValueError()
        self.sequence_length = sequence_length

        if last_dataset_sequence is not None:
            if self.initial_sequence is not None and not np.array_equal(self.initial_sequence, last_dataset_sequence):
                _LOGGER.error("initial_sequence and last_dataset_sequence cannot specify different windows.")
                raise ValueError()
            self.initial_sequence = last_dataset_sequence
        if self.initial_sequence is not None:
            if not isinstance(self.initial_sequence, np.ndarray):
                _LOGGER.error("last_dataset_sequence must be a 2D numpy array or None.")
                raise TypeError()
            if self.initial_sequence.ndim != 2 or any(size == 0 for size in self.initial_sequence.shape):
                _LOGGER.error("last_dataset_sequence must have a non-empty shape (sequence_length, num_features).")
                raise ValueError()
            if self.sequence_length is not None and self.sequence_length != self.initial_sequence.shape[0]:
                _LOGGER.error("sequence_length does not match the number of rows in last_dataset_sequence.")
                raise ValueError()
            self.sequence_length = self.initial_sequence.shape[0]
        self.task = task


class FinalizeAutoregressiveSequenceSequence(_FinalizeSequencePrediction):
    """Parameters for finalizing an autoregressive sequence-to-sequence prediction model."""
    def __init__(self,
                 filename: str,
                 target_types: Optional[dict[str, str]] = None,
                 last_dataset_sequence: Optional[np.ndarray] = None,
                 *,
                 sequence_length: Optional[int] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): The name of the file to be saved.
            target_types (dict[str, str] | None): Ordered target names mapped to 'continuous'
                or 'categorical'. None collects the target metadata during finalization.
            last_dataset_sequence (np.ndarray | None): Unscaled default forecasting window,
                shaped (sequence_length, full_schema_width), including exogenous targets.
                None uses the dataset's last window when available. If neither is provided,
                a window must be supplied when forecasting.
            sequence_length (int | None): Required input length. None uses the supplied window
                length or collects it from the dataset or model. Custom pipelines must supply
                it when no source is available.
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, 
                         target_types=target_types, 
                         last_dataset_sequence=last_dataset_sequence, 
                         task=MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_SEQUENCE,
                         sequence_length=sequence_length,
                         **kwargs)


class FinalizeAutoregressiveSequenceValue(_FinalizeSequencePrediction):
    """Parameters for finalizing an autoregressive sequence-to-value prediction model."""
    def __init__(self,
                 filename: str,
                 target_types: Optional[dict[str, str]] = None,
                 last_dataset_sequence: Optional[np.ndarray] = None,
                 *,
                 sequence_length: Optional[int] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): The name of the file to be saved.
            target_types (dict[str, str] | None): Ordered target names mapped to 'continuous'
                or 'categorical'. None collects the target metadata during finalization.
            last_dataset_sequence (np.ndarray | None): Unscaled default forecasting window,
                shaped (sequence_length, full_schema_width), including exogenous targets.
                None uses the dataset's last window when available. If neither is provided,
                a window must be supplied when forecasting.
            sequence_length (int | None): Required input length. None uses the supplied window
                length or collects it from the dataset or model. Custom pipelines must supply
                it when no source is available.
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, 
                         target_types=target_types,
                         last_dataset_sequence=last_dataset_sequence, 
                         task=MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_VALUE,
                         sequence_length=sequence_length,
                         **kwargs)


class FinalizeExogenousSequenceSequence(_FinalizeSequencePrediction):
    """Parameters for finalizing an exogenous sequence-to-sequence prediction model."""
    def __init__(self,
                 filename: str,
                 target_types: Optional[dict[str, str]] = None,
                 last_dataset_sequence: Optional[np.ndarray] = None,
                 *,
                 sequence_length: Optional[int] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters for an exogenous model.
        
        Args:
            filename (str): The name of the file to be saved.
            target_types (dict[str, str] | None): Ordered target names mapped to 'continuous'
                or 'categorical'. None collects the target metadata during finalization.
            last_dataset_sequence (np.ndarray | None): Unscaled default forecasting window,
                shaped (sequence_length, full_schema_width), including exogenous targets.
                None uses the dataset's last window when available. If neither is provided,
                a window must be supplied when forecasting.
            sequence_length (int | None): Required input length. None uses the supplied window
                length or collects it from the dataset or model. Custom pipelines must supply
                it when no source is available.
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, 
                         target_types=target_types, 
                         last_dataset_sequence=last_dataset_sequence, 
                         task=MLTaskKeys.EXOGENOUS_SEQUENCE_SEQUENCE,
                         sequence_length=sequence_length,
                         **kwargs)


class FinalizeExogenousSequenceValue(_FinalizeSequencePrediction):
    """Parameters for finalizing an exogenous sequence-to-value prediction model."""
    def __init__(self,
                 filename: str,
                 target_types: Optional[dict[str, str]] = None,
                 last_dataset_sequence: Optional[np.ndarray] = None,
                 *,
                 sequence_length: Optional[int] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters for an exogenous model.
        
        Args:
            filename (str): The name of the file to be saved.
            target_types (dict[str, str] | None): Ordered target names mapped to 'continuous'
                or 'categorical'. None collects the target metadata during finalization.
            last_dataset_sequence (np.ndarray | None): Unscaled default forecasting window,
                shaped (sequence_length, full_schema_width), including exogenous targets.
                None uses the dataset's last window when available. If neither is provided,
                a window must be supplied when forecasting.
            sequence_length (int | None): Required input length. None uses the supplied window
                length or collects it from the dataset or model. Custom pipelines must supply
                it when no source is available.
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename=filename, 
                         target_types=target_types,
                         last_dataset_sequence=last_dataset_sequence, 
                         task=MLTaskKeys.EXOGENOUS_SEQUENCE_VALUE,
                         sequence_length=sequence_length,
                         **kwargs)


class FinalizeAutoencoder(_FinalizeModelTraining):
    """Parameters for finalizing an autoencoder model."""
    def __init__(self, 
                 filename: str,
                 **kwargs) -> None:
        """Initializes the finalization parameters.
        
        Args:
            filename (str): The name of the file to be saved.
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename, **kwargs)
        self.task = MLTaskKeys.AUTOENCODER


class FinalizeTabularDiffusion(_FinalizeModelTraining):
    """Parameters for finalizing a tabular diffusion model."""
    def __init__(self, 
                 filename: str,
                 **kwargs) -> None:
        """Initializes the finalization parameters.
        
        Args:
            filename (str): The name of the file to be saved.
            **kwargs: Additional arbitrary metadata to be attached to the finalized configuration.
        """
        super().__init__(filename, **kwargs)
        self.task = MLTaskKeys.DIFFUSION





#### Helper functions for validation in finalize classes ####
def _validate_string(string: str, attribute_name: str, extension: Optional[str]=None) -> str:
    """Helper for finalize classes"""
    if not isinstance(string, str):
        _LOGGER.error(f"{attribute_name} must be a string.")
        raise TypeError()

    if extension:
        safe_name = sanitize_filename(string)
        
        if not safe_name.endswith(extension):
            safe_name += extension
    else:
        safe_name = string
            
    return safe_name

def _validate_target_names(names: list[str]) -> list[str]:
    """Validate an explicit target layout without treating empty metadata as omitted."""
    if not isinstance(names, list):
        _LOGGER.error("target_names must be a list of strings or None.")
        raise TypeError()
    if not names:
        _LOGGER.error("target_names cannot be empty. Use None to collect them automatically.")
        raise ValueError()
    validated = [_validate_string(name, "Target name") for name in names]
    if any(not name.strip() for name in validated) or len(set(validated)) != len(validated):
        _LOGGER.error("Target names must be non-empty and unique.")
        raise ValueError()
    return validated

def _validate_threshold(threshold: float) -> float:
    """Helper for finalize classes"""
    if not isinstance(threshold, float):
        _LOGGER.error(f"Classification threshold must be a float.")
        raise TypeError()
    elif not np.isfinite(threshold) or threshold < 0.1 or threshold > 0.9:
        _LOGGER.error(f"Classification threshold must be in the range [0.1, 0.9]")
        raise ValueError()
    
    return threshold

def _validate_class_map(map_dict: dict[str, int]):
    """Helper for finalize classes"""
    if not isinstance(map_dict, dict):
        _LOGGER.error(f"Class map must be a dictionary, but got {type(map_dict)}.")
        raise TypeError()
    
    if not map_dict:
        _LOGGER.error("Class map dictionary cannot be empty.")
        raise ValueError()

    for key, val in map_dict.items():
        if not isinstance(key, str):
            _LOGGER.error(f"All keys in the class map must be strings, but found key: {key} ({type(key)}).")
            raise TypeError()
        if not isinstance(val, int):
            _LOGGER.error(f"All values in the class map must be integers, but for key '{key}' found value: {val} ({type(val)}).")
            raise TypeError()
            
    return map_dict

