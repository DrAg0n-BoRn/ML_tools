from datetime import datetime
from difflib import get_close_matches
from typing import Any, ClassVar, Optional
import re
import numpy as np

from .._core import get_logger
from ..path_manager import sanitize_filename
from ..keys._keys import MLTaskKeys, MagicWords, DatasetKeys, PyTorchCheckpointKeys as K, ScalerKeys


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


_RESERVED_FIELDS = {K.ARTIFACT_TYPE, K.FORMAT_VERSION, K.PACKAGE_VERSION, K.MODEL_ARCHITECTURE,
                    K.MODEL_STATE, K.EPOCH, K.TASK, K.SCALERS, K.FEATURE_NAMES, K.AUTOENCODER_FINGERPRINT}
_FEATURE_FIELDS = {K.SCHEMA, ScalerKeys.FEATURE_SCALER, K.FEATURE_SCALING_ENABLED}
_TARGET_FIELDS = {ScalerKeys.TARGET_SCALER, K.TARGET_SCALING_ENABLED}
_TABULAR_FIELDS = _FEATURE_FIELDS | _TARGET_FIELDS
_VISION_FIELDS = {K.TRANSFORM_RECIPE, K.IN_CHANNELS, K.CLASS_MAP}
_SEQUENCE_FIELDS = _TABULAR_FIELDS | {K.TARGET_NAMES, K.TARGET_TYPES, K.SEQUENCE_LENGTH, K.INITIAL_SEQUENCE}
_TASK_FIELDS = {
    MLTaskKeys.REGRESSION: _TABULAR_FIELDS | {K.TARGET_NAME, K.DISTRIBUTION_MODE},
    MLTaskKeys.MULTITARGET_REGRESSION: _TABULAR_FIELDS | {K.TARGET_NAMES, K.DISTRIBUTION_MODE},
    MLTaskKeys.BINARY_CLASSIFICATION: _TABULAR_FIELDS | {K.TARGET_NAME, K.CLASS_MAP, K.CLASSIFICATION_THRESHOLD},
    MLTaskKeys.MULTICLASS_CLASSIFICATION: _TABULAR_FIELDS | {K.TARGET_NAME, K.CLASS_MAP},
    MLTaskKeys.MULTILABEL_BINARY_CLASSIFICATION: _TABULAR_FIELDS | {K.TARGET_NAMES, K.CLASSIFICATION_THRESHOLD},
    MLTaskKeys.BINARY_IMAGE_CLASSIFICATION: _VISION_FIELDS | {K.CLASSIFICATION_THRESHOLD},
    MLTaskKeys.MULTICLASS_IMAGE_CLASSIFICATION: _VISION_FIELDS,
    MLTaskKeys.BINARY_SEGMENTATION: _VISION_FIELDS | {K.CLASSIFICATION_THRESHOLD},
    MLTaskKeys.MULTICLASS_SEGMENTATION: _VISION_FIELDS,
    MLTaskKeys.OBJECT_DETECTION: _VISION_FIELDS,
    MLTaskKeys.AUTOENCODER: _FEATURE_FIELDS,
    MLTaskKeys.DIFFUSION: _TARGET_FIELDS | {K.TARGET_NAME},
    **{task: _SEQUENCE_FIELDS for task in MLTaskKeys.ALL_SEQUENCE_TASKS},
}
_KNOWN_FIELDS = {"last_dataset_sequence"}.union(*_TASK_FIELDS.values())


class _FinalizeModelTraining:
    """
    Collects task-specific overrides for a PyTorch FinalizedFile.

    "auto" uses the FinalizedFile prefix, model, task, target and local timestamp at save time.
    Dragon resolves omitted fields from the trainer, training dataset and model.
    Explicit values must agree with those sources, except for the optional forecasting
    window and binary threshold. Omit classification_threshold to use the trainer's
    current threshold, initially 0.5 and updated by evaluate().

    Custom datasets can supply schema, feature_scaler and target_scaler as applicable.
    Use fitted DragonScaler instances or state dictionaries. For unscaled data, pass
    None for the relevant scaler or set feature_scaling_enabled or target_scaling_enabled to False.
    Only custom_metadata accepts arbitrary user fields.
    """
    task: ClassVar[str]
    target_name: Optional[str] = None
    target_names: Optional[list[str]] = None
    classification_threshold: Optional[float] = None
    class_map: Optional[dict[str, int]] = None
    initial_sequence: Optional[np.ndarray] = None
    sequence_length: Optional[int] = None

    def __init__(self, filename: str = MagicWords.AUTO, **kwargs) -> None:
        self._validate_options(kwargs)
        self.filename = _validate_filename(filename)
        self.__dict__.update(kwargs)

    def _validate_options(self, options: dict[str, Any], guided: Optional[bool] = None) -> None:
        """Check user fields before assigning them and again when the model is known."""
        task = type(self).task
        allowed = _TASK_FIELDS[task] | {K.CUSTOM_METADATA}
        if task == MLTaskKeys.DIFFUSION and guided is False:
            allowed = {K.CUSTOM_METADATA}

        for key in options:
            if key in allowed:
                continue
            if key in _RESERVED_FIELDS:
                message = f"'{key}' is reserved and supplied by Dragon during finalization."
            elif key in _KNOWN_FIELDS:
                label = "unguided diffusion" if task == MLTaskKeys.DIFFUSION and guided is False else task
                message = f"'{key}' does not apply to {label}."
            else:
                matches = get_close_matches(key, sorted(allowed | {"filename"}), n=1, cutoff=0.75)
                hint = f" Did you mean '{matches[0]}'?" if matches else ""
                message = (f"Unknown finalization argument '{key}'.{hint} "
                           "Pass user-defined fields inside custom_metadata={...}.")
                _LOGGER.error(message)
                raise TypeError(message)
            _LOGGER.error(message)
            raise ValueError(message)

        if K.CUSTOM_METADATA in options and not isinstance(options[K.CUSTOM_METADATA], dict):
            message = "custom_metadata must be a dictionary."
            _LOGGER.error(message)
            raise TypeError(message)

    def _bundle_options(self, guided: bool) -> dict[str, Any]:
        """Recheck the configuration in case attributes were changed after construction."""
        options = vars(self).copy()
        options.pop("filename", None)
        self._validate_options(options, guided)
        if self.task in MLTaskKeys.ALL_BINARY_TASKS:
            _validate_threshold(self.classification_threshold)
        return options

    def _resolve_filename(self, bundle: dict[str, Any]) -> str:
        """Use validated model and target metadata without mutating reusable configurations."""
        filename = _validate_filename(self.filename)
        if filename != MagicWords.AUTO:
            return filename

        model = bundle[K.MODEL_ARCHITECTURE]["model"].split(".")[-1]
        targets = bundle.get(K.TARGET_NAMES) or []
        target = "_".join(targets) if targets else "no_target"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        # Leave room for the timestamp and the companion inspection report on disk.
        parts = []
        for value in (model, bundle[K.TASK], target):
            safe = re.sub(r"[^\w-]+", "_", value).strip("_-") or "unnamed"
            parts.append(safe.encode("utf-8")[:64].decode("utf-8", errors="ignore"))
        return f"{K.FINALIZEDFILE_PREFIX}-{'-'.join(parts)}-{timestamp}.pth"


class FinalizeRegression(_FinalizeModelTraining):
    """Parameters for finalizing a single-target regression model."""
    task = MLTaskKeys.REGRESSION

    def __init__(self,
                 filename: str = MagicWords.AUTO,
                 target_name: Optional[str] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): "auto" uses the FinalizedFile prefix, model, task, target and timestamp.
                An explicit name accepts an optional .pth extension.
            target_name (str | None): Target name. None uses the training dataset's target name.
                Supply this when a custom dataset does not expose target names.
            **kwargs: Supply missing schema and scaler metadata. Use feature_scaler=None
                and target_scaler=None for unscaled data. Put user fields in custom_metadata={...}.
        """
        super().__init__(filename=filename, **kwargs)
        if target_name is not None:
            self.target_name = _validate_string(string=target_name, attribute_name="Target name")
    
    
class FinalizeMultiTargetRegression(_FinalizeModelTraining):
    """Parameters for finalizing a multi-target regression model."""
    task = MLTaskKeys.MULTITARGET_REGRESSION

    def __init__(self,
                 filename: str = MagicWords.AUTO,
                 target_names: Optional[list[str]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): "auto" uses the FinalizedFile prefix, model, task, target and timestamp.
                An explicit name accepts an optional .pth extension.
            target_names (list[str] | None): Ordered target names. None uses the training dataset.
                Supply these in model-output order when a custom dataset lacks target names.
            **kwargs: Supply missing schema and scaler metadata. Use feature_scaler=None
                and target_scaler=None for unscaled data. Put user fields in custom_metadata={...}.
        """
        super().__init__(filename=filename, **kwargs)
        if target_names is not None:
            self.target_names = _validate_target_names(target_names)


class FinalizeBinaryClassification(_FinalizeModelTraining):
    """Parameters for finalizing a binary classification model."""
    task = MLTaskKeys.BINARY_CLASSIFICATION

    def __init__(self,
                 filename: str = MagicWords.AUTO,
                 classification_threshold: Optional[float] = None,
                 target_name: Optional[str] = None,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): "auto" uses the FinalizedFile prefix, model, task, target and timestamp.
                An explicit name accepts an optional .pth extension.
            classification_threshold (float | None): Optional override in [0.1, 0.9].
                None uses the trainer's threshold, initially 0.5 and updated by evaluate().
            target_name (str | None): Target name. None uses the training dataset's target name.
                Supply this when a custom dataset does not expose target names.
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses the training dataset's class map. Supply this when unavailable
                from a custom dataset (e.g., {'cat': 0, 'dog': 1}).
            **kwargs: Supply missing schema and scaler metadata. Use feature_scaler=None
                and target_scaler=None for unscaled data. Put user fields in custom_metadata={...}.
        """
        super().__init__(filename=filename, **kwargs)
        if target_name is not None:
            self.target_name = _validate_string(string=target_name, attribute_name="Target name")
        self.classification_threshold = _validate_threshold(classification_threshold)
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)


class FinalizeMultiClassClassification(_FinalizeModelTraining):
    """Parameters for finalizing a multi-class classification model."""
    task = MLTaskKeys.MULTICLASS_CLASSIFICATION

    def __init__(self,
                 filename: str = MagicWords.AUTO,
                 target_name: Optional[str] = None,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): "auto" uses the FinalizedFile prefix, model, task, target and timestamp.
                An explicit name accepts an optional .pth extension.
            target_name (str | None): Target name. None uses the training dataset's target name.
                Supply this when a custom dataset does not expose target names.
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses the training dataset's class map. Supply this when unavailable
                from a custom dataset (e.g., {'cat': 0, 'dog': 1}).
            **kwargs: Supply missing schema and scaler metadata. Use feature_scaler=None
                and target_scaler=None for unscaled data. Put user fields in custom_metadata={...}.
        """
        super().__init__(filename=filename, **kwargs)
        if target_name is not None:
            self.target_name = _validate_string(string=target_name, attribute_name="Target name")
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)
    
    
class FinalizeBinaryImageClassification(_FinalizeModelTraining):
    """Parameters for finalizing a binary image classification model."""
    task = MLTaskKeys.BINARY_IMAGE_CLASSIFICATION

    def __init__(self,
                 filename: str = MagicWords.AUTO,
                 classification_threshold: Optional[float] = None,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): "auto" uses the FinalizedFile prefix, model, task, target and timestamp.
                An explicit name accepts an optional .pth extension.
            classification_threshold (float | None): Optional override in [0.1, 0.9].
                None uses the trainer's threshold, initially 0.5 and updated by evaluate().
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses the training dataset's class map. Supply this when unavailable
                from a custom dataset (e.g., {'cat': 0, 'dog': 1}).
            **kwargs: Supply transform_recipe and in_channels if missing.
                Put user fields in custom_metadata={...}.
        """
        super().__init__(filename=filename, **kwargs)
        self.classification_threshold = _validate_threshold(classification_threshold)
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)


class FinalizeMultiClassImageClassification(_FinalizeModelTraining):
    """Parameters for finalizing a multi-class image classification model."""
    task = MLTaskKeys.MULTICLASS_IMAGE_CLASSIFICATION

    def __init__(self,
                 filename: str = MagicWords.AUTO,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): "auto" uses the FinalizedFile prefix, model, task, target and timestamp.
                An explicit name accepts an optional .pth extension.
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses the training dataset's class map. Supply this when unavailable
                from a custom dataset (e.g., {'cat': 0, 'dog': 1}).
            **kwargs: Supply transform_recipe and in_channels if missing.
                Put user fields in custom_metadata={...}.
        """
        super().__init__(filename=filename, **kwargs)
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)
    
    
class FinalizeMultiLabelBinaryClassification(_FinalizeModelTraining):
    """Parameters for finalizing a multi-label binary classification model."""
    task = MLTaskKeys.MULTILABEL_BINARY_CLASSIFICATION

    def __init__(self,
                 filename: str = MagicWords.AUTO,
                 classification_threshold: Optional[float] = None,
                 target_names: Optional[list[str]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): "auto" uses the FinalizedFile prefix, model, task, target and timestamp.
                An explicit name accepts an optional .pth extension.
            classification_threshold (float | None): Optional override in [0.1, 0.9].
                None uses the trainer's threshold, initially 0.5 and updated by evaluate().
            target_names (list[str] | None): Ordered target names. None uses the training dataset.
                Supply these in model-output order when a custom dataset lacks target names.
            **kwargs: Supply missing schema and scaler metadata. Use feature_scaler=None
                and target_scaler=None for unscaled data. Put user fields in custom_metadata={...}.
        """
        super().__init__(filename=filename, **kwargs)
        if target_names is not None:
            self.target_names = _validate_target_names(target_names)
        self.classification_threshold = _validate_threshold(classification_threshold)


class FinalizeBinarySegmentation(_FinalizeModelTraining):
    """Parameters for finalizing a binary segmentation model."""
    task = MLTaskKeys.BINARY_SEGMENTATION

    def __init__(self,
                 filename: str = MagicWords.AUTO,
                 classification_threshold: Optional[float] = None,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): "auto" uses the FinalizedFile prefix, model, task, target and timestamp.
                An explicit name accepts an optional .pth extension.
            classification_threshold (float | None): Optional override in [0.1, 0.9].
                None uses the trainer's threshold, initially 0.5 and updated by evaluate().
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses the training dataset's class map. Supply this when unavailable
                from a custom dataset (e.g., {'background': 0, 'object': 1}).
            **kwargs: Supply transform_recipe and in_channels if missing.
                Put user fields in custom_metadata={...}.
        """
        super().__init__(filename=filename, **kwargs)
        self.classification_threshold = _validate_threshold(classification_threshold)
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)
    
    
class FinalizeMultiClassSegmentation(_FinalizeModelTraining):
    """Parameters for finalizing a multi-class segmentation model."""
    task = MLTaskKeys.MULTICLASS_SEGMENTATION

    def __init__(self,
                 filename: str = MagicWords.AUTO,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): "auto" uses the FinalizedFile prefix, model, task, target and timestamp.
                An explicit name accepts an optional .pth extension.
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses the training dataset's class map. Supply this when unavailable.
            **kwargs: Supply transform_recipe and in_channels if missing.
                Put user fields in custom_metadata={...}.
        """
        super().__init__(filename=filename, **kwargs)
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)


class FinalizeObjectDetection(_FinalizeModelTraining):
    """Parameters for finalizing an object detection model."""
    task = MLTaskKeys.OBJECT_DETECTION

    def __init__(self,
                 filename: str = MagicWords.AUTO,
                 class_map: Optional[dict[str, int]] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): "auto" uses the FinalizedFile prefix, model, task, target and timestamp.
                An explicit name accepts an optional .pth extension.
            class_map (dict[str, int] | None): Class names mapped to integer labels.
                None uses class maps from training and validation. Supply missing names
                for custom datasets (e.g., {'background': 0, 'cat': 1, 'dog': 2}).
                Foreground IDs must be positive. Zero is reserved for background.
            **kwargs: Supply transform_recipe and in_channels if missing.
                Put user fields in custom_metadata={...}.
        """
        super().__init__(filename=filename, **kwargs)
        if class_map is not None:
            self.class_map = _validate_class_map(class_map)


class _FinalizeSequencePrediction(_FinalizeModelTraining):
    """
    Internal base class for finalizing sequence prediction models.
    Validates explicit metadata and defers omitted values to the bundle collector.
    """
    def __init__(self,
                 filename: str = MagicWords.AUTO,
                 target_types: Optional[dict[str, str]] = None,
                 last_dataset_sequence: Optional[np.ndarray] = None,
                 sequence_length: Optional[int] = None,
                 **kwargs
                 ) -> None:
        """Initializes the finalization parameters.

        Args:
            filename (str): "auto" uses the FinalizedFile prefix, model, task, target and timestamp.
                An explicit name accepts an optional .pth extension.
            target_types (dict[str, str] | None): Ordered target names mapped to 'continuous'
                or 'categorical'. None collects the target metadata during finalization.
            last_dataset_sequence (np.ndarray | None): Unscaled default forecasting window,
                shaped (sequence_length, full_schema_width), including exogenous targets.
                None uses the dataset's last window when available. If neither is provided,
                a window must be supplied when forecasting.
            sequence_length (int | None): Required input length. None uses the supplied window
                length or collects it from the dataset or model. Custom pipelines must supply
                it when no source is available.
            **kwargs: Supply missing schema, target_names and scaler metadata. Use None
                for unscaled feature_scaler or target_scaler. Put user fields in custom_metadata={...}.
        """
        super().__init__(filename=filename, **kwargs)
        
        self.target_types: Optional[dict[str, str]] = None
        if self.target_names is not None:
            self.target_names = _validate_target_names(self.target_names)
        if target_types is not None:
            if not isinstance(target_types, dict) or not target_types:
                message = "target_types must map target names to 'continuous' or 'categorical', or be None."
                _LOGGER.error(message)
                raise ValueError(message)
            names = _validate_target_names(list(target_types))
            if any(value not in (DatasetKeys.TARGET_CONTINUOUS, DatasetKeys.TARGET_CATEGORICAL)
                   for value in target_types.values()):
                message = "Each target type must be 'continuous' or 'categorical'."
                _LOGGER.error(message)
                raise ValueError(message)
            if self.target_names is not None and self.target_names != names:
                message = "target_names must match the names and ordering in target_types."
                _LOGGER.error(message)
                raise ValueError(message)
            self.target_names = names
            self.target_types = target_types.copy()

        if sequence_length is not None and (type(sequence_length) is not int or sequence_length <= 0):
            message = "sequence_length must be a positive integer or None."
            _LOGGER.error(message)
            raise ValueError(message)
        self.sequence_length = sequence_length

        if last_dataset_sequence is not None:
            if self.initial_sequence is not None and not np.array_equal(self.initial_sequence, last_dataset_sequence):
                message = "initial_sequence and last_dataset_sequence cannot specify different windows."
                _LOGGER.error(message)
                raise ValueError(message)
            self.initial_sequence = last_dataset_sequence
        if self.initial_sequence is not None:
            if not isinstance(self.initial_sequence, np.ndarray):
                message = "last_dataset_sequence must be a 2D numpy array or None."
                _LOGGER.error(message)
                raise TypeError(message)
            if self.initial_sequence.ndim != 2 or any(size == 0 for size in self.initial_sequence.shape):
                message = "last_dataset_sequence must have a non-empty shape (sequence_length, num_features)."
                _LOGGER.error(message)
                raise ValueError(message)
            if self.sequence_length is not None and self.sequence_length != self.initial_sequence.shape[0]:
                message = "sequence_length does not match the number of rows in last_dataset_sequence."
                _LOGGER.error(message)
                raise ValueError(message)
            self.sequence_length = self.initial_sequence.shape[0]


class FinalizeAutoregressiveSequenceSequence(_FinalizeSequencePrediction):
    """Parameters for finalizing an autoregressive sequence-to-sequence prediction model."""
    task = MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_SEQUENCE


class FinalizeAutoregressiveSequenceValue(_FinalizeSequencePrediction):
    """Parameters for finalizing an autoregressive sequence-to-value prediction model."""
    task = MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_VALUE


class FinalizeExogenousSequenceSequence(_FinalizeSequencePrediction):
    """Parameters for finalizing an exogenous sequence-to-sequence prediction model."""
    task = MLTaskKeys.EXOGENOUS_SEQUENCE_SEQUENCE


class FinalizeExogenousSequenceValue(_FinalizeSequencePrediction):
    """Parameters for finalizing an exogenous sequence-to-value prediction model."""
    task = MLTaskKeys.EXOGENOUS_SEQUENCE_VALUE


class FinalizeAutoencoder(_FinalizeModelTraining):
    """Save the decoder's feature schema, feature scaler and trained autoencoder in a FinalizedFile."""
    task = MLTaskKeys.AUTOENCODER

    def __init__(self, 
                 filename: str = MagicWords.AUTO,
                 **kwargs) -> None:
        """Initializes the finalization parameters.
        
        Args:
            filename (str): "auto" uses the FinalizedFile prefix, model, task, target and timestamp.
                An explicit name accepts an optional .pth extension.
            **kwargs: For custom datasets without feature scaler metadata, supply
                `feature_scaler` or set `feature_scaling_enabled=False` for unscaled
                features. Put user fields in `custom_metadata={...}`.

        The fingerprint identifies the architecture and weights used to train a DiT.
        The autoencoder's dummy training target is omitted.
        """
        super().__init__(filename, **kwargs)


class FinalizeTabularDiffusion(_FinalizeModelTraining):
    """Save a guided or unguided DiT and its autoencoder fingerprint in a FinalizedFile."""
    task = MLTaskKeys.DIFFUSION

    def __init__(self, 
                 filename: str = MagicWords.AUTO,
                 **kwargs) -> None:
        """Initializes the finalization parameters.
        
        Args:
            filename (str): "auto" uses the FinalizedFile prefix, model, task, target and timestamp.
                An explicit name accepts an optional .pth extension.
            **kwargs: Guided models require one target name and its scaling metadata.
                For custom datasets missing these fields, supply `target_name` and
                `target_scaler` or set `target_scaling_enabled=False` for unscaled
                targets. Put user fields in `custom_metadata={...}`.

        Unguided models ignore dataset labels and target scalers. Both generators
        restore the feature schema and feature scaler from the paired autoencoder.
        """
        super().__init__(filename, **kwargs)


_FINALIZE_CONFIGS: dict[str, type[_FinalizeModelTraining]] = {
    config.task: config for config in (
        FinalizeRegression,
        FinalizeMultiTargetRegression,
        FinalizeBinaryClassification,
        FinalizeMultiClassClassification,
        FinalizeBinaryImageClassification,
        FinalizeMultiClassImageClassification,
        FinalizeMultiLabelBinaryClassification,
        FinalizeBinarySegmentation,
        FinalizeMultiClassSegmentation,
        FinalizeObjectDetection,
        FinalizeAutoregressiveSequenceSequence,
        FinalizeAutoregressiveSequenceValue,
        FinalizeExogenousSequenceSequence,
        FinalizeExogenousSequenceValue,
        FinalizeAutoencoder,
        FinalizeTabularDiffusion,
    )
}


#### Helper functions for validation in finalize classes ####
def _validate_filename(filename: str) -> str:
    """Reserve 'auto' for generated names. An explicit 'auto.pth' remains a literal filename."""
    if isinstance(filename, str) and filename == MagicWords.AUTO:
        return filename
    return _validate_string(filename, "filename", extension=".pth")


def _validate_string(string: str, attribute_name: str, extension: Optional[str]=None) -> str:
    """Helper for finalize classes"""
    if not isinstance(string, str):
        message = f"{attribute_name} must be a string."
        _LOGGER.error(message)
        raise TypeError(message)

    if not string.strip():
        message = f"{attribute_name} cannot be empty."
        _LOGGER.error(message)
        raise ValueError(message)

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
        message = "target_names must be a list of strings or None."
        _LOGGER.error(message)
        raise TypeError(message)
    if not names:
        message = "target_names cannot be empty. Use None to collect them automatically."
        _LOGGER.error(message)
        raise ValueError(message)
    validated = [_validate_string(name, "Target name") for name in names]
    if len(set(validated)) != len(validated):
        message = "Target names must be non-empty and unique."
        _LOGGER.error(message)
        raise ValueError(message)
    return validated


def _validate_threshold(threshold: Optional[float]) -> Optional[float]:
    """Validate an explicit override and defer the trainer default until finalization."""
    if threshold is None:
        return None
    if not isinstance(threshold, float):
        message = "classification_threshold must be a float."
        _LOGGER.error(message)
        raise TypeError(message)
    elif not np.isfinite(threshold) or threshold < 0.1 or threshold > 0.9:
        message = "classification_threshold must be in the range [0.1, 0.9]"
        _LOGGER.error(message)
        raise ValueError(message)
    
    return threshold


def _validate_class_map(map_dict: dict[str, int]):
    """Helper for finalize classes"""
    if not isinstance(map_dict, dict):
        message = f"Class map must be a dictionary, but got {type(map_dict)}."
        _LOGGER.error(message)
        raise TypeError(message)
    
    if not map_dict:
        message = "Class map dictionary cannot be empty."
        _LOGGER.error(message)
        raise ValueError(message)

    for key, val in map_dict.items():
        if not isinstance(key, str):
            message = f"All keys in the class map must be strings, but found key: {key} ({type(key)})."
            _LOGGER.error(message)
            raise TypeError(message)
        if not isinstance(val, int):
            message = f"All values in the class map must be integers, but for key '{key}' found value: {val} ({type(val)})."
            _LOGGER.error(message)
            raise TypeError(message)
            
    return map_dict

