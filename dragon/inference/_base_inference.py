import torch
from torch import nn
import numpy as np
from pathlib import Path
from typing import Union, Optional, Any, Self
from abc import ABC, abstractmethod

from ..ML_finalize_handler._ML_finalize_handler import FinalizedFileHandler, ClassificationMetadata
from ..ML_finalize_handler._finalized_bundle import _validate_model_schema
from ..scaler import DragonScaler

from .._core import get_logger
from ..path_manager import make_fullpath
from ..keys._keys import PyTorchCheckpointKeys, MagicWords, ScalerKeys

_LOGGER = get_logger("Inference Handler")


__all__ = [
    "_CoreInferenceHandler",
    "_ClassificationMixin",
    "_ScalerMixin"
]


def _numpy_to_float_tensor(array: np.ndarray, *, copy: bool = False) -> torch.Tensor:
    """Convert a NumPy input to float32 without exposing read-only storage.

    Copy before calling from_numpy: a later float()/to() may reuse storage.
    Negative strides also need a copy because PyTorch cannot wrap them.
    Compatible writable arrays retain the existing shared-memory behavior;
    use copy=True when the caller will modify the resulting tensor in place.
    """
    if copy or not array.flags.writeable or any(stride < 0 for stride in array.strides):
        array = array.copy()
    return torch.from_numpy(array).float()


class _ClassificationMixin:
    """
    Mixin class to provide classification metadata and threshold management 
    for inference handlers.
    """
    def __init__(self):
        self._classification_threshold: float = 0.5
        self._loaded_threshold: bool = False
        self._loaded_class_map: bool = False
        self._class_map: Optional[dict[str, int]] = None
        self._idx_to_class: Optional[dict[int, str]] = None

    def set_class_map(self, class_map: dict[str, int], force_overwrite: bool = False) -> None:
        if self._loaded_class_map:
            warning_message = f"A '{PyTorchCheckpointKeys.CLASS_MAP}' was loaded from the model configuration file."
            if not force_overwrite:
                warning_message += " Use 'force_overwrite=True' if you are sure you want to modify it. This will not affect the value from the file."
                _LOGGER.warning(warning_message)
                return
            else:
                warning_message += " Overwriting it for this inference instance."
                _LOGGER.warning(warning_message)
        
        self._class_map = class_map
        self._idx_to_class = {v: k for k, v in class_map.items()}
        self._loaded_class_map = True
        _LOGGER.info("Class map set for label-to-name translation.")

    def set_classification_threshold(self, threshold: float, force_overwrite: bool = False) -> None:
        if self._loaded_threshold:
            warning_message = f"The current '{PyTorchCheckpointKeys.CLASSIFICATION_THRESHOLD}={self._classification_threshold}' was loaded and set from a model configuration file."
            if not force_overwrite:
                warning_message += " Use 'force_overwrite' if you are sure you want to modify it. This will not affect the value from the file."
                _LOGGER.warning(warning_message)
                return
            else:
                warning_message += f" Overwriting it to {threshold}."
                _LOGGER.warning(warning_message)
 
        self._classification_threshold = threshold

    def _load_classification_metadata(self, meta: ClassificationMetadata) -> None:
        """Helper to safely unpack standard classification metadata from a configuration object."""
        if meta.classification_threshold is not None:
            self.set_classification_threshold(meta.classification_threshold, force_overwrite=True)
            self._loaded_threshold = True
            
        if meta.class_map is not None:
            self.set_class_map(meta.class_map, force_overwrite=True)


class _ScalerMixin:
    """
    Mixin class to centralize the loading and validation of DragonScalers
    for feature and target transformations.
    """
    def __init__(self):
        self.feature_scaler: Optional[DragonScaler] = None
        self.target_scaler: Optional[DragonScaler] = None
        
    def _load_scalers(self, scaler_path: Optional[Union[str, Path]], finalized_file: Optional[FinalizedFileHandler] = None) -> None:
        """Helper to load single or unified scalers directly from a file path."""
        if finalized_file is not None and finalized_file.is_bundle:
            if scaler_path is not None:
                _LOGGER.error("This FinalizedFile already contains its scalers. Omit the external scaler argument.")
                raise ValueError()
            states = finalized_file.bundle[PyTorchCheckpointKeys.SCALERS]
            feature_state = states[ScalerKeys.FEATURE_SCALER]
            target_state = states[ScalerKeys.TARGET_SCALER]
            self.feature_scaler = DragonScaler.load(feature_state, verbose=False) if feature_state is not None else None
            self.target_scaler = DragonScaler.load(target_state, verbose=False) if target_state is not None else None
            return
        if scaler_path is None:
            return
            
        if isinstance(scaler_path, (str, Path)):
            path_obj = make_fullpath(scaler_path, enforce="file")
            loaded_scaler_data = torch.load(path_obj, weights_only=False, map_location='cpu')
            
            if isinstance(loaded_scaler_data, dict) and (ScalerKeys.FEATURE_SCALER in loaded_scaler_data or ScalerKeys.TARGET_SCALER in loaded_scaler_data):
                if ScalerKeys.FEATURE_SCALER in loaded_scaler_data:
                    self.feature_scaler = DragonScaler.load(loaded_scaler_data[ScalerKeys.FEATURE_SCALER], verbose=False)
                    _LOGGER.info("Loaded DragonScaler state for feature scaling.")
                if ScalerKeys.TARGET_SCALER in loaded_scaler_data:
                    self.target_scaler = DragonScaler.load(loaded_scaler_data[ScalerKeys.TARGET_SCALER], verbose=False)
                    _LOGGER.info("Loaded DragonScaler state for target scaling.")
            else:
                _LOGGER.warning("Loaded scaler file does not contain separate feature/target scalers. Assuming it is a feature scaler (legacy format).")
                self.feature_scaler = DragonScaler.load(loaded_scaler_data)
        else:
            _LOGGER.error("Scaler must be a file path (str or Path) to a saved DragonScaler state file.")
            raise ValueError()


class _CoreInferenceHandler(ABC):
    """
    Universal abstract base class for PyTorch inference handlers.
    
    Checks the task and any model schema against the FinalizedFile before
    loading weights, then configures the device and evaluation state.
    """
    def __init__(self,
                 model: nn.Module,
                 state_dict: Union[str, Path, FinalizedFileHandler],
                 device: str = 'cpu',
                 task: Optional[str] = None):
        self.model = model
        self.device = self._validate_device(device)
        
        # --- 1. Load File Handler ---
        self._file_handler = state_dict if isinstance(state_dict, FinalizedFileHandler) else FinalizedFileHandler(state_dict)
        self._file_handler._verbose = False
        
        # --- 2. Task Resolution ---
        file_task = self._file_handler.task
        
        if task is None:
            if file_task == MagicWords.UNKNOWN:
                _LOGGER.error("Task not specified in arguments and not found in the supplied model file.")
                raise ValueError()
            self.task = file_task
            _LOGGER.info(f"Task '{self.task}' detected from file.")
        else:
            if file_task != MagicWords.UNKNOWN and file_task != task:
                if self._file_handler.is_bundle:
                    _LOGGER.error(f"Provided task '{task}' conflicts with the finalized task '{file_task}'.")
                    raise ValueError()
                _LOGGER.warning(f"Provided task '{task}' differs from file metadata task '{file_task}'. Using provided task '{task}'.")
            self.task = task

        # Both constructor paths must validate the model before changing its weights.
        if self._file_handler.is_bundle:
            _validate_model_schema(model, self._file_handler.bundle)

        # --- 3. Load Model Weights ---
        try:
            self.model.load_state_dict(self._file_handler.model_state_dict)
        except RuntimeError as e:
            _LOGGER.error(f"State dict mismatch: {e}")
            raise

        # --- 4. Move to Device ---
        self.model.to(self.device)
        self.model.eval()
        _LOGGER.info(f"Model loaded and moved to {self.device} in evaluation mode.")

    _finalized_tasks: tuple[str, ...] = ()

    @classmethod
    def from_finalizedfile(cls, filepath: Union[str, Path], device: str = 'cpu',
                           *, model: Optional[nn.Module] = None) -> Self:
        """
        Creates an inference handler from one self-contained FinalizedFile.

        Args:
            filepath (str | Path): Path to the versioned finalized model bundle.
                Alternatively, pass a trusted directory containing exactly one file
                whose name starts with "DragonFinalizedFile".
            device (str): Device used for inference ('cpu', 'cuda', or 'mps').
            model (nn.Module | None): Optional custom architecture when automatic reconstruction is unavailable.
                Its FeatureSchema, if present, must match the saved column order,
                categorical layout and embedding metadata.

        Returns:
            Self: An initialized handler with its weights, preprocessing and task metadata restored.
        """
        file_handler = FinalizedFileHandler(filepath, require_bundle=True)
        if file_handler.task not in cls._finalized_tasks:
            _LOGGER.error(f"Task '{file_handler.task}' cannot be loaded by '{cls.__name__}'.")
            raise ValueError()
        resolved_model = file_handler.build_model() if model is None else model
        return cls(model=resolved_model, state_dict=file_handler, device=device,
                   **cls._finalized_kwargs(file_handler))

    @classmethod
    def _finalized_kwargs(cls, file_handler: FinalizedFileHandler) -> dict[str, Any]:
        """Supplies task-specific constructor arguments from the parsed bundle."""
        return {}

    def _validate_device(self, device: str) -> torch.device:
        """Validates the selected device and returns a torch.device object."""
        device_lower = device.lower()
        if "cuda" in device_lower and not torch.cuda.is_available():
            _LOGGER.warning("CUDA not available, switching to CPU.")
            device_lower = "cpu"
        elif device_lower == "mps" and not torch.backends.mps.is_available():
            _LOGGER.warning("Apple Metal Performance Shaders (MPS) not available, switching to CPU.")
            device_lower = "cpu"
        return torch.device(device_lower)

    @abstractmethod
    def predict_batch(self, inputs: torch.Tensor, /, batch_size: int = 24,
                      output_device: str | None = None) -> dict[str, Any]:
        """Predict in input order, transferring one batch at a time to the model.

        Args:
            inputs (torch.Tensor): Model inputs with samples along the first axis.
                Each handler documents its accepted shapes and additional input types.
            batch_size (int): Positive limit on samples per forward pass. Defaults
                to 24 for tabular data, sequences and text, and 2 for images.
            output_device (str | None): None keeps tensors on their original device.
                Use "cpu" to offload each completed batch to host memory.

        Returns:
            dict[str, Any]: Task-specific outputs in input order. Tensor results retain the sample axis. Detection returns one dictionary per image.
        """
        pass

    @abstractmethod
    def predict(self, single_input: torch.Tensor, /) -> dict[str, Any]:
        """All handlers accept a single tensor. Subclasses may accept additional input formats."""
        pass
