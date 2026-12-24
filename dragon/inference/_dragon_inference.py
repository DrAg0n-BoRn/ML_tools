import torch
from torch import nn
import numpy as np
from pathlib import Path
from typing import Union, Literal, Any, Optional

from ..ML_finalize_handler import FinalizedFileHandler
from ..schema import FeatureSchema
from .._torch_helpers import _split_distribution_output

from .._core import get_logger
from ..keys._keys import PyTorchInferenceKeys, MLTaskKeys, PyTorchCheckpointKeys

from ._base_inference import _CoreInferenceHandler, _ClassificationMixin, _ScalerMixin, _numpy_to_float_tensor
from ._batching import _predict_batches


_LOGGER = get_logger("Inference Handler")


__all__ = [
    "DragonInferenceHandler",
]


class DragonInferenceHandler(_CoreInferenceHandler, _ClassificationMixin, _ScalerMixin):
    """
    Handles loading a PyTorch model's state dictionary and performing inference for tabular data.
    """
    _finalized_tasks = (MLTaskKeys.REGRESSION,
                        MLTaskKeys.MULTITARGET_REGRESSION,
                        MLTaskKeys.BINARY_CLASSIFICATION,
                        MLTaskKeys.MULTICLASS_CLASSIFICATION,
                        MLTaskKeys.MULTILABEL_BINARY_CLASSIFICATION)

    def __init__(self,
                 model: nn.Module,
                 state_dict: Union[str, Path, FinalizedFileHandler],
                 task: Optional[Literal["regression", 
                               "binary classification", 
                               "multiclass classification", 
                               "multitarget regression", 
                               "multilabel binary classification"]] = None,
                 device: str = 'cpu',
                 scaler: Optional[Union[str, Path]] = None,
                 distribution_mode: Optional[bool] = None):
        """
        Initializes the handler for single-target and multi-target tabular tasks.

        A FinalizedFile supplies the input schema. For standalone weights, the
        handler uses model.schema when it is a FeatureSchema, including its
        column order and embedding metadata. Without either source, schema and
        feature_names remain None and inputs are positional.

        Args:
            model (nn.Module): An instantiated PyTorch model architecture.
            state_dict (str | Path): Path to the saved .pth model state_dict file or a FinalizedFile format.
            task (str, optional): The type of task. If None, it will be detected from the FinalizedFile or an error will be raised.
            device (str): The device to run inference on ('cpu', 'cuda', 'mps').
            scaler (str | Path | None): A path to a saved DragonScaler state.
            distribution_mode (bool | None): If True, interprets regression outputs as mean and variance logits. None restores the finalized setting, or defaults to False for legacy files.

        Raises:
            ValueError: If the model's schema conflicts with the FinalizedFile,
                or the task or distribution settings are incompatible.
        """
        # 1. Initialize Universal Core
        _CoreInferenceHandler.__init__(self, model=model, state_dict=state_dict, device=device, task=task)
        
        # 2. Initialize Mixins and load metadata
        _ClassificationMixin.__init__(self)
        _ScalerMixin.__init__(self)
        
        self._load_classification_metadata(self._file_handler.parse_classification_metadata())
        self._load_scalers(scaler, finalized_file=self._file_handler)
        self.schema: Optional[FeatureSchema] = None
        if self._file_handler.is_bundle:
            bundle = self._file_handler.bundle
            self.schema = FeatureSchema.from_dict(bundle[PyTorchCheckpointKeys.SCHEMA])
            saved_distribution_mode = bundle[PyTorchCheckpointKeys.DISTRIBUTION_MODE]
            if distribution_mode is not None and distribution_mode != saved_distribution_mode:
                _LOGGER.error("distribution_mode conflicts with the finalized model's output interpretation.")
                raise ValueError()
            distribution_mode = saved_distribution_mode
        else:
            model_schema = getattr(model, "schema", None)
            if isinstance(model_schema, FeatureSchema):
                model_schema._validate_feature_groups()
                self.schema = model_schema

        self.feature_names = list(self.schema.feature_names) if self.schema is not None else None
        
        # --- Validation of resolved task ---
        if self.task not in self._finalized_tasks:
            message = f"Task '{self.task}' is unsupported by {type(self).__name__}. Supported tasks: {self._finalized_tasks}."
            _LOGGER.error(message)
            raise ValueError(message)
        
        self._distribution_mode = distribution_mode if distribution_mode is not None else False
        if self._distribution_mode and self.task not in [MLTaskKeys.REGRESSION, MLTaskKeys.MULTITARGET_REGRESSION]:
            _LOGGER.error("distribution_mode=True is only valid for 'regression' and 'multitarget regression' tasks.")
            raise ValueError()

        self.target_ids: Optional[list[str]] = None
        self._target_ids_set: bool = False
        
        # --- Clean Target Names Loading ---
        parsed_targets = self._file_handler.parse_targets()
        if parsed_targets is not None:
            self.set_target_ids(parsed_targets)

    def _preprocess_input(self, features: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """
        Converts input to a torch.Tensor, applies FEATURE scaling if a scaler is
        present, and moves it to the correct device.
        """
        if isinstance(features, np.ndarray):
            features_tensor = _numpy_to_float_tensor(features)
        else:
            features_tensor = features.float()

        if self.feature_scaler:
            features_tensor = self.feature_scaler.transform(features_tensor)

        return features_tensor.to(self.device)
    
    def set_target_ids(self, target_names: list[str], force_overwrite: bool=False):
        """
        Copies the target names in model output order. Editing the caller's list
        afterwards leaves the handler's target IDs unchanged.

        If target IDs have already been set, this method logs a warning.

        After changing the names or their order, rebuild any DragonChainInference
        that uses this handler before predicting again.

        Args:
            target_names (list[str]): A list of target names.
            force_overwrite (bool): If True, allows the method to overwrite previously set target IDs.
        """
        if self._target_ids_set:
            warning_message = "Target IDs were previously set."
            if not force_overwrite:
                warning_message += " Use `force_overwrite=True` to overwrite."
                _LOGGER.warning(warning_message)
                return
            else:
                warning_message += " Overwriting..."
                _LOGGER.warning(warning_message)

        self.target_ids = list(target_names)
        self._target_ids_set = True
        _LOGGER.info("Target IDs set.")

    def predict_batch(self, features: Union[np.ndarray, torch.Tensor],
                      batch_size: int = 24,
                      output_device: str | None = None) -> dict[str, torch.Tensor]:
        """
        Predict in input order without requiring target IDs.

        Each batch is sliced before preprocessing and device transfer. Standard
        single-target regression accepts one value per row, with or without a
        trailing singleton dimension. In distribution mode the model returns T
        means followed by T variance logits per row. T is one for a single target
        and must match the target ID count when supplied. Without IDs, multitarget
        distribution output must have a positive, even number of columns.

        Args:
            features (np.ndarray | torch.Tensor): Shape (N, F) for N rows and F
                features in training order. Text classifiers expect integer token
                IDs here. Use predict_text() for raw strings.
            batch_size (int): Positive maximum rows per forward pass. Defaults to 24.
            output_device (str | None): None keeps tensors on the model device.
                Use "cpu" to offload each completed batch to host memory.

        Returns:
            dict[str, torch.Tensor]: Regression returns "predictions" of shape
                (N,) or (N, T), plus "variance" of the same shape in distribution
                mode. Classification returns "labels" and "probabilities". Both have
                shape (N,) for binary tasks and (N, T) for multilabel tasks. Multiclass
                labels have shape (N,) and probabilities have shape (N, C) for C classes.

        Raises:
            ValueError: If the input is not 2D, batch_size is invalid, or the model
                output does not match the input row count or required shape.
        """
        if features.ndim != 2:
            _LOGGER.error("Input for batch prediction must be a 2D array or tensor.")
            raise ValueError()

        return _predict_batches(features, self._predict_chunk, batch_size, output_device)

    def _predict_chunk(self, features: Union[np.ndarray, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Preprocess and predict one contiguous batch on the model's device."""
        input_tensor = self._preprocess_input(features)

        with torch.no_grad():
            output = self.model(input_tensor)

            # ==========================================
            # DISTRIBUTION MODE LOGIC
            # ==========================================
            if self._distribution_mode:
                if self.task == MLTaskKeys.REGRESSION:
                    num_targets = 1
                else:
                    num_targets = len(self.target_ids) if self.target_ids else None

                mean, var_logits = _split_distribution_output(output, features.shape[0], num_targets)
                var = torch.nn.functional.softplus(var_logits)

                if self.target_scaler:
                    # 1. Un-scale Mean
                    mean = self.target_scaler.inverse_transform(mean)
                    
                    # 2. Un-scale Variance (Var * std^2)
                    if self.target_scaler.std_ is not None:
                        std_tensor = self.target_scaler.std_.to(self.device)
                        scale_factor_sq = (std_tensor + 1e-8) ** 2
                        var = var * scale_factor_sq
                    else:
                        _LOGGER.warning("Target scaler missing 'std_'. Variance un-scaling skipped.")

                # Formatting Distribution Output
                if self.task == MLTaskKeys.REGRESSION:
                    return {
                        PyTorchInferenceKeys.PREDICTIONS: mean.flatten(),
                        PyTorchInferenceKeys.VARIANCE: var.flatten()
                    }
                elif self.task == MLTaskKeys.MULTITARGET_REGRESSION:
                    return {
                        PyTorchInferenceKeys.PREDICTIONS: mean,
                        PyTorchInferenceKeys.VARIANCE: var
                    }

            # ==========================================
            # STANDARD MODE LOGIC
            # ==========================================
            else:
                if self.task in (MLTaskKeys.REGRESSION, MLTaskKeys.MULTITARGET_REGRESSION):
                    if not isinstance(output, torch.Tensor):
                        message = f"Regression requires one output tensor, received {type(output).__name__}."
                        _LOGGER.error(message)
                        raise ValueError(message)

                    batch_size = features.shape[0]
                    if self.task == MLTaskKeys.REGRESSION:
                        if output.shape not in ((batch_size,), (batch_size, 1)):
                            message = (f"Single-target regression requires one prediction per sample. "
                                       f"Received output shape {tuple(output.shape)} for a batch of {batch_size}.")
                            _LOGGER.error(message)
                            raise ValueError(message)
                    elif output.ndim == 0 or output.shape[0] != batch_size:
                        message = (f"Multitarget regression requires one output row per sample. "
                                   f"Received output shape {tuple(output.shape)} for a batch of {batch_size}.")
                        _LOGGER.error(message)
                        raise ValueError(message)

                # --- Target Scaling Logic (Inverse Transform) ---
                # Only for regression tasks and if a target scaler exists
                if self.target_scaler:
                    if self.task not in [MLTaskKeys.REGRESSION, MLTaskKeys.MULTITARGET_REGRESSION]:
                        # raise error
                        _LOGGER.error("Target scaler is only applicable for regression tasks. A target scaler was provided for a non-regression task.")
                        raise ValueError()
                    
                    # Ensure output is 2D (N, Targets) for the scaler
                    original_shape = output.shape
                    if output.ndim == 1:
                        output = output.reshape(-1, 1)
                    
                    # Apply inverse transform (de-scale)
                    output = self.target_scaler.inverse_transform(output)
                    
                    # Restore original shape if necessary (though usually we want 2D or 1D flat)
                    if len(original_shape) == 1:
                        output = output.flatten()

                # --- Task Specific Formatting ---
                if self.task == MLTaskKeys.MULTICLASS_CLASSIFICATION:
                    probs = torch.softmax(output, dim=1)
                    labels = torch.argmax(probs, dim=1)
                    return {
                        PyTorchInferenceKeys.LABELS: labels,
                        PyTorchInferenceKeys.PROBABILITIES: probs
                    }
                    
                elif self.task == MLTaskKeys.BINARY_CLASSIFICATION:
                    if output.ndim == 2 and output.shape[1] == 1:
                        output = output.squeeze(1)
                        
                    probs = torch.sigmoid(output) 
                    labels = (probs >= self._classification_threshold).int()
                    return {
                        PyTorchInferenceKeys.LABELS: labels,
                        PyTorchInferenceKeys.PROBABILITIES: probs
                    }
                    
                elif self.task == MLTaskKeys.REGRESSION:
                    # For single-target regression, ensure output is flattened
                    return {PyTorchInferenceKeys.PREDICTIONS: output.flatten()}
                
                elif self.task == MLTaskKeys.MULTILABEL_BINARY_CLASSIFICATION:
                    probs = torch.sigmoid(output)
                    labels = (probs >= self._classification_threshold).int()
                    return {
                        PyTorchInferenceKeys.LABELS: labels,
                        PyTorchInferenceKeys.PROBABILITIES: probs
                    }
                
                elif self.task == MLTaskKeys.MULTITARGET_REGRESSION:
                    return {PyTorchInferenceKeys.PREDICTIONS: output}
                
                else:
                    _LOGGER.error(f"Unrecognized task '{self.task}'.")
                    raise ValueError()
                
            # should not reach here
            return {}

    def predict(self, features: Union[np.ndarray, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Core single-sample prediction method for single-target models.

        Args:
            features (np.ndarray | torch.Tensor): A 1D array/tensor of input features.

        Returns:
            Dict: A dictionary containing the raw output tensors for a single sample.
        """
        if features.ndim == 1:
            features = features.reshape(1, -1) # Reshape to a batch of one

        if features.shape[0] != 1:
            _LOGGER.error("The 'predict()' method is for a single sample. Use 'predict_batch()' for multiple samples.")
            raise ValueError()

        batch_results = self.predict_batch(features)

        # Extract the first (and only) result from the batch output
        single_results = {key: value[0] for key, value in batch_results.items()}
        return single_results
    
    # --- NumPy Convenience Wrappers (on CPU) ---

    def predict_batch_numpy(self, features: Union[np.ndarray, torch.Tensor],
                            batch_size: int = 24) -> dict[str, np.ndarray]:
        """
        Collect each completed batch on the CPU and return results in input order.

        Args:
            features (np.ndarray | torch.Tensor): Shape (N, F) in training feature
                order, or a matrix of integer token IDs for a text classifier.
            batch_size (int): Positive maximum rows per forward pass. Defaults to 24.

        Returns:
            dict[str, np.ndarray]: NumPy arrays with the same keys and shapes as predict_batch().
                Regression returns "predictions" and optionally "variance".
                Classification returns "labels" and "probabilities". Binary and
                multiclass tasks with a class map also include a list of "label_names".
        """
        tensor_results = self.predict_batch(features, batch_size=batch_size, output_device="cpu")
        numpy_results = {key: value.numpy() for key, value in tensor_results.items()}
        
        # Add string names for classification if map exists
        is_classification = self.task in [
            MLTaskKeys.BINARY_CLASSIFICATION, 
            MLTaskKeys.MULTICLASS_CLASSIFICATION
        ]
        
        if is_classification and self._idx_to_class and PyTorchInferenceKeys.LABELS in numpy_results:
            int_labels = numpy_results[PyTorchInferenceKeys.LABELS] # This is a (B,) array
            numpy_results[PyTorchInferenceKeys.LABEL_NAMES] = [ # type: ignore
                self._idx_to_class.get(label_id, "Unknown")
                for label_id in int_labels
            ]
        
        return numpy_results

    def predict_numpy(self, features: Union[np.ndarray, torch.Tensor]) -> dict[str, Any]:
        """
        Convenience wrapper that returns a single NumPy array or scalar
        and adds string labels for classification tasks if a class_map is set.
        """
        tensor_results = self.predict(features)

        if self.task == MLTaskKeys.REGRESSION:
            res = {PyTorchInferenceKeys.PREDICTIONS: tensor_results[PyTorchInferenceKeys.PREDICTIONS].item()}
            if self._distribution_mode and PyTorchInferenceKeys.VARIANCE in tensor_results:
                res[PyTorchInferenceKeys.VARIANCE] = tensor_results[PyTorchInferenceKeys.VARIANCE].item()
            return res
        
        elif self.task in [MLTaskKeys.BINARY_CLASSIFICATION, MLTaskKeys.MULTICLASS_CLASSIFICATION]:
            int_label = tensor_results[PyTorchInferenceKeys.LABELS].item()
            label_name = "Unknown"
            if self._idx_to_class:
                label_name = self._idx_to_class.get(int_label, "Unknown") # type: ignore

            return {
                PyTorchInferenceKeys.LABELS: int_label,
                PyTorchInferenceKeys.LABEL_NAMES: label_name,
                PyTorchInferenceKeys.PROBABILITIES: tensor_results[PyTorchInferenceKeys.PROBABILITIES].cpu().numpy()
            }
            
        elif self.task in [MLTaskKeys.MULTILABEL_BINARY_CLASSIFICATION, MLTaskKeys.MULTITARGET_REGRESSION]:
            # For multi-target models, the output is always an array.
            numpy_results = {key: value.cpu().numpy() for key, value in tensor_results.items()}
            return numpy_results
        else:
            # should never happen
            _LOGGER.error(f"Unrecognized task '{self.task}'.")
            raise ValueError()
    
    def quick_predict(self, features: Union[np.ndarray, torch.Tensor]) -> dict[str, Any]:
        """
        Maps one sample's predictions or class labels to the declared target IDs.

        Single-target tasks require exactly one ID. Multitarget regression and
        multilabel classification require one ID per output. In distribution
        mode, each target also produces a `<target_id>_variance` entry.

        Args:
            features (np.ndarray | torch.Tensor): A feature vector or a batch with one row.

        Returns:
            dict[str, Any]: Predictions or labels in target ID order, followed by
                variances in the same order when distribution mode is enabled.

        Raises:
            AttributeError: If `target_ids` is None.
            ValueError: If the input does not contain exactly one sample, the
                target list is empty, IDs repeat, a variance key conflicts with
                a target ID, or the prediction, label or variance count differs
                from the target count.
        """
        target_ids = self.target_ids
        if target_ids is None:
            message = "Set target_ids before calling quick_predict()."
            _LOGGER.error(message)
            raise AttributeError(message)

        if not target_ids:
            message = "At least one target ID is required for quick_predict()."
            _LOGGER.error(message)
            raise ValueError(message)

        unique_ids = set(target_ids)
        if len(unique_ids) != len(target_ids):
            message = f"Duplicate target IDs in quick_predict(): {target_ids}"
            _LOGGER.error(message)
            raise ValueError(message)

        single_target_tasks = (MLTaskKeys.REGRESSION, MLTaskKeys.BINARY_CLASSIFICATION,
                               MLTaskKeys.MULTICLASS_CLASSIFICATION)
        if self.task in single_target_tasks and len(target_ids) != 1:
            message = f"Task '{self.task}' requires exactly one target ID, received {len(target_ids)}."
            _LOGGER.error(message)
            raise ValueError(message)

        if self.task in (MLTaskKeys.REGRESSION, MLTaskKeys.MULTITARGET_REGRESSION):
            output_names = {PyTorchInferenceKeys.PREDICTIONS: target_ids}
        elif self.task in (MLTaskKeys.BINARY_CLASSIFICATION, MLTaskKeys.MULTICLASS_CLASSIFICATION,
                           MLTaskKeys.MULTILABEL_BINARY_CLASSIFICATION):
            output_names = {PyTorchInferenceKeys.LABELS: target_ids}
        else:
            _LOGGER.error(f"Unrecognized task '{self.task}'.")
            raise ValueError()

        if self._distribution_mode:
            variance_names = [f"{name}_variance" for name in target_ids]
            conflicts = [name for name in variance_names if name in unique_ids]
            if conflicts:
                message = f"Generated variance keys conflict with target IDs: {conflicts}"
                _LOGGER.error(message)
                raise ValueError(message)
            output_names[PyTorchInferenceKeys.VARIANCE] = variance_names

        if features.ndim == 1:
            features = features.reshape(1, -1)
        if features.ndim != 2 or features.shape[0] != 1:
            message = "quick_predict() requires exactly one sample. Use predict_batch() for multiple samples."
            _LOGGER.error(message)
            raise ValueError(message)

        # Keep the full output until we have checked the number of values.
        results = self.predict_batch(features)
        out: dict[str, Any] = {}
        for key, names in output_names.items():
            values = results.get(key)
            count = values.numel() if values is not None else 0
            if values is None or count != len(names):
                message = f"Expected one value per target ID for '{key}' (expected {len(names)}, received {count})."
                _LOGGER.error(message)
                raise ValueError(message)
            out.update(zip(names, values.flatten().tolist(), strict=True))

        return out
