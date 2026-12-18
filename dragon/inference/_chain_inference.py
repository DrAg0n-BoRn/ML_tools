import torch
import numpy as np
from typing import Union, Any

from ..keys._keys import MLTaskKeys, PyTorchInferenceKeys
from .._core import get_logger

from ._dragon_inference import DragonInferenceHandler
from ._base_inference import _numpy_to_float_tensor


_LOGGER = get_logger("Chain Inference")


__all__ = [
    "DragonChainInference"
]


class DragonChainInference:
    """
    Orchestrates a sequential chain of DragonInferenceHandlers.
    
    Each handler's predictions are appended to the features passed to the
    next handler. Target IDs must be unique within each handler and across
    the entire chain because each ID identifies one prediction in the result.
    """
    def __init__(self, handlers: list[DragonInferenceHandler]):
        """
        Args:
            handlers (list[DragonInferenceHandler]): Inference handlers in execution order.

        Raises:
            ValueError: If the chain is empty or a target ID repeats within or across handlers.
            AttributeError: If a handler's `target_ids` is None.
        """
        if not handlers:
            _LOGGER.error("Initialization failed: handlers list is empty.")
            raise ValueError()
        
        self.handlers = handlers
        self._validate_chain()
        
        # process target ids internally
        all_ids = []
        for h in self.handlers:
            if h.target_ids:
                all_ids.extend(h.target_ids)
        self._all_target_ids = all_ids

    def _validate_chain(self) -> None:
        """Require each handler to set target IDs and reject repeated IDs anywhere in the chain."""
        seen_targets: set[str] = set()
        for i, h in enumerate(self.handlers):
            if h.target_ids is None:
                _LOGGER.error(f"Handler at index {i} is missing 'target_ids'.")
                raise AttributeError()
            
            for tid in h.target_ids:
                if tid in seen_targets:
                    message = (f"Duplicate target ID '{tid}' in handler at index {i}. "
                               "Target IDs must be unique within and across handlers.")
                    _LOGGER.error(message)
                    raise ValueError(message)
                seen_targets.add(tid)

    @property
    def target_ids(self) -> list[str]:
        """Returns the unique target IDs in chain order."""
        return self._all_target_ids

    def predict_batch(self, features: Union[np.ndarray, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Runs the inference chain on a batch of features.

        Each handler must return one prediction or label column per target ID,
        in the declared order. The chain checks this before storing the results
        or passing them to the next handler.

        Args:
            features (np.ndarray | torch.Tensor): A batch of samples (2D) or a single sample (1D).

        Returns:
            dict[str, torch.Tensor]: One prediction tensor per target ID in chain order.

        Raises:
            ValueError: If a handler's output does not contain one column per target ID.
        """
        # We perform operations on CPU or let the handlers manage device transfer internally.
        # To maintain the "growing tensor", we keep current_features as the object to pass.
        # Note: DragonInferenceHandler accepts numpy or torch, so we can pass the output 
        # of one (torch) directly to the next.
        
        # Ensure input is 2D
        if isinstance(features, np.ndarray) and features.ndim == 1:
            features = features.reshape(1, -1)
        elif isinstance(features, torch.Tensor) and features.ndim == 1:
            features = features.unsqueeze(0)

        current_features = features
        results: dict[str, torch.Tensor] = {}

        for i, handler in enumerate(self.handlers):
            # 1. Predict
            # We assume handler handles device movement internally via _preprocess_input
            output_dict = handler.predict_batch(current_features)
            
            # 2. Extract the "primary" result for chaining
            # Classification -> Labels, Regression -> Predictions
            if handler.task in [MLTaskKeys.BINARY_CLASSIFICATION, MLTaskKeys.MULTICLASS_CLASSIFICATION, MLTaskKeys.MULTILABEL_BINARY_CLASSIFICATION]:
                step_output = output_dict[PyTorchInferenceKeys.LABELS]
            else:
                step_output = output_dict[PyTorchInferenceKeys.PREDICTIONS]
            
            # 3. Match each output column to its target ID.
            if step_output.ndim == 1:
                step_output_reshaped = step_output.unsqueeze(1)
            else:
                step_output_reshaped = step_output

            target_ids = handler.target_ids or []
            if step_output_reshaped.ndim != 2 or step_output_reshaped.shape[1] != len(target_ids):
                message = (f"Handler at index {i} returned output shape {tuple(step_output_reshaped.shape)} "
                           f"for {len(target_ids)} target IDs. Expected one output column per target ID.")
                _LOGGER.error(message)
                raise ValueError(message)

            for idx, target_name in enumerate(target_ids):
                results[target_name] = step_output_reshaped[:, idx]

            # 4. Augment features for the next step (if there is a next step)
            if i < len(self.handlers) - 1:
                # We need to concatenate. 
                # Ensure current_features is a Tensor (it might be numpy on first iter)
                if isinstance(current_features, np.ndarray):
                    current_features = _numpy_to_float_tensor(current_features)
                
                # Ensure step_output is on the same device/type as current_features
                # Usually handlers return tensors on their device.
                # We move prediction to current_features device for concatenation
                step_output_reshaped = step_output_reshaped.to(current_features.device)
                
                # If step_output is Int (Labels), it must be float to concatenate with features.
                step_output_reshaped = step_output_reshaped.float()
                
                current_features = torch.cat([current_features, step_output_reshaped], dim=1)

        return results
    
    def predict(self, features: Union[np.ndarray, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Runs the chain on a single sample, returning PyTorch Tensors.
        
        Args:
            features: A 1D feature vector or a 2D array or tensor with one row.
                Use predict_batch() for multiple samples.
            
        Returns:
            Dict containing 0-dim tensors (scalars) for the predictions.
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)

        if features.ndim != 2 or features.shape[0] != 1:
            message = ("Chain prediction requires exactly one sample. "
                       "Use predict_batch() or predict_batch_numpy() for multiple samples.")
            _LOGGER.error(message)
            raise ValueError(message)

        batch_results = self.predict_batch(features)

        # Extract single sample (0-dim tensors)
        single_results = {k: v[0] for k, v in batch_results.items()}
        return single_results

    def predict_batch_numpy(self, features: Union[np.ndarray, torch.Tensor]) -> dict[str, np.ndarray]:
        """
        Convenience wrapper that returns NumPy arrays instead of Tensors.
        Useful for final consumption of the chain results.
        """
        tensor_results = self.predict_batch(features)
        return {k: v.cpu().numpy() for k, v in tensor_results.items()}

    def predict_numpy(self, features: Union[np.ndarray, torch.Tensor]) -> dict[str, Any]:
        """
        Runs the chain on a single sample, returning Python scalars or NumPy arrays.
        
        Args:
            features: A 1D feature vector or a 2D array or tensor with one row.
                Use predict_batch_numpy() for multiple samples.
            
        Returns:
            Dict containing standard Python types (float, int) or NumPy arrays.
        """
        # Get tensor results first
        tensor_results = self.predict(features)
        
        # Convert to NumPy/Scalar
        numpy_results = {}
        for k, v in tensor_results.items():
            if v.numel() == 1:
                numpy_results[k] = v.item()  # Convert to standard Python scalar
            else:
                numpy_results[k] = v.cpu().numpy() # Convert to array
                
        return numpy_results

