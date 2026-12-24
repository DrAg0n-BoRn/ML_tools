import torch
import numpy as np
from typing import Union, Any

from ..schema import DragonEmbedding
from ..schema._schema_validation import _resolve_schema_columns

from ..keys._keys import ChainKeys, MLTaskKeys, PyTorchInferenceKeys
from .._core import get_logger

from ._dragon_inference import DragonInferenceHandler
from ._base_inference import _numpy_to_float_tensor
from ._batching import _predict_batches


_LOGGER = get_logger("Chain Inference")


__all__ = [
    "DragonChainInference"
]


def _embedding_columns(metadata: DragonEmbedding | None) -> dict[str, tuple[str, str, str, str | None, bool, bool]]:
    """Describe generated columns independently of the order and subset a handler uses."""
    columns = {}
    if metadata is not None:
        for name, source in metadata.items():
            scaled = set(source["scale_features"])
            optimizable = set(source["optimizable_features"])
            for role in ("embeddings", "lexical", "statistics"):
                for column in source[role]:
                    columns[column] = (name, source["source"], role, source["encoder_fingerprint"],
                                       column in scaled, column in optimizable)
    return columns


class DragonChainInference:
    """
    Orchestrates a sequential chain of DragonInferenceHandlers.
    
    Supply inputs in the first handler's training order. Each prediction becomes
    a feature named `pred_<target_id>` for later handlers. Each handler receives
    its saved features in training order, including any earlier predictions it
    uses. Chains without precomputed embeddings support positional inputs when
    the first handler has no saved names.

    Chains with embeddings require named inputs. A later handler may reorder
    or omit columns. Shared generated columns must match the first handler's
    source, modality, role, encoder fingerprint and processing policies.
    A missing fingerprint matches only another missing fingerprint.

    Target IDs must be unique across the chain. The chain copies the handler
    list and records each handler's target IDs and feature order. Rebuild it
    after changing a handler's target IDs, input layout or embedding metadata.
    """
    def __init__(self, handlers: list[DragonInferenceHandler]):
        """
        Args:
            handlers (list[DragonInferenceHandler]): Inference handlers in execution order.

        Raises:
            ValueError: If the chain is empty, a target ID repeats within or across
                handlers, a required feature is missing, invalid or ambiguous,
                or handlers disagree on the embedding metadata for a shared input.
            AttributeError: If a handler's `target_ids` is None.
        """
        if not handlers:
            _LOGGER.error("Initialization failed: handlers list is empty.")
            raise ValueError()
        
        self.handlers = list(handlers)
        self._target_ids_by_handler = self._validate_chain()
        self._feature_names: list[list[str] | None] = []
        self._embeddings: list[DragonEmbedding | None] = []
        for handler in self.handlers:
            names = getattr(handler, "feature_names", None)
            self._feature_names.append(list(names) if names is not None else None)
            schema = getattr(handler, "schema", None)
            self._embeddings.append(schema.embedding_features if schema is not None else None)
        self._feature_indices = self._resolve_feature_indices()
        self._validate_embeddings()

    def _validate_embeddings(self) -> None:
        """Check the original input columns before any handler runs."""
        if not any(self._embeddings):
            return

        original = _embedding_columns(self._embeddings[0])
        for i, names in enumerate(self._feature_names):
            if names is None:
                message = f"Handler at index {i} requires named inputs to validate embedding features in this chain."
                _LOGGER.error(message)
                raise ValueError(message)
            if i == 0:
                continue

            current = _embedding_columns(self._embeddings[i])
            for column in names:
                if original.get(column) != current.get(column):
                    message = (f"Embedding metadata mismatch for '{column}' in handler at index {i}. "
                               "Check the source, role, encoder fingerprint, scaling and optimization settings.")
                    _LOGGER.error(message)
                    raise ValueError(message)

    def _validate_chain(self) -> list[list[str]]:
        """Validate uniqueness across the chain and copy each handler's target IDs in order."""
        target_ids: list[list[str]] = []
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
            target_ids.append(list(h.target_ids))

        return target_ids

    def _resolve_feature_indices(self) -> list[list[int] | None]:
        """Resolve each handler's input columns once. None keeps the full input in order."""
        selectors: list[list[int] | None] = [None] * len(self.handlers)
        first_names = self._feature_names[0]
        if first_names is None:
            return selectors

        available = first_names.copy()
        for i, required in enumerate(self._feature_names):
            if required is not None:
                result = _resolve_schema_columns(available, required, order="any")
                if not result.ordered_cols:
                    message = f"Handler at index {i} must declare at least one feature with a nonempty string name."
                    _LOGGER.error(message)
                    raise ValueError(message)

                if result.duplicate_cols:
                    message = f"Duplicate feature names for handler at index {i}: {result.duplicate_cols}"
                    _LOGGER.error(message)
                    raise ValueError(message)

                if result.missing_cols:
                    message = f"Missing required features for handler at index {i}: {result.missing_cols}"
                    _LOGGER.error(message)
                    raise ValueError(message)

                if result.needs_reordering or result.unexpected_cols:
                    positions = {name: idx for idx, name in enumerate(available)}
                    selectors[i] = [positions[name] for name in result.ordered_cols]

            available.extend(f"{ChainKeys.CHAIN_PREDICTION_PREFIX}{tid}" for tid in self._target_ids_by_handler[i])

        return selectors

    def _validate_handler_layout(self) -> None:
        """Check every handler before using the saved input positions and output names."""
        if len(self.handlers) != len(self._target_ids_by_handler):
            message = "The number of handlers changed. Rebuild the chain before predicting."
            _LOGGER.error(message)
            raise ValueError(message)

        for i, handler in enumerate(self.handlers):
            if handler.target_ids != self._target_ids_by_handler[i]:
                message = f"Target IDs changed for handler at index {i}. Rebuild the chain before predicting."
                _LOGGER.error(message)
                raise ValueError(message)

            if getattr(handler, "feature_names", None) != self._feature_names[i]:
                message = f"Feature names changed for handler at index {i}. Rebuild the chain before predicting."
                _LOGGER.error(message)
                raise ValueError(message)

            schema = getattr(handler, "schema", None)
            metadata = schema.embedding_features if schema is not None else None
            if metadata is not self._embeddings[i] and metadata != self._embeddings[i]:
                message = f"Embedding metadata changed for handler at index {i}. Rebuild the chain before predicting."
                _LOGGER.error(message)
                raise ValueError(message)

    @property
    def target_ids(self) -> list[str]:
        """Returns a fresh list of the validated target IDs in chain order."""
        return [tid for ids in self._target_ids_by_handler for tid in ids]

    def predict_batch(self, features: Union[np.ndarray, torch.Tensor],
                      batch_size: int = 24,
                      output_device: str | None = None) -> dict[str, torch.Tensor]:
        """
        Run each batch through the entire chain before processing the next one.

        Before running the first model, the chain verifies that each handler
        still has its original target IDs, feature order and embedding metadata. Each handler must
        return one prediction or label column per target ID in the declared order.

        Args:
            features (np.ndarray | torch.Tensor): Shape (N, F) or (F,) for one
                sample. Supply features in the first handler's training order.
            batch_size (int): Positive maximum rows per chain pass. Defaults to 24.
            output_device (str | None): None keeps each target on its handler's
                device. Use "cpu" to offload results after each completed batch.

        Returns:
            dict[str, torch.Tensor]: Target IDs in chain order, each mapped to a
                tensor of shape (N,) in input order. Regression targets contain
                predictions and classification targets contain class IDs. A single
                sample retains the batch dimension.

        Raises:
            ValueError: If a handler's target IDs, feature order or embedding metadata changed, the
                input shape is incompatible with the first handler, or a handler's
                output does not contain one column per target ID.
        """
        self._validate_handler_layout()
        if features.ndim == 1:
            features = features.reshape(1, -1)

        if features.ndim != 2:
            message = f"Expected a 1D sample or a 2D batch. Got shape {tuple(features.shape)}."
            _LOGGER.error(message)
            raise ValueError(message)

        first_names = self._feature_names[0]
        if first_names is not None and features.shape[1] != len(first_names):
            message = f"The first handler expects {len(first_names)} features. Received {features.shape[1]}."
            _LOGGER.error(message)
            raise ValueError(message)

        return _predict_batches(features, self._predict_chunk, batch_size, output_device)

    def _predict_chunk(self, features: Union[np.ndarray, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Pass one slice through every handler before advancing to the next slice."""
        current_features = features
        results: dict[str, torch.Tensor] = {}

        for i, handler in enumerate(self.handlers):
            # 1. Select this handler's inputs and keep all columns available for later handlers.
            indices = self._feature_indices[i]
            handler_features = current_features if indices is None else current_features[:, indices]
            output_dict = handler.predict_batch(handler_features, batch_size=max(1, len(features)))
            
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

            target_ids = self._target_ids_by_handler[i]
            if step_output_reshaped.shape != (len(features), len(target_ids)):
                message = (f"Handler at index {i} returned output shape {tuple(step_output_reshaped.shape)} "
                           f"for {len(features)} rows and {len(target_ids)} target IDs. "
                           "Expected one output row per input and one column per target ID.")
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

    def predict_batch_numpy(self, features: Union[np.ndarray, torch.Tensor],
                            batch_size: int = 24) -> dict[str, np.ndarray]:
        """
        Collect each completed chain batch on the CPU in input order.

        Args:
            features (np.ndarray | torch.Tensor): Shape (N, F) or (F,) for one
                sample in the first handler's training order.
            batch_size (int): Positive maximum rows per chain pass. Defaults to 24.

        Returns:
            dict[str, np.ndarray]: One array of shape (N,) per target ID in chain order. Values are regression predictions or classification IDs.
        """
        tensor_results = self.predict_batch(features, batch_size=batch_size, output_device="cpu")
        return {k: v.numpy() for k, v in tensor_results.items()}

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

