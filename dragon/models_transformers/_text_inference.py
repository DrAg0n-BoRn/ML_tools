from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from ..inference import DragonInferenceHandler
from ..ML_finalize_handler import FinalizedFileHandler

from ..keys._keys import MLTaskKeys, PyTorchInferenceKeys
from .._core import get_logger

from ._text_classifier import DragonTextClassifier


_LOGGER = get_logger("Dragon Text Classification Inference")


class DragonTextClassificationInference(DragonInferenceHandler):
    """Predict from raw text using the tokenizer and weights in one finalized file.

    Example:
        handler = DragonTextClassificationInference.from_finalizedfile("classifier.pth")
        results = handler.predict_text(["Please reset my password.", "Where is my order?"])
        # check results[InferenceKeys.LABELS], results[InferenceKeys.PROBABILITIES], results[InferenceKeys.LABEL_NAMES]
    """

    _finalized_tasks = (MLTaskKeys.BINARY_CLASSIFICATION, MLTaskKeys.MULTICLASS_CLASSIFICATION)

    def __init__(self, 
                 model: DragonTextClassifier, 
                 state_dict: str | Path | FinalizedFileHandler,
                 device: str = "cpu"):
        if not isinstance(model, DragonTextClassifier):
            message = "Text inference requires a finalized DragonTextClassifier."
            _LOGGER.error(message)
            raise TypeError(message)
        super().__init__(model=model, state_dict=state_dict, device=device)
        if self.task not in self._finalized_tasks or self.feature_scaler or self.target_scaler:
            message = "Text inference requires binary or multiclass classification with unscaled token IDs and labels."
            _LOGGER.error(message)
            raise ValueError(message)
        binary = self.task == MLTaskKeys.BINARY_CLASSIFICATION
        class_count = 2 if binary else model.num_classes
        if (binary != (model.num_classes == 1) or self._idx_to_class is None
                or set(self._idx_to_class) != set(range(class_count))):
            message = "The finalized classification task and class map must match the classifier head."
            _LOGGER.error(message)
            raise ValueError(message)

    def _preprocess_input(self, features: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Keep integer token IDs intact when using Dragon's numeric batch prediction path."""
        if isinstance(features, np.ndarray):
            if not features.flags.writeable or any(stride < 0 for stride in features.strides):
                features = features.copy()
            features = torch.from_numpy(features)
        return features.to(self.device)

    def predict_text(self, texts: str | Sequence[str]) -> dict[str, Any]:
        """Return class IDs, probabilities and class names for one text or a batch.

        Results retain the batch dimension for a single string. Binary probabilities
        are for class 1 and use the finalized threshold. Multiclass probabilities
        follow class ID order.
        """
        text_model = cast(DragonTextClassifier, self.model)
        result = self.predict_batch(text_model._tokenize(texts))
        assert self._idx_to_class is not None  # Validated against the classification head at construction.
        labels = result[PyTorchInferenceKeys.LABELS].tolist()
        return {**result, PyTorchInferenceKeys.LABEL_NAMES: [self._idx_to_class[i] for i in labels]}
