from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch

from ..inference import DragonInferenceHandler
from ..inference._batching import _predict_batches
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

    def predict_text(self,
                     texts: str | Sequence[str] | pd.Series | pd.DataFrame,
                     batch_size: int = 24,
                     output_device: str | None = None) -> dict[str, Any]:
        """Classify raw text in input order using the finalized tokenizer and model.

        Args:
            texts (str | Sequence[str] | pd.Series | pd.DataFrame): A single string,
                a sequence of strings, a Series or a DataFrame with exactly one
                column. Each row must contain a string. Pandas rows are read by
                position, so repeated or unsorted index labels are allowed.
            batch_size (int): Maximum texts to tokenize and classify per batch.
                Must be positive. Defaults to 24.
            output_device (str | None): Destination for the result tensors. None
                keeps them on the model device. Use "cpu" to offload each batch.

        Returns:
            dict[str, Any]: For N texts, "labels" is a tensor of N class IDs and
                "label_names" is a list of N strings. Binary "probabilities" has shape
                (N,) for class 1. The configured threshold determines the binary labels.
                Multiclass "probabilities" has shape (N, C) in class ID order. A single
                string retains N = 1. Results omit pandas index labels.

        Raises:
            TypeError: If the input type is unsupported or any text is missing
                or is not a string.
            ValueError: If the DataFrame has zero or multiple columns, batch_size
                is invalid, or the output device name is invalid.

        Example:
        ```python
        from dragon.keys import InferenceKeys

        results = handler.predict_text(df["review"], batch_size=16, output_device="cpu")
        df["sentiment"] = results[InferenceKeys.LABEL_NAMES]
        ```
        """
        if isinstance(texts, pd.DataFrame):
            if texts.shape[1] != 1:
                message = f"Expected exactly one text column, received {texts.shape[1]}."
                _LOGGER.error(message)
                raise ValueError(message)
            texts = texts.iloc[:, 0]

        if isinstance(texts, str):
            texts = [texts]
        if not isinstance(texts, (Sequence, pd.Series)) or isinstance(texts, (bytes, bytearray)):
            message = "texts must be a string, a sequence of strings, a Series or a single-column DataFrame."
            _LOGGER.error(message)
            raise TypeError(message)
        for position, text in enumerate(texts):
            if not isinstance(text, str):
                message = f"Expected a string at row position {position}, received {type(text).__name__}."
                _LOGGER.error(message)
                raise TypeError(message)

        text_model = cast(DragonTextClassifier, self.model)

        def predict_chunk(batch: Iterable[str]) -> dict[str, torch.Tensor]:
            return self._predict_chunk(text_model._tokenize(list(batch)))

        # Slice the underlying array by position and materialize only the current batch.
        values = texts.array if isinstance(texts, pd.Series) else texts
        result = _predict_batches(values, predict_chunk, batch_size, output_device)
        assert self._idx_to_class is not None  # Validated against the classification head at construction.
        labels = result[PyTorchInferenceKeys.LABELS].tolist()
        return {**result, PyTorchInferenceKeys.LABEL_NAMES: [self._idx_to_class[i] for i in labels]}
