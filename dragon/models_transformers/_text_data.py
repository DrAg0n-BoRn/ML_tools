from collections.abc import Sequence, Sized
from numbers import Integral

import torch
from torch.utils.data import TensorDataset

from ..schema import FeatureSchema

from .._core import get_logger


_LOGGER = get_logger("Dragon Text Dataset")


class _TextClassificationDataset(TensorDataset):
    """Padded token IDs, integer class labels and metadata used by DragonTrainer."""

    def __init__(self, input_ids: torch.Tensor, labels: Sequence[str | int] | torch.Tensor,
                 *, class_map: dict[str, int], target_name: str, num_classes: int, vocab_size: int):
        class_count = 2 if num_classes == 1 else num_classes
        if (not isinstance(class_map, dict) or len(class_map) != class_count
                or not all(isinstance(name, str) and name and type(idx) is int
                           for name, idx in class_map.items())
                or set(class_map.values()) != set(range(class_count))):
            message = f"class_map must map {class_count} distinct class names to IDs 0 through {class_count - 1}."
            _LOGGER.error(message)
            raise ValueError(message)
        if not isinstance(target_name, str) or not target_name.strip():
            message = "target_name must be a nonempty string."
            _LOGGER.error(message)
            raise ValueError(message)
        if isinstance(labels, torch.Tensor):
            if labels.ndim == 2 and labels.shape[1] == 1:
                labels = labels.squeeze(1)
            if labels.ndim != 1:
                message = "Expected one class label per text."
                _LOGGER.error(message)
                raise ValueError(message)
            labels = labels.tolist()
        if isinstance(labels, (str, bytes)) or not isinstance(labels, Sized) or len(labels) != input_ids.shape[0]:
            message = f"Expected {input_ids.shape[0]} class labels, one per text."
            _LOGGER.error(message)
            raise ValueError(message)
        encoded = []
        for label in labels:
            if isinstance(label, str) and label in class_map:
                encoded.append(class_map[label])
            elif isinstance(label, Integral) and 0 <= int(label) < class_count:
                encoded.append(int(label))
            else:
                message = f"Unknown class label {label!r}. Use a name or ID from class_map."
                _LOGGER.error(message)
                raise ValueError(message)
        super().__init__(input_ids, torch.tensor(encoded, dtype=torch.long))
        self.class_map = class_map.copy()
        self.target_names = [target_name]
        # The training tensor has one unscaled categorical vocabulary ID per position.
        positions = tuple(f"input_id_{i}" for i in range(input_ids.shape[1]))
        self.schema = FeatureSchema(feature_names=positions, continuous_feature_names=(),
                                    categorical_feature_names=positions,
                                    categorical_index_map=dict.fromkeys(range(len(positions)), vocab_size),
                                    categorical_mappings=None)
        self.feature_scaler = None
        self.target_scaler = None
