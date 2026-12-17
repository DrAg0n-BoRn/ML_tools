from typing import Optional
import torch
import torch.nn as nn

from .._core import ClassNameMixin

from ._z_helpers import (
    _prepare_segmentation_inputs,
    _validate_score_classes,
    _validate_ignore_pixel_value
)


__all__ = [
    "_BaseDiceLoss"
]


class _BaseDiceLoss(nn.Module, ClassNameMixin):
    def __init__(
        self,
        score_classes: Optional[list[int]] = None,
        ignore_pixel_value: Optional[int] = None,
    ):
        super().__init__()
        self.smooth = 1e-6
        self.score_classes = _validate_score_classes(score_classes)
        self.ignore_pixel_value = _validate_ignore_pixel_value(ignore_pixel_value)
        self.reduction = "mean"

    def _prepare_inputs(self, logits: torch.Tensor, targets: torch.Tensor):
        probs, targets_one_hot = _prepare_segmentation_inputs(
            logits, targets, self.score_classes, self.ignore_pixel_value
        )

        spatial_dims = tuple(range(2, logits.ndim))

        intersection = torch.sum(probs * targets_one_hot, dim=spatial_dims)
        cardinality = torch.sum(probs + targets_one_hot, dim=spatial_dims)

        return intersection, cardinality, targets_one_hot, spatial_dims
