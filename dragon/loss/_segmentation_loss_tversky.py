from typing import Optional
import torch
import torch.nn as nn

from .._core import get_logger, ClassNameMixin

from ._z_helpers import (
    _apply_reduction,
    _prepare_segmentation_inputs,
    _validate_score_classes,
    _validate_ignore_pixel_value
)


_LOGGER = get_logger("Segmentation Loss")


__all__ = [
    "TverskyLoss",
    "FocalTverskyLoss",
]


class TverskyLoss(nn.Module, ClassNameMixin):
    """
    Computes the Tversky Loss for imbalanced binary and multiclass image segmentation.

    Binary logits may have shape [N, H, W] or [N, 1, H, W] with masks of shape [N, H, W].
    
    Tversky Loss is a generalization of the Dice coefficient. It introduces two 
    parameters, alpha and beta, which control the magnitude of penalties for 
    false positives (FP) and false negatives (FN). 
    
    Formula:
        $$ \\mathcal{L}_{\\text{Tversky}} = 1 - \\frac{|P \\cap G|}{|P \\cap G| + \\alpha |P \\setminus G| + \\beta |G \\setminus P|} $$
    """
    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.7,
        score_classes: Optional[list[int]] = None,
        ignore_pixel_value: Optional[int] = None,
    ):
        """
        Args:
            alpha (float): Weight of false positives. 
            beta (float): Weight of false negatives.
            score_classes (list[int] | None): Unique class IDs to score. None scores all
                output channels. Predictions on other classes' pixels can still count
                as false positives for a selected class.
            ignore_pixel_value (int | None): Ground-truth value to exclude from every
                class, e.g. 255 for unlabeled pixels. None keeps all pixels.
        """
        super().__init__()
        
        # validate ratios
        if not (0 <= alpha <= 1):
            _LOGGER.error(f"Alpha must be in [0, 1], got {alpha}")
            raise ValueError()
        if not (0 <= beta <= 1):
            _LOGGER.error(f"Beta must be in [0, 1], got {beta}")
            raise ValueError()
        
        self.alpha = alpha
        self.beta = beta
        self.smooth = 1e-6
        self.score_classes = _validate_score_classes(score_classes)
        self.reduction = "mean"
        self.ignore_pixel_value = _validate_ignore_pixel_value(ignore_pixel_value)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs, targets_one_hot = _prepare_segmentation_inputs(
            logits, targets, self.score_classes, self.ignore_pixel_value
        )

        spatial_dims = tuple(range(2, probs.ndim))
        
        true_positives = torch.sum(probs * targets_one_hot, dim=spatial_dims)
        false_positives = torch.sum(probs * (1.0 - targets_one_hot), dim=spatial_dims)
        false_negatives = torch.sum((1.0 - probs) * targets_one_hot, dim=spatial_dims)

        denominator = true_positives + self.alpha * false_positives + self.beta * false_negatives
        tversky_score = (true_positives + self.smooth) / (denominator + self.smooth)
        
        tversky_loss = 1.0 - tversky_score

        loss = _apply_reduction(tversky_loss, self.reduction)
        return loss


class FocalTverskyLoss(nn.Module, ClassNameMixin):
    """
    Computes the Focal Tversky Loss for imbalanced binary and multiclass image segmentation.

    Binary logits may have shape [N, H, W] or [N, 1, H, W] with masks of shape [N, H, W].
    
    This combines the boundary-focusing properties of Focal Loss with the 
    asymmetric false-positive/false-negative weighting of Tversky Loss.
    
    Formula:
        $$ \\mathcal{L}_{\\text{FocalTversky}} = (1 - \\text{TverskyIndex})^\\gamma $$
    """
    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.7,
        gamma: float = 4.0 / 3.0,
        score_classes: Optional[list[int]] = None,
        ignore_pixel_value: Optional[int] = None,
    ):
        """
        Args:
            alpha (float): Weight of false positives.
            beta (float): Weight of false negatives.
            gamma (float): Focal exponent. Values above one focus more on hard examples.
                For exponents between zero and one, zero losses retain zero gradient.
            score_classes (list[int] | None): Unique class IDs to score before the
                focal transformation. None scores all output channels.
            ignore_pixel_value (int | None): Ground-truth value to exclude from every
                class, e.g. 255 for unlabeled pixels. None keeps all pixels.
        """
        super().__init__()
        self.gamma = gamma
        self.reduction = "mean"
        self.tversky = TverskyLoss(
            alpha=alpha,
            beta=beta,
            score_classes=score_classes,
            ignore_pixel_value=ignore_pixel_value
        )
        self.tversky.reduction = "none"  # Apply reduction after the focal transformation

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        tversky_loss_unreduced = self.tversky(logits, targets)
        
        if 0 < self.gamma < 1:
            # Avoid the singular derivative of a fractional power at zero.
            zero_loss = tversky_loss_unreduced == 0
            safe_loss = tversky_loss_unreduced.masked_fill(zero_loss, 1.0)
            focal_tversky_loss = (safe_loss ** self.gamma).masked_fill(zero_loss, 0.0)
        else:
            focal_tversky_loss = tversky_loss_unreduced ** self.gamma

        loss = _apply_reduction(focal_tversky_loss, self.reduction)
        return loss
