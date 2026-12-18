import torch
import torch.nn.functional as F
from typing import Optional

from .._core import get_logger


_LOGGER = get_logger("Custom Loss")


__all__ = [
    "_apply_reduction",
    "_handle_ignore_index",
    "_validate_score_classes",
    "_validate_ignore_pixel_value",
    "_prepare_segmentation_inputs"
]


def _apply_reduction(loss: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    elif reduction == "none":
        return loss
    else:
        _LOGGER.error(f"Unsupported reduction mode: {reduction}")
        raise ValueError()


def _handle_ignore_index(
    probs: torch.Tensor, 
    targets: torch.Tensor, 
    ignore_index: Optional[int], 
    num_classes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Streamlines execution by only applying mask overhead if ignore_index is provided.
    Returns the (potentially masked) probabilities and one-hot encoded targets.
    """
    if ignore_index is None:
        if num_classes == 1:
            targets_one_hot = targets.unsqueeze(1).float()
        else:
            targets_one_hot = F.one_hot(targets.long(), num_classes=num_classes)
            permute_dims = [0, targets_one_hot.ndim - 1] + list(range(1, targets_one_hot.ndim - 1))
            targets_one_hot = targets_one_hot.permute(*permute_dims).float()
        return probs, targets_one_hot

    # Execute masking overhead only when necessary
    valid_mask = (targets != ignore_index).unsqueeze(1)
    safe_targets = torch.where(
        targets == ignore_index, 
        torch.zeros_like(targets), 
        targets
    ).long()

    if num_classes == 1:
        targets_one_hot = safe_targets.unsqueeze(1).float()
    else:
        targets_one_hot = F.one_hot(safe_targets, num_classes=num_classes)
        permute_dims = [0, targets_one_hot.ndim - 1] + list(range(1, targets_one_hot.ndim - 1))
        targets_one_hot = targets_one_hot.permute(*permute_dims).float()

    probs = probs * valid_mask
    targets_one_hot = targets_one_hot * valid_mask

    return probs, targets_one_hot


def _validate_score_classes(score_classes: Optional[list[int]]) -> Optional[list[int]]:
    """Check the requested class IDs and keep a copy of the caller's selection."""
    if score_classes is None:
        return None

    if not isinstance(score_classes, list) or any(type(class_id) is not int for class_id in score_classes):
        message = "score_classes must be a list of integer class IDs or None."
        _LOGGER.error(message)
        raise TypeError(message)

    if not score_classes:
        message = "score_classes cannot be empty. Use None to score all classes."
        _LOGGER.error(message)
        raise ValueError(message)

    if any(class_id < 0 for class_id in score_classes) or len(set(score_classes)) != len(score_classes):
        message = f"score_classes must contain unique, nonnegative class IDs. Got {score_classes}."
        _LOGGER.error(message)
        raise ValueError(message)

    return score_classes.copy()


def _validate_ignore_pixel_value(ignore_pixel_value: Optional[int]) -> Optional[int]:
    """An ignored pixel value may be outside the model's class range."""
    if ignore_pixel_value is not None and type(ignore_pixel_value) is not int:
        message = "ignore_pixel_value must be an integer or None."
        _LOGGER.error(message)
        raise TypeError(message)

    return ignore_pixel_value


def _prepare_segmentation_inputs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    score_classes: Optional[list[int]],
    ignore_pixel_value: Optional[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize binary image shapes, mask ignored pixels and select the channels to score."""
    # Both vision trainers can pass binary logits and masks as [N, H, W].
    if logits.ndim == 3 and logits.shape == targets.shape:
        logits = logits.unsqueeze(1)

    num_classes = logits.shape[1]
    if score_classes is not None and max(score_classes) >= num_classes:
        message = f"score_classes must contain IDs from 0 to {num_classes - 1}. Got {score_classes}."
        _LOGGER.error(message)
        raise ValueError(message)

    probs = torch.sigmoid(logits) if num_classes == 1 else F.softmax(logits, dim=1)
    if targets.ndim == logits.ndim and targets.shape[1] == 1:
        targets = targets.squeeze(1)

    probs, targets_one_hot = _handle_ignore_index(probs, targets, ignore_pixel_value, num_classes)

    # Keep the full softmax so predictions on other classes can still count as false positives.
    if score_classes is not None:
        probs = probs[:, score_classes]
        targets_one_hot = targets_one_hot[:, score_classes]

    return probs, targets_one_hot
