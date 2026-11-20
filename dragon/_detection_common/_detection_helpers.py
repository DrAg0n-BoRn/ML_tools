"""Shared label-map, loss, and validation handling for detection trainers."""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from numbers import Integral

import torch

from .._core import get_logger


_LOGGER = get_logger("Detection Trainer")


def _merge_detection_class_maps(*maps: Mapping[str, int] | None) -> dict[str, int]:
    """Combines compatible subsets of a detector's label map and rejects conflicting IDs."""
    merged: dict[str, int] = {}
    by_id: dict[int, str] = {}
    for mapping in maps:
        if mapping is None:
            continue
        if not isinstance(mapping, Mapping):
            message = "Detection class_map must be a mapping from names to integer IDs."
            _LOGGER.error(message)
            raise TypeError(message)
        seen_ids: set[int] = set()
        for name, label in mapping.items():
            if (not isinstance(name, str) or not name.strip() or not isinstance(label, Integral)
                    or isinstance(label, bool) or int(label) < 0):
                message = "Detection class maps must assign nonempty names to nonnegative integer IDs."
                _LOGGER.error(message)
                raise ValueError(message)
            code = int(label)
            if (name.casefold() in {"background", "bg"}) != (code == 0):
                message = "Detection class ID zero is reserved for background. Use positive foreground IDs."
                _LOGGER.error(message)
                raise ValueError(message)
            if code in seen_ids:
                message = f"Detection class ID {code} has multiple names in the same class map."
                _LOGGER.error(message)
                raise ValueError(message)
            seen_ids.add(code)
            existing = by_id.get(code)
            if code == 0 and existing and {name.lower(), existing.lower()} <= {"background", "bg"}:
                continue
            if (existing is not None and existing != name) or (name in merged and merged[name] != code):
                message = f"Conflicting detection class maps for {name!r} (ID {code})."
                _LOGGER.error(message)
                raise ValueError(message)
            merged[name] = code
            by_id[code] = name
    return merged


def _check_detection_class_count(model: torch.nn.Module, class_map: Mapping[str, int] | None) -> None:
    """Checks that a Faster R-CNN predictor has an output for every configured class ID."""
    if not class_map:
        return
    detector = getattr(model, "model", model)
    predictor = getattr(getattr(detector, "roi_heads", None), "box_predictor", None)
    score = getattr(predictor, "cls_score", None)
    if isinstance(score, torch.nn.Linear) and max(class_map.values()) >= score.out_features:
        message = (f"Detection class ID {max(class_map.values())} exceeds the predictor range "
                   f"0 to {score.out_features - 1}. Set num_classes to at least max(class_map.values()) + 1.")
        _LOGGER.error(message)
        raise ValueError(message)


def _sum_detection_losses(losses: object) -> torch.Tensor:
    """Checks the detector's training return value and sums its scalar loss terms."""
    if not isinstance(losses, Mapping) or not losses:
        message = "The detector must return a nonempty mapping of losses in training mode."
        _LOGGER.error(message)
        raise ValueError(message)

    terms: list[torch.Tensor] = []
    for name, value in losses.items():
        if not isinstance(value, torch.Tensor) or value.ndim != 0 or not value.is_floating_point():
            message = f"Detection loss {name!r} must be a floating-point scalar tensor."
            _LOGGER.error(message)
            raise ValueError(message)
        terms.append(value)

    total = torch.stack(terms).sum()
    if not torch.isfinite(total).item():
        message = "The total detection loss is not finite."
        _LOGGER.error(message)
        raise ValueError(message)
    return total


@contextmanager
def _detection_validation_mode(model: torch.nn.Module) -> Generator[None, None, None]:
    """Requests loss dictionaries while freezing normalization, dropout, and gradient tracking."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.train()
        for module, _ in modes:
            if isinstance(module, (torch.nn.modules.batchnorm._BatchNorm,
                                   torch.nn.modules.dropout._DropoutNd)):
                module.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training
