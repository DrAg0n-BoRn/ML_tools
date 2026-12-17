from typing import Union

import torch

from .._core import get_logger


_LOGGER = get_logger("Sequence Validation")


def _validate_sequence_target_names(targets: list[str]) -> None:
    """Validate target names before building the sequence model's output heads."""
    if not targets:
        message = "The 'targets' list cannot be empty."
        _LOGGER.error(message)
        raise ValueError(message)

    for target in targets:
        if "." in target:
            suggestion = target.replace(".", "_")
            message = f"Target '{target}' contains a dot. Use '{suggestion}' instead."
            _LOGGER.error(message)
            raise ValueError(message)


def _validate_sequence_targets(outputs: Union[dict[str, torch.Tensor], torch.Tensor],
                               targets: Union[dict[str, torch.Tensor], torch.Tensor],
                               target_names: list[str], 
                               sequence_output: bool) -> None:
    """Check target coverage before either trainer starts accumulating losses."""
    expected_ndim = 3 if sequence_output else 2
    for label, values in (("outputs", outputs), ("labels", targets)):
        if isinstance(values, dict):
            missing = [name for name in target_names if name not in values]
            if missing:
                message = f"Missing sequence {label} for targets: {missing}."
                _LOGGER.error(message)
                raise ValueError(message)
            for name in target_names:
                head = values[name]
                if not isinstance(head, torch.Tensor):
                    message = f"Expected tensor {label} for target '{name}'."
                    _LOGGER.error(message)
                    raise TypeError(message)
                if label == "labels" and not (head.ndim == expected_ndim - 1 or
                                              (head.ndim == expected_ndim and head.shape[-1] == 1)):
                    message = f"Expected one column of labels for target '{name}'. Received shape {tuple(head.shape)}."
                    _LOGGER.error(message)
                    raise ValueError(message)
            continue

        if not isinstance(values, torch.Tensor):
            message = f"Unsupported sequence {label} type: {type(values)}."
            _LOGGER.error(message)
            raise TypeError(message)
        if label == "outputs" and len(target_names) == 1:
            # A single classification head may have multiple class logits.
            continue

        if len(target_names) == 1 and values.ndim == expected_ndim - 1:
            continue
        if values.ndim != expected_ndim or values.shape[-1] != len(target_names):
            message = f"Expected {len(target_names)} sequence {label} for {target_names}. Received shape {tuple(values.shape)}."
            _LOGGER.error(message)
            raise ValueError(message)
