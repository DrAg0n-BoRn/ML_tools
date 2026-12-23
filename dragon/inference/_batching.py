"""Ordered inference batches shared by the PyTorch handlers."""

from collections.abc import Callable, Generator
from typing import Any

import torch

from .._core import get_logger


_LOGGER = get_logger("Inference Batching")


def _batch_slices(size: int, batch_size: int) -> Generator[slice, None, None]:
    """Keep the input order and let the model handle an empty batch as before."""
    if type(batch_size) is not int or batch_size < 1:
        message = "batch_size must be a positive integer."
        _LOGGER.error(message)
        raise ValueError(message)
    if size == 0:
        yield slice(0, 0)
    for start in range(0, size, batch_size):
        yield slice(start, min(start + batch_size, size))


def _output_device(output_device: str | None) -> torch.device | None:
    """Resolve an explicit destination without moving the model or changing its device."""
    if output_device is None:
        return None
    if not isinstance(output_device, str):
        message = "output_device must be a device string or None."
        _LOGGER.error(message)
        raise TypeError(message)
    try:
        device = torch.device(output_device)
    except RuntimeError as exc:
        message = f"Invalid output_device {output_device!r}."
        _LOGGER.error(message)
        raise ValueError(message) from exc
    if device.type == "meta":
        message = "output_device must store prediction values."
        _LOGGER.error(message)
        raise ValueError(message)
    return device


@torch.no_grad()
def _predict_batches(inputs: Any,
                     predict: Callable[[Any], dict[str, torch.Tensor]],
                     batch_size: int,
                     output_device: str | None) -> dict[str, torch.Tensor]:
    """Write each result directly into its original row range on the destination device."""
    device = _output_device(output_device)
    size = len(inputs)
    results: dict[str, torch.Tensor] = {}

    def collect(rows: slice, batch: dict[str, torch.Tensor]) -> None:
        if not batch or (results and batch.keys() != results.keys()):
            message = "Every inference batch must return the same nonempty set of output keys."
            _LOGGER.error(message)
            raise ValueError(message)

        for key, value in batch.items():
            if not isinstance(value, torch.Tensor) or value.ndim == 0 or len(value) != rows.stop - rows.start:
                message = f"Expected one output row per input for '{key}' at positions {rows.start}:{rows.stop}."
                _LOGGER.error(message)
                raise ValueError(message)
            if size <= batch_size:
                results[key] = value if device is None else value.to(device)
                continue

            # A final torch.cat would temporarily require a second copy of all outputs.
            if key not in results:
                results[key] = value.new_empty((size, *value.shape[1:]), device=device or value.device)
            target = results[key]
            if target.shape[1:] != value.shape[1:] or target.dtype != value.dtype:
                message = f"Inconsistent output shape or dtype across inference batches for '{key}'."
                _LOGGER.error(message)
                raise ValueError(message)
            target[rows].copy_(value)

    for rows in _batch_slices(size, batch_size):
        # Keep temporary outputs local to collect so they expire before the next forward pass.
        collect(rows, predict(inputs[rows]))
    return results
