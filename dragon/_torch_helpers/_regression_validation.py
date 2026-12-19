import torch

from .._core import get_logger
from ..keys._keys import MLTaskKeys


_LOGGER = get_logger("Regression Validation")


def _format_regression_output_and_target(
    output: torch.Tensor,
    target: torch.Tensor,
    kind: str,
    batch_size: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Align one prediction per target before computing a standard regression loss.

    A single target may use (N,) or (N, 1). Match the output to the target
    without removing the batch dimension. Multiple targets require identical
    (N, T) shapes. Trainers supply the number of input samples in the batch.
    """
    if not isinstance(output, torch.Tensor) or not isinstance(target, torch.Tensor):
        message = (f"Expected output and target tensors for {kind}. "
                   f"Received {type(output).__name__} and {type(target).__name__}.")
        _LOGGER.error(message)
        raise TypeError(message)

    if target.ndim not in (1, 2) or (target.ndim == 2 and target.size(1) == 0):
        message = f"Expected a batch with at least one target per sample for {kind}. Received {tuple(target.shape)}."
        _LOGGER.error(message)
        raise ValueError(message)

    if batch_size is not None and target.size(0) != batch_size:
        message = f"Expected {batch_size} target rows for {kind}. Received target shape {tuple(target.shape)}."
        _LOGGER.error(message)
        raise ValueError(message)

    rows = target.size(0)
    single_target_shapes = ((rows,), (rows, 1))
    if kind == MLTaskKeys.REGRESSION and target.shape not in single_target_shapes:
        message = f"Single-target regression requires one target per sample. Received target shape {tuple(target.shape)}."
        _LOGGER.error(message)
        raise ValueError(message)

    if output.shape != target.shape:
        if output.shape in single_target_shapes and target.shape in single_target_shapes:
            output = output.reshape_as(target)
        else:
            message = (f"Expected one prediction per target for {kind}. "
                       f"Received output shape {tuple(output.shape)} and target shape {tuple(target.shape)}.")
            _LOGGER.error(message)
            raise ValueError(message)

    return output, target.float()
