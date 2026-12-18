import torch

from .._core import get_logger
from ..keys._keys import MLTaskKeys


_LOGGER = get_logger("Distribution Validation")


def _distribution_target_count(target: torch.Tensor, batch_size: int, kind: str) -> int:
    """Determine the target count from the labels in the current batch."""
    if not isinstance(target, torch.Tensor):
        message = f"Distribution regression requires a target tensor, received {type(target).__name__}."
        _LOGGER.error(message)
        raise TypeError(message)

    if kind == MLTaskKeys.REGRESSION:
        if target.shape in ((batch_size,), (batch_size, 1)):
            return 1
        expected = f"({batch_size},) or ({batch_size}, 1)"
    else:
        if target.ndim == 2 and target.shape[0] == batch_size and target.shape[1] > 0:
            return target.shape[1]
        expected = f"({batch_size}, T) with at least one target"

    message = f"Expected target shape {expected} for {kind}, received {tuple(target.shape)}."
    _LOGGER.error(message)
    raise ValueError(message)


def _split_distribution_output(
    output: torch.Tensor,
    batch_size: int,
    num_targets: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Validate the model output before separating means from variance logits.

    Training supplies the target count from the batch. Multitarget inference
    without target IDs can check only the batch size and equal, nonempty halves.
    """
    if not isinstance(output, torch.Tensor):
        message = f"Distribution regression requires one output tensor, received {type(output).__name__}."
        _LOGGER.error(message)
        raise ValueError(message)

    if num_targets is None:
        if (output.ndim != 2 or output.shape[0] != batch_size
                or output.shape[1] == 0 or output.shape[1] % 2 != 0):
            message = (f"Expected distribution output shape ({batch_size}, 2 * T) with a positive, even "
                       f"number of columns for means and variance logits, received {tuple(output.shape)}.")
            _LOGGER.error(message)
            raise ValueError(message)
    elif num_targets < 1:
        message = "Distribution regression requires at least one target."
        _LOGGER.error(message)
        raise ValueError(message)
    elif output.shape != (batch_size, 2 * num_targets):
        message = ("Distribution regression requires one mean and one variance logit per target. "
                   f"Expected output shape ({batch_size}, {2 * num_targets}), received {tuple(output.shape)}.")
        if output.ndim == 2 and output.shape[1] != 2 * num_targets:
            message += f" Set the model output dimension to {2 * num_targets}."
        _LOGGER.error(message)
        raise ValueError(message)

    mean, var_logits = torch.tensor_split(output, 2, dim=1)
    return mean, var_logits
