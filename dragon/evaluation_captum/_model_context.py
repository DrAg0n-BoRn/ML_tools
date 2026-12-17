from collections.abc import Generator
from contextlib import contextmanager
from itertools import chain

import torch
from torch import nn

from .._core import get_logger


_LOGGER = get_logger("Captum")


@contextmanager
def _evaluation_model(model: nn.Module, device: torch.device) -> Generator[None, None, None]:
    """Borrow a single-device model and preserve the mode of every submodule."""
    devices = {value.device for value in chain(model.parameters(), model.buffers())}
    if len(devices) > 1:
        _LOGGER.error("Captum attribution requires a model on a single device.")
        raise ValueError()

    original_device = next(iter(devices), None)
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        model.to(device)
        yield
    finally:
        try:
            if original_device is not None and original_device != device:
                model.to(original_device)
        finally:
            for module, training in modes:
                module.training = training
