import torch

from .._core import get_logger
from ..inference import DragonInferenceHandler
from ..optimization_tools._optimization_bounds import _OptimizationFeatures
from ..schema import FeatureSchema


_LOGGER = get_logger("Optimization Inputs")


def _require_handler_schema(handler: DragonInferenceHandler) -> FeatureSchema:
    """Require the schema of the handler that receives the search inputs."""
    schema = getattr(handler, "schema", None)
    if not isinstance(schema, FeatureSchema):
        message = ("Optimization requires a FeatureSchema on the inference handler "
                   "(the first handler for a chain). Load a FinalizedFile or use a model with a FeatureSchema.")
        _LOGGER.error(message)
        raise ValueError(message)
    return schema


def _model_inputs(candidates: torch.Tensor, features: _OptimizationFeatures | None,
                  categorical_index_map: dict[int, int] | None, start_at_zero: bool) -> torch.Tensor:
    """Discretize search variables and restore dense zeros only for the inference handler."""
    if features is not None and candidates.shape[-1] != len(features.names):
        message = (f"Expected {len(features.names)} optimization variables in schema order, "
                   f"received {candidates.shape[-1]}. Exclude dense embedding coordinates.")
        _LOGGER.error(message)
        raise ValueError(message)

    # EvoTorch owns the population. Keep the search variables unchanged.
    values = candidates.clone()
    if categorical_index_map:
        first = 0 if start_at_zero else 1
        for index, cardinality in categorical_index_map.items():
            rounded = torch.floor(values[..., index] + 0.5)
            values[..., index] = torch.clamp(rounded, first, first + cardinality - 1)

    if features is None or not features.dense_names:
        return values

    inputs = values.new_zeros((*values.shape[:-1], features.input_width))
    inputs[..., features.indices] = values
    return inputs
