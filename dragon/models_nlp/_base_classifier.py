from typing import Any

import torch

from ..models._base_save_load import _ArchitectureBuilder
from ..schema import FeatureSchema
from ..schema._schema_validation import _column_names

from .._core import get_logger
from ..keys._keys import SchemaKeys


_LOGGER = get_logger("Dragon NLP Models")


def _validate_integer(name: str, value: int, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        message = f"{name} must be an integer greater than or equal to {minimum}. Got: {value!r}."
        _LOGGER.error(message)
        raise ValueError(message)


class _BaseNLPClassifier(_ArchitectureBuilder):
    """Shared input and architecture handling for precomputed NLP features."""

    def __init__(self, schema: FeatureSchema, out_targets: int, dropout: float):
        super().__init__()
        _validate_integer("out_targets", out_targets)
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
            message = f"dropout must be in the range [0, 1). Got: {dropout!r}."
            _LOGGER.error(message)
            raise ValueError(message)

        if not isinstance(schema, FeatureSchema):
            message = "schema must be a FeatureSchema."
            _LOGGER.error(message)
            raise TypeError(message)
        if schema.categorical_feature_names or schema.categorical_index_map or schema.categorical_mappings:
            message = f"{type(self).__name__} does not support categorical features."
            _LOGGER.error(message)
            raise ValueError(message)
        if schema.embedding_features is None:
            message = "The schema must include DragonEmbedding metadata for at least one text source."
            _LOGGER.error(message)
            raise ValueError(message)

        _column_names(schema.feature_names, "feature_names", required=True)
        schema._validate_feature_groups()
        if any(source["source"] != "text" for source in schema.embedding_features.values()):
            message = f"{type(self).__name__} requires text sources in embedding_features."
            _LOGGER.error(message)
            raise ValueError(message)

        self.schema = schema
        self.in_features = len(schema.feature_names)
        self.out_targets = out_targets
        self.model_hparams["dropout"] = dropout

    def _validate_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor) or not x.is_floating_point():
            message = "Expected a floating-point tensor of precomputed text features."
            _LOGGER.error(message)
            raise TypeError(message)
        if x.ndim != 2 or x.shape[1] != self.in_features:
            message = f"Expected input shape (batch_size, {self.in_features}). Got: {tuple(x.shape)}."
            _LOGGER.error(message)
            raise ValueError(message)

    def get_architecture_config(self) -> dict[str, Any]:
        """Return the schema and constructor settings for architecture and FinalizedFile loading."""
        return {
            SchemaKeys.SCHEMA_DICT: self.schema.to_dict(),
            "out_targets": self.out_targets,
            **self.model_hparams
        }

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_targets={self.out_targets}"
