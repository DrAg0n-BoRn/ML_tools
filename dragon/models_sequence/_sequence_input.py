import torch
from torch import nn

from .._core import get_logger
from ..keys._keys import MLTaskKeys
from ..models._embedding_layers import _EmbeddingProjection
from ..schema import FeatureSchema


_LOGGER = get_logger("Sequence Input")


class _SequenceInput(nn.Module):
    """Resolve the sequence dataset layout and project dense sources at each time step."""
    def __init__(self, schema: FeatureSchema, targets: list[str], prediction_mode: str,
                 embedding_projection_dim: int, embedding_dropout: float):
        super().__init__()
        self.feature_names = list(schema.feature_names)
        if prediction_mode in (MLTaskKeys.EXOGENOUS_SEQUENCE_SEQUENCE, MLTaskKeys.EXOGENOUS_SEQUENCE_VALUE):
            self.feature_names = [name for name in self.feature_names if name not in targets]

        if schema.embedding_features is not None:
            if (isinstance(embedding_projection_dim, bool) or not isinstance(embedding_projection_dim, int)
                    or embedding_projection_dim < 1):
                message = "embedding_projection_dim must be a positive integer."
                _LOGGER.error(message)
                raise ValueError(message)
            if not 0.0 <= embedding_dropout < 1.0:
                message = "embedding_dropout must be between 0.0 (inclusive) and 1.0 (exclusive)."
                _LOGGER.error(message)
                raise ValueError(message)

        self.projection = _EmbeddingProjection(schema, self.feature_names, embedding_projection_dim)
        self.out_features = len(self.feature_names)
        if self.projection.indices:
            self.out_features = len(self.projection.remaining_indices) + len(self.projection.indices) * embedding_projection_dim
            self.dropout = nn.Dropout(embedding_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Keep scalar columns in input order, then append the projected vectors."""
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        if x.ndim != 3 or x.shape[-1] != len(self.feature_names):
            message = f"Expected a sequence with {len(self.feature_names)} input features, got shape {tuple(x.shape)}."
            _LOGGER.error(message)
            raise ValueError(message)
        if not self.projection.indices:
            return x

        projected = self.dropout(torch.relu(self.projection(x))).flatten(start_dim=-2)
        return torch.cat([x[..., self.projection.remaining_indices], projected], dim=-1)
