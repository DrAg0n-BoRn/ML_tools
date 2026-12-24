import torch
from torch import nn

from ..schema import FeatureSchema

from ._base_classifier import _BaseNLPClassifier, _validate_integer


__all__ = [
    "DragonFusionClassifier"
]


def _resolve_groups(schema: FeatureSchema) -> dict[str, list[int]]:
    """Combine sources by role and preserve the model's column order in each branch."""
    groups: dict[str, set[str]] = {
        "embeddings": set(),
        "lexical": set(),
        "statistics": set(),
        "continuous": set(schema.continuous_feature_names)
    }
    if schema.embedding_features is not None:
        for source in schema.embedding_features.values():
            groups["embeddings"].update(source["embeddings"])
            groups["lexical"].update(source["lexical"])
            groups["statistics"].update(source["statistics"])

    return {
        key: [i for i, name in enumerate(schema.feature_names) if name in names]
        for key, names in groups.items() if names
    }


class _FeatureBranch(nn.Module):
    """Select one group of columns and project it to the shared fusion width."""

    indices: torch.Tensor

    def __init__(self, indices: list[int], hidden_dim: int, dropout: float):
        super().__init__()
        # Rebuild positions from the saved schema when restoring the model.
        self.register_buffer("indices", torch.tensor(indices, dtype=torch.long), persistent=False)
        self.projection = nn.Sequential(
            nn.Linear(len(indices), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x.index_select(1, self.indices))


class DragonFusionClassifier(_BaseNLPClassifier):
    """
    Combine semantic embeddings, lexical features and text statistics.

    Each group has its own projection. A learned gate assigns weights to the
    active groups for each example. A residual block refines the weighted sum
    before the output layer. The model accepts a single tensor in schema order.

    Example:

    ```python
    features = nlp.fit_transform(train_df)
    schema = finalize_feature_schema(features, None, embedding_features=nlp.get_embedding_metadata())
    model = DragonFusionClassifier(schema, out_targets=3)
    ```
    """

    def __init__(self,
                 schema: FeatureSchema,
                 out_targets: int,
                 hidden_dim: int = 128,
                 dropout: float = 0.2):
        """
        Args:
            schema (FeatureSchema): Ordered features with text embedding metadata.
                Dense embeddings, lexical features and statistics each share a
                branch across text sources. Ordinary continuous features use
                a separate branch. Empty groups are skipped and a single active
                branch bypasses the gate. Categorical features are unsupported.
            out_targets (int): Use 1 for binary classification, one per class for
                multiclass classification or one per target for multilabel tasks
                and regression.
            hidden_dim (int): Width of each projection and the residual block. Must be at least 2.
            dropout (float): Dropout probability in [0, 1) for the branches and residual block.

        Raises:
            TypeError: If the schema or its embedding metadata has an invalid type.
            ValueError: If the schema lacks text embeddings, includes a non-text
                source or categorical features, or a setting is invalid.
        """
        super().__init__(schema, out_targets, dropout)
        _validate_integer("hidden_dim", hidden_dim, minimum=2)
        groups = _resolve_groups(schema)
        self.model_hparams["hidden_dim"] = hidden_dim
        self.branches = nn.ModuleDict({
            name: _FeatureBranch(indices, hidden_dim, dropout) for name, indices in groups.items()
        })
        self.gate = nn.Linear(hidden_dim * len(groups), len(groups)) if len(groups) > 1 else None
        self.backbone = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, out_targets))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fuse the available feature groups for each row.

        Args:
            x (torch.Tensor): Floating-point features in schema order, shape
                (batch_size, in_features).

        Returns:
            torch.Tensor: Raw logits or regression values of shape (batch_size, out_targets).
        """
        self._validate_input(x)
        branches = [branch(x) for branch in self.branches.values()]
        if self.gate is None:
            fused = branches[0]
        else:
            weights = self.gate(torch.cat(branches, dim=1)).softmax(dim=1)
            fused = (torch.stack(branches, dim=1) * weights.unsqueeze(-1)).sum(dim=1)
        return self.head(fused + self.backbone(fused))

    def _get_finetune_components(self) -> dict[str, nn.Module]:
        """Expose the feature projections, gate, residual block and head to DragonFinetuner."""
        components: dict[str, nn.Module] = {"branches": self.branches}
        if self.gate is not None:
            components["gate"] = self.gate
        components.update({"backbone": self.backbone, "head": self.head})
        return components
