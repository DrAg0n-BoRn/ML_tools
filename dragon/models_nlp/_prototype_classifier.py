from math import isfinite, log, sqrt

import torch
from torch import nn
import torch.nn.functional as F

from .._core import get_logger
from ..schema import FeatureSchema

from ._base_classifier import _BaseNLPClassifier, _validate_integer


_LOGGER = get_logger("Dragon Prototype Classifier")


__all__ = [
    "DragonPrototypeClassifier"
]


class _PrototypeHead(nn.Module):
    """Combine the cosine similarities to each class's trainable prototypes."""

    def __init__(self, embedding_projection_dim: int, num_classes: int, prototypes_per_class: int, temperature: float):
        super().__init__()
        self.temperature = temperature
        self.prototypes = nn.Parameter(torch.empty(num_classes, prototypes_per_class, embedding_projection_dim))
        nn.init.normal_(self.prototypes, std=1.0 / sqrt(embedding_projection_dim))
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embeddings = F.normalize(x, dim=-1, eps=1e-6)
        prototypes = F.normalize(self.prototypes, dim=-1, eps=1e-6)
        similarities = F.linear(embeddings, prototypes.flatten(0, 1))
        scores = similarities.unflatten(1, prototypes.shape[:2]) / self.temperature
        # A smooth maximum lets all prototypes receive gradients during training.
        return torch.logsumexp(scores, dim=2) - log(prototypes.shape[1]) + self.bias


class DragonPrototypeClassifier(_BaseNLPClassifier):
    """
    Classify precomputed embeddings by similarity to learned class prototypes.

    A shared linear projection maps each example into the prototype space.
    Each class score combines temperature-scaled cosine similarities using
    log-mean-exp and a learned bias. DragonTrainer learns the projection and
    prototypes together using the standard classification loss.

    Example:

    ```python
    features = nlp.fit_transform(train_df)
    metadata = nlp.get_embedding_metadata(embeddings_only=True)
    prototype_features = features[list(metadata.feature_names)]
    schema = finalize_feature_schema(prototype_features, None, embedding_features=metadata)
    model = DragonPrototypeClassifier(schema, out_targets=1, prototypes_per_class=5)
    ```
    """

    def __init__(self,
                 schema: FeatureSchema,
                 out_targets: int,
                 embedding_projection_dim: int = 128,
                 prototypes_per_class: int = 3,
                 temperature: float = 0.1,
                 dropout: float = 0.1):
        """
        Args:
            schema (FeatureSchema): Dense text embeddings from one or more sources.
                Use DragonNLP.get_embedding_metadata(embeddings_only=True) and
                select only the corresponding columns for the dataset.
            out_targets (int): Use 1 for binary classification or the number of
                classes for multiclass classification.
            embedding_projection_dim (int): Width of the projected embeddings and class prototypes.
                Must be at least 2.
            prototypes_per_class (int): Positive number of trainable vectors per class.
                Multiple prototypes can represent different examples of the same class.
            temperature (float): Positive, finite divisor for cosine similarities.
                Smaller values give more weight to the closest prototypes.
            dropout (float): Input dropout probability in [0, 1).

        Raises:
            TypeError: If schema is not a FeatureSchema.
            ValueError: If the schema includes non-embedding features or a setting is invalid.
        """
        super().__init__(schema, out_targets, dropout)
        metadata = schema.embedding_features
        if schema.continuous_feature_names or (metadata is not None and any(
                source["lexical"] or source["statistics"] for source in metadata.values())):
            message = ("DragonPrototypeClassifier accepts only dense text embeddings. Exclude continuous, "
                       "lexical and statistical features using get_embedding_metadata(embeddings_only=True).")
            _LOGGER.error(message)
            raise ValueError(message)
        _validate_integer("embedding_projection_dim", embedding_projection_dim, minimum=2)
        _validate_integer("prototypes_per_class", prototypes_per_class)
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not isfinite(temperature) or temperature <= 0):
            message = f"temperature must be a positive finite number. Got: {temperature!r}."
            _LOGGER.error(message)
            raise ValueError(message)

        self.model_hparams.update({
            "embedding_projection_dim": embedding_projection_dim,
            "prototypes_per_class": prototypes_per_class,
            "temperature": temperature
        })
        self.backbone = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.in_features, embedding_projection_dim, bias=False)
        )
        num_classes = 2 if out_targets == 1 else out_targets
        self.head = _PrototypeHead(embedding_projection_dim, num_classes, prototypes_per_class, temperature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute raw logits for DragonTrainer and DragonInferenceHandler.

        Args:
            x (torch.Tensor): Floating-point embeddings in schema order, shape
                (batch_size, in_features).

        Returns:
            torch.Tensor: Logits of shape (batch_size, out_targets). For binary
                classification the single logit is the class 1 score minus the class 0 score.
        """
        self._validate_input(x)
        scores = self.head(self.backbone(x))
        if self.out_targets == 1:
            return scores[:, 1:2] - scores[:, 0:1]
        return scores

    def _get_non_decaying_parameters(self) -> set[str]:
        """Keep normalized prototype vectors out of weight decay."""
        return {"head.prototypes"}

    def _get_finetune_components(self) -> dict[str, nn.Module]:
        """Expose the projection and prototype head to DragonFinetuner."""
        return {"backbone": self.backbone, "head": self.head}
