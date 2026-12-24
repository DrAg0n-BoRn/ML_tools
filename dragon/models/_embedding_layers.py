# SOURCE CODE: Adapted and modified from:
# https://github.com/manujosephv/pytorch_tabular/blob/main/LICENSE
# https://github.com/Qwicen/node/blob/master/LICENSE.md
# https://github.com/jrzaurin/pytorch-widedeep?tab=readme-ov-file#license
# https://github.com/rixwew/pytorch-fm/blob/master/LICENSE
# https://arxiv.org/abs/1705.08741v2

import torch
import torch.nn as nn
import math
import numpy as np
from collections.abc import Sequence
from typing import Optional, cast

from .._core import get_logger
from ..schema import FeatureSchema


_LOGGER = get_logger("Tabular Embeddings")


def _categorical_codes(x: torch.Tensor, indices: list[int], cardinalities: list[int],
                       feature_names: tuple[str, ...]) -> torch.Tensor:
    """Validate the whole batch before passing indices to the embedding layers."""
    values = x[:, indices]
    codes = values.long()
    if not indices:
        return codes

    limits = codes.new_tensor(cardinalities)
    valid = (values == codes) & (codes >= 0) & (codes < limits)
    if not valid.all():
        column = int((~valid).nonzero()[0, 1].item())
        index = indices[column]
        name = feature_names[index] if feature_names else index
        message = f"Invalid category code for feature '{name}'. Expected integers from 0 to {cardinalities[column] - 1}."
        _LOGGER.error(message)
        raise ValueError(message)
    return codes


class GhostBatchNorm1d(nn.Module):
    """
    Simulates Ghost Batch Normalization by processing the batch in chunks.
    """
    def __init__(self, num_features, virtual_batch_size=None, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.virtual_batch_size = virtual_batch_size
        self.bn = nn.BatchNorm1d(num_features, momentum=momentum)

    def forward(self, x):
        # Optimize for inference and small batches by skipping chunking
        if not self.training or self.virtual_batch_size is None or x.shape[0] <= self.virtual_batch_size:
            return self.bn(x)

        # if self.virtual_batch_size is None or x.shape[0] <= self.virtual_batch_size:
        #     return self.bn(x)

        # Split into chunks
        chunks = x.chunk(int(np.ceil(x.shape[0] / self.virtual_batch_size)), 0)
        res = [self.bn(chunk) for chunk in chunks]
        return torch.cat(res, 0)


class Embedding1dLayer(nn.Module):
    """
    Concatenates continuous features and learned categorical embeddings.
    """
    def __init__(
        self,
        continuous_dim: int,
        categorical_embedding_dims: list[tuple[int, int]],
        embedding_dropout: float = 0.0,
        batch_norm_continuous_input: bool = False,
        virtual_batch_size: Optional[int] = None,
    ):
        super().__init__()
        self.continuous_dim = continuous_dim
        self.categorical_embedding_dims = categorical_embedding_dims
        self.batch_norm_continuous_input = batch_norm_continuous_input

        self.cat_embedding_layers = nn.ModuleList([nn.Embedding(x, y) for x, y in categorical_embedding_dims])

        if embedding_dropout > 0:
            self.embd_dropout = nn.Dropout(embedding_dropout)
        else:
            self.embd_dropout = None

        if batch_norm_continuous_input:
            self.normalizing_batch_norm = GhostBatchNorm1d(continuous_dim, virtual_batch_size)

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        embed = None
        # Process Continuous
        if self.continuous_dim > 0:
            if self.batch_norm_continuous_input:
                embed = self.normalizing_batch_norm(x_cont)
            else:
                embed = x_cont

        # Process Categorical
        if len(self.categorical_embedding_dims) > 0:
            categorical_embed = torch.cat(
                [
                    embedding_layer(x_cat[:, i])
                    for i, embedding_layer in enumerate(self.cat_embedding_layers)
                ],
                dim=1,
            )
            if embed is None:
                embed = categorical_embed
            else:
                embed = torch.cat([embed, categorical_embed], dim=1)

        if self.embd_dropout is not None:
            embed = self.embd_dropout(embed)
        return embed # type: ignore


class SharedEmbeddings(nn.Module):
    """Enables different values in a categorical feature to share some embeddings across."""
    def __init__(
        self,
        num_embed: int,
        embed_dim: int,
        add_shared_embed: bool = False,
        frac_shared_embed: float = 0.25,
    ):
        super().__init__()
        self.add_shared_embed = add_shared_embed
        self.embed = nn.Embedding(num_embed, embed_dim, padding_idx=0)

        # Clamp initialization as per pytorch_tabular defaults
        with torch.no_grad():
            self.embed.weight.data.clamp_(-2, 2)

        if add_shared_embed:
            col_embed_dim = embed_dim
        else:
            col_embed_dim = int(embed_dim * frac_shared_embed)

        self.shared_embed = nn.Parameter(torch.empty(1, col_embed_dim).uniform_(-1, 1))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        out = self.embed(X)
        shared_embed = self.shared_embed.expand(out.shape[0], -1)
        if self.add_shared_embed:
            out += shared_embed
        else:
            out[:, : shared_embed.shape[1]] = shared_embed
        return out


class _EmbeddingProjection(nn.Module):
    """Project each source's dense coordinates into one token in input column order."""
    def __init__(self, schema: FeatureSchema, feature_names: Sequence[str], projection_dim: int):
        super().__init__()
        sources: dict[str, str] = {}
        if schema.embedding_features is not None:
            schema._validate_feature_groups()
            for name, source in schema.embedding_features.items():
                for column in source["embeddings"]:
                    sources[column] = name

        # Column order also determines source order, independently of JSON key order.
        groups: dict[str, list[int]] = {}
        self.remaining_indices: list[int] = []
        for index, column in enumerate(feature_names):
            if column in sources:
                groups.setdefault(sources[column], []).append(index)
            else:
                self.remaining_indices.append(index)

        self.indices = list(groups.values())
        self.projections = nn.ModuleList([
            nn.Linear(len(indices), projection_dim) for indices in self.indices
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Preserve batch and optional time dimensions before the source and token dimensions."""
        tokens = []
        for indices, layer in zip(self.indices, self.projections):
            projection = cast(nn.Linear, layer)
            tokens.append(projection(x[..., indices].to(projection.weight.dtype)))
        return torch.stack(tokens, dim=-2)


class Embedding2dLayer(nn.Module):
    """
    Produce one token per numerical or categorical column and one per dense source.
    Lexical and statistical columns follow the numerical path.
    """
    def __init__(
        self,
        schema: FeatureSchema,
        embedding_dim: int,
        shared_embedding_strategy: Optional[str] = None,
        frac_shared_embed: float = 0.25,
        embedding_bias: bool = False,
        batch_norm_continuous_input: bool = False,
        embedding_dropout: float = 0.0,
        initialization: Optional[str] = None,
    ):
        super().__init__()
        self.feature_names = schema.feature_names
        categorical = schema._ordered_categorical_map()
        self.categorical_indices = list(categorical)
        self.cardinalities = list(categorical.values())
        self.embedding_projection = _EmbeddingProjection(schema, schema.feature_names, embedding_dim)
        self.numerical_indices = [i for i in self.embedding_projection.remaining_indices if i not in categorical]
        self.continuous_dim = len(self.numerical_indices)
        self.num_tokens = self.continuous_dim + len(categorical) + len(self.embedding_projection.indices)
        self.embedding_dim = embedding_dim
        self.batch_norm_continuous_input = batch_norm_continuous_input
        self.shared_embedding_strategy = shared_embedding_strategy
        self.frac_shared_embed = frac_shared_embed
        self.embedding_bias = embedding_bias

        # Initialization Helper
        d_sqrt_inv = 1 / math.sqrt(embedding_dim)
        def init_weights(m):
            if initialization == "kaiming_uniform":
                nn.init.uniform_(m, a=-d_sqrt_inv, b=d_sqrt_inv)
            elif initialization == "kaiming_normal":
                nn.init.normal_(m, std=d_sqrt_inv)

        # 1. Categorical Embeddings
        if self.shared_embedding_strategy is not None:
            self.cat_embedding_layers = nn.ModuleList(
                [
                    SharedEmbeddings(
                        c,
                        self.embedding_dim,
                        add_shared_embed=(self.shared_embedding_strategy == "add"),
                        frac_shared_embed=self.frac_shared_embed,
                    )
                    for c in self.cardinalities
                ]
            )
        else:
            self.cat_embedding_layers = nn.ModuleList(
                [nn.Embedding(c, self.embedding_dim) for c in self.cardinalities]
            )

        # 2. Categorical Bias
        if embedding_bias:
            self.cat_embedding_bias = nn.Parameter(torch.Tensor(len(self.cardinalities), self.embedding_dim))
            init_weights(self.cat_embedding_bias)

        # 3. Continuous Embedding
        self.cont_embedding_layer = nn.Embedding(self.continuous_dim, self.embedding_dim)
        if embedding_bias:
            self.cont_embedding_bias = nn.Parameter(torch.Tensor(self.continuous_dim, self.embedding_dim))
            init_weights(self.cont_embedding_bias)

        if batch_norm_continuous_input and self.continuous_dim:
            self.normalizing_batch_norm = nn.BatchNorm1d(self.continuous_dim)

        if embedding_dropout > 0:
            self.embd_dropout = nn.Dropout(embedding_dropout)
        else:
            self.embd_dropout = None

        # Apply initialization to layers
        if initialization:
            for projection in self.embedding_projection.projections:
                init_weights(projection.weight)
            for m in self.cat_embedding_layers:
                if isinstance(m, nn.Embedding):
                    init_weights(m.weight)
                elif isinstance(m, SharedEmbeddings):
                    init_weights(m.embed.weight)
                    init_weights(m.shared_embed)
            init_weights(self.cont_embedding_layer.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = []
        if self.continuous_dim:
            x_cont = x[:, self.numerical_indices].float()
            if self.batch_norm_continuous_input:
                x_cont = self.normalizing_batch_norm(x_cont)
            cont_idx = torch.arange(self.continuous_dim, device=x.device).expand(x.size(0), -1)
            cont_embed = x_cont.unsqueeze(2) * self.cont_embedding_layer(cont_idx)
            if self.embedding_bias:
                cont_embed += self.cont_embedding_bias
            tokens.append(cont_embed)

        if self.categorical_indices:
            x_cat = _categorical_codes(x, self.categorical_indices, self.cardinalities, self.feature_names)
            cat_embed = torch.stack([layer(x_cat[:, i]) for i, layer in enumerate(self.cat_embedding_layers)], dim=1)
            if self.embedding_bias:
                cat_embed += self.cat_embedding_bias
            tokens.append(cat_embed)

        if self.embedding_projection.indices:
            tokens.append(self.embedding_projection(x))

        embed = torch.cat(tokens, dim=1)
        if self.embd_dropout is not None:
            embed = self.embd_dropout(embed)
        return embed
