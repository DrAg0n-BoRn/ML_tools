# SOURCE CODE: Adapted and modified from:
# https://github.com/manujosephv/pytorch_tabular/blob/main/LICENSE
# https://github.com/Qwicen/node/blob/master/LICENSE.md
# https://github.com/jrzaurin/pytorch-widedeep?tab=readme-ov-file#license
# https://github.com/rixwew/pytorch-fm/blob/master/LICENSE
# https://arxiv.org/abs/1705.08741v2

import torch
import torch.nn as nn
import random
from collections.abc import Callable

from ._activations import (
    entmax15,
    RSoftmax,
)


class GatedFeatureLearningUnit(nn.Module):
    def __init__(
        self,
        n_features_in: int,
        n_stages: int,
        feature_mask_function: Callable = entmax15,
        feature_sparsity: float = 0.3,
        learnable_sparsity: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_features_in = n_features_in
        self.feature_mask_function = feature_mask_function
        self._dropout = dropout
        self.n_stages = n_stages
        self.feature_sparsity = feature_sparsity
        self.learnable_sparsity = learnable_sparsity

        self.W_in = nn.ModuleList(
            [nn.Linear(2 * self.n_features_in, 2 * self.n_features_in) for _ in range(self.n_stages)]
        )
        self.W_out = nn.ModuleList(
            [nn.Linear(2 * self.n_features_in, self.n_features_in) for _ in range(self.n_stages)]
        )

        # Create Feature Masks
        # In the original code, they sample random beta.

        feature_masks = torch.cat(
            [
                torch.distributions.Beta(
                    torch.tensor([random.uniform(0.5, 10.0)]),
                    torch.tensor([random.uniform(0.5, 10.0)]),
                )
                .sample((self.n_features_in,))
                .squeeze(-1)
                for _ in range(self.n_stages)
            ]
        ).reshape(self.n_stages, self.n_features_in)
        self.feature_masks = nn.Parameter(feature_masks, requires_grad=True)

        if getattr(self.feature_mask_function, "__name__", "") == "t_softmax":
            t = RSoftmax.calculate_t(self.feature_masks, r=torch.tensor([self.feature_sparsity]), dim=-1)
            self.t = nn.Parameter(t, requires_grad=self.learnable_sparsity)

        self.dropout = nn.Dropout(self._dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        is_t_softmax = getattr(self.feature_mask_function, "__name__", "") == "t_softmax"
        t = torch.relu(self.t) if is_t_softmax else None

        for d in range(self.n_stages):
            if is_t_softmax:
                feature = self.feature_mask_function(self.feature_masks[d], t[d]) * x # type: ignore
            else:
                feature = self.feature_mask_function(self.feature_masks[d]) * x

            h_in = self.W_in[d](torch.cat([feature, h], dim=-1))
            z = torch.sigmoid(h_in[:, : self.n_features_in])
            r = torch.sigmoid(h_in[:, self.n_features_in :])
            h_out = torch.tanh(self.W_out[d](torch.cat([r * h, x], dim=-1)))
            h = self.dropout((1 - z) * h + z * h_out)
        return h


class NeuralDecisionStump(nn.Module):
    def __init__(
        self,
        n_features: int,
        binning_activation: Callable = entmax15,
        feature_mask_function: Callable = entmax15,
        feature_sparsity: float = 0.8,
        learnable_sparsity: bool = True,
    ):
        super().__init__()
        self._num_cutpoints = 1
        self._num_leaf = 2
        self.n_features = n_features
        self.binning_activation = binning_activation
        self.feature_mask_function = feature_mask_function

        alpha = random.uniform(0.5, 10.0)
        beta = random.uniform(0.5, 10.0)
        feature_mask = (
            torch.distributions.Beta(torch.tensor([alpha]), torch.tensor([beta])).sample((self.n_features,)).squeeze(-1)
        )
        self.feature_mask = nn.Parameter(feature_mask, requires_grad=True)

        if getattr(self.feature_mask_function, "__name__", "") == "t_softmax":
            t = RSoftmax.calculate_t(self.feature_mask, r=torch.tensor([feature_sparsity]))
            self.t = nn.Parameter(t, requires_grad=learnable_sparsity)

        W = torch.linspace(1.0, self._num_cutpoints + 1.0, self._num_cutpoints + 1, requires_grad=False).reshape(1, 1, -1)
        self.register_buffer("W", W)

        cutpoints = torch.rand([self.n_features, self._num_cutpoints])
        # Append zeros to the beginning of each row
        cutpoints = torch.cat([torch.zeros([self.n_features, 1], device=cutpoints.device), cutpoints], 1)
        self.cut_points = nn.Parameter(cutpoints, requires_grad=True)
        self.leaf_responses = nn.Parameter(torch.rand(self.n_features, self._num_leaf), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self.feature_mask_function, "__name__", "") == "t_softmax":
            t = torch.relu(self.t)
            feature_mask = self.feature_mask_function(self.feature_mask, t)
        else:
            feature_mask = self.feature_mask_function(self.feature_mask)

        # Repeat W for each batch size using broadcasting
        W = torch.ones(x.size(0), 1, 1, device=x.device) * self.W # type: ignore
        # Binning features
        # x: (B, Features) -> (B, Features, 1) -> bmm -> (B, Features, Cutpoints+1)
        x_out = torch.bmm(x.unsqueeze(-1), W) - self.cut_points.unsqueeze(0)
        x_out = self.binning_activation(x_out)
        x_out = x_out * self.leaf_responses.unsqueeze(0)
        x_out = (x_out * feature_mask.reshape(1, -1, 1)).sum(dim=1)
        return x_out, feature_mask # type: ignore


class NeuralDecisionTree(nn.Module):
    def __init__(
        self,
        depth: int,
        n_features: int,
        dropout: float = 0,
        binning_activation: Callable = entmax15,
        feature_mask_function: Callable = entmax15,
        feature_sparsity: float = 0.8,
        learnable_sparsity: bool = True,
    ):
        super().__init__()
        self.depth = depth
        self.n_features = n_features
        self._dropout = dropout

        for d in range(self.depth):
            for n in range(max(2 ** (d), 1)):
                self.add_module(
                    f"decision_stump_{d}_{n}",
                    NeuralDecisionStump(
                        self.n_features + (2 ** (d) if d > 0 else 0),
                        binning_activation,
                        feature_mask_function,
                        feature_sparsity,
                        learnable_sparsity,
                    ),
                )
        self.dropout = nn.Dropout(self._dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tree_input = x
        feature_masks = []
        layer_nodes = None
        for d in range(self.depth):
            layer_nodes_list = []
            layer_feature_masks = []
            for n in range(max(2 ** (d), 1)):
                leaf_nodes, feature_mask = self._modules[f"decision_stump_{d}_{n}"](tree_input) # type: ignore
                layer_nodes_list.append(leaf_nodes)
                layer_feature_masks.append(feature_mask)
            layer_nodes = torch.cat(layer_nodes_list, dim=1)
            tree_input = torch.cat([x, layer_nodes], dim=1)
            feature_masks.append(layer_feature_masks)

        return self.dropout(layer_nodes), feature_masks # type: ignore


class _GateHead(nn.Module):
    """
    Custom Prediction Head for GATE.
    Aggregates outputs from multiple trees using learnable weights (eta).
    """
    def __init__(self, input_dim: int, output_dim: int, num_trees: int, share_head_weights: bool = True):
        super().__init__()
        self.num_trees = num_trees
        self.output_dim = output_dim
        self.share_head_weights = share_head_weights

        # Decision Tree Heads
        if share_head_weights:
            self.head = nn.Linear(input_dim, output_dim)
        else:
            self.head = nn.ModuleList(
                [nn.Linear(input_dim, output_dim) for _ in range(num_trees)]
            )

        # Learnable mixing weights (eta) for the trees
        self.eta = nn.Parameter(torch.rand(num_trees, requires_grad=True))

        # Global Bias (T0) - initialized to 0, but often updated via data-aware init
        self.T0 = nn.Parameter(torch.zeros(output_dim), requires_grad=True)

    def forward(self, backbone_features: torch.Tensor) -> torch.Tensor:
        # backbone_features shape: (Batch, Output_Dim_Tree, Num_Trees) if using attention?
        # Actually GATE backbone returns: (Batch, Output_Dim_Tree, Num_Trees)

        # 1. Apply Linear Head to Tree Outputs
        if self.share_head_weights:
            # Transpose to (Batch, Num_Trees, Feature_Dim) to apply the same linear layer
            # y_hat: (Batch, Num_Trees, Output_Dim)
            y_hat = self.head(backbone_features.transpose(2, 1))
        else:
            # Apply separate linear layers
            y_hat = torch.cat(
                [h(backbone_features[:, :, i]).unsqueeze(1) for i, h in enumerate(self.head)], # type: ignore
                dim=1,
            )

        # 2. Weighted Sum using Eta
        # eta reshape: (1, Num_Trees, 1)
        y_hat = y_hat * self.eta.reshape(1, -1, 1)

        # Sum across trees -> (Batch, Output_Dim)
        y_hat = y_hat.sum(dim=1)

        # 3. Add Global Bias
        y_hat = y_hat + self.T0
        return y_hat
