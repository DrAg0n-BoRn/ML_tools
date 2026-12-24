import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, ClassVar, Optional, Literal, cast
from collections.abc import Callable

from ..schema import FeatureSchema
from .._core import get_logger
from ..keys._keys import SchemaKeys

from ._base_save_load import _ArchitectureBuilder
from ._embedding_layers import _categorical_codes, Embedding1dLayer
from ._activations import (
    entmax15,
    entmoid15,
    sparsemax,
    sparsemoid,
)
from ._node_layers import DenseODSTBlock, ODST


_LOGGER = get_logger("Dragon NODE")


__all__ = [
    "DragonNodeModel",
]

# SOURCE CODE: Adapted and modified from:
# https://github.com/manujosephv/pytorch_tabular/blob/main/LICENSE
# https://github.com/Qwicen/node/blob/master/LICENSE.md
# https://github.com/jrzaurin/pytorch-widedeep?tab=readme-ov-file#license
# https://github.com/rixwew/pytorch-fm/blob/master/LICENSE
# https://arxiv.org/abs/1705.08741v2


class DragonNodeModel(_ArchitectureBuilder):
    """
    Native implementation of Neural Oblivious Decision Ensembles (NODE).
    
    The 'Dense' architecture concatenates the outputs of previous layers to the 
    features of subsequent layers, allowing for deep feature interaction learning.
    """
    ACTIVATION_MAP: ClassVar[dict[str, Callable[..., torch.Tensor]]] = {
        "entmax": entmax15,
        "sparsemax": sparsemax,
        "softmax": F.softmax,
    }
    
    BINARY_ACTIVATION_MAP: ClassVar[dict[str, Callable[..., torch.Tensor]]] = {
        "entmoid": entmoid15,
        "sparsemoid": sparsemoid,
        "sigmoid": torch.sigmoid,
    }

    def __init__(self, *,
                 schema: FeatureSchema,
                 out_targets: int,
                 embedding_dim: int = 24,
                 num_trees: int = 256,
                 num_layers: int = 1,
                 tree_depth: int = 4,
                 additional_tree_output_dim: int = 3,
                 max_features: Optional[int] = None,
                 input_dropout: float = 0.0,
                 embedding_dropout: float = 0.0,
                 choice_function: Literal['entmax', 'sparsemax', 'softmax'] = 'entmax',
                 bin_function: Literal['entmoid', 'sparsemoid', 'sigmoid'] = 'entmoid',
                 batch_norm_continuous: bool = False):
        """
        Args:
            schema (FeatureSchema): 
                Continuous and categorical features only. Precomputed embeddings raise ValueError.
            out_targets (int): 
                Number of output targets.
            embedding_dim (int, optional): 
                Embedding dimension for categorical features.
                Suggested: 16 to 64.
            num_trees (int, optional): 
                Number of Oblivious Decision Trees per layer. NODE relies on a large number 
                of trees (wider layers) compared to standard forests.
                Suggested: 256 to 2048.
            num_layers (int, optional): 
                Number of DenseODST layers. Since layers are densely connected, deeper 
                networks increase memory usage significantly.
                Suggested: 1 to 3.
            tree_depth (int, optional): 
                Depth of the oblivious trees. Oblivious trees are symmetric, so 
                parameters scale with 2^depth.
                Suggested: 4 to 8.
            additional_tree_output_dim (int, optional): 
                Extra output channels per tree. These are used for internal representation 
                in deeper layers but discarded for the final prediction.
                Suggested: 1 to 5.
            max_features (int, optional): 
                Maximum width of each tree layer input, including all continuous
                features and categorical embeddings. Must be at least this initial
                width. Any remaining capacity keeps the most recent tree outputs.
                If None, keeps all features.
            input_dropout (float, optional): 
                Dropout applied to the input of the Dense Block.
                Suggested: 0.0 to 0.2.
            embedding_dropout (float, optional): 
                Dropout applied specifically to embeddings.
                Suggested: 0.0 to 0.2.
            choice_function (str, optional): 
                Activation for feature selection. 'entmax' allows sparse feature selection.
                Options: 'entmax', 'sparsemax', 'softmax'. 
            bin_function (str, optional): 
                Activation for the soft binning steps.
                Options: 'entmoid', 'sparsemoid', 'sigmoid'.
            batch_norm_continuous (bool, optional): 
                If True, applies Batch Normalization to continuous features.

        Example:
            model = DragonNodeModel(schema=schema, out_targets=1)
            model.data_aware_initialization(dataset.train_dataset)
            predictions = model(features)

        Loading initialized weights also supplies the tree thresholds.
        """
        super().__init__()
        self._reject_embedding_features(schema)
        self.schema = schema
        self.out_targets = out_targets
        
        # -- Configuration for saving --
        self.model_hparams = {
            'embedding_dim': embedding_dim,
            'num_trees': num_trees,
            'num_layers': num_layers,
            'tree_depth': tree_depth,
            'additional_tree_output_dim': additional_tree_output_dim,
            'max_features': max_features,
            'input_dropout': input_dropout,
            'embedding_dropout': embedding_dropout,
            'choice_function': choice_function,
            'bin_function': bin_function,
            'batch_norm_continuous': batch_norm_continuous
        }

        # -- 1. Setup Embeddings --
        categorical = schema._ordered_categorical_map()
        self.categorical_indices = list(categorical)
        self.cardinalities = list(categorical.values())
        self.numerical_indices = [i for i in range(len(schema.feature_names)) if i not in categorical]
        
        embedding_dims = [(c, embedding_dim) for c in self.cardinalities]
        n_continuous = len(self.numerical_indices)
        
        self.embedding_layer = Embedding1dLayer(
            continuous_dim=n_continuous,
            categorical_embedding_dims=embedding_dims,
            embedding_dropout=embedding_dropout,
            batch_norm_continuous_input=batch_norm_continuous,
        )
        
        total_embedded_dim = n_continuous + sum(d for _, d in embedding_dims)
        if max_features is not None:
            if isinstance(max_features, bool) or not isinstance(max_features, int):
                message = "max_features must be an integer or None."
                _LOGGER.error(message)
                raise TypeError(message)
            if max_features < total_embedded_dim:
                message = (f"max_features must be at least {total_embedded_dim} to retain the "
                           "continuous features and categorical embeddings.")
                _LOGGER.error(message)
                raise ValueError(message)
        
        # -- 2. Backbone (Dense ODST) --
        # The tree output dim includes the target dim + auxiliary dims for deep learning
        self.tree_dim = out_targets + additional_tree_output_dim
        
        self.backbone = DenseODSTBlock(
            input_dim=total_embedded_dim,
            num_trees=num_trees,
            num_layers=num_layers,
            tree_output_dim=self.tree_dim,
            max_features=max_features,
            input_dropout=input_dropout,
            flatten_output=False, # We want (Batch, Num_Layers * Num_Trees, Tree_Dim)
            depth=tree_depth,
            # Activations
            choice_function=self.ACTIVATION_MAP[choice_function],
            bin_function=self.BINARY_ACTIVATION_MAP[bin_function],
            # Init strategies (defaults)
            initialize_response_=nn.init.normal_,
            initialize_selection_logits_=nn.init.uniform_,
        )
        
        self.register_load_state_dict_post_hook(self._reset_threshold_check)

    def _reset_threshold_check(self, module: nn.Module, incompatible_keys) -> None:
        """Check the newly loaded thresholds on the next forward pass."""
        self._thresholds_checked = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "_thresholds_checked", False):
            for module in self.backbone:
                layer = cast(ODST, module)
                if not torch.isfinite(layer.feature_thresholds).all() or not torch.isfinite(layer.log_temperatures).all():
                    message = "Initialize NODE with data_aware_initialization(train_dataset) or load initialized weights before prediction."
                    _LOGGER.error(message)
                    raise RuntimeError(message)
            self._thresholds_checked = True

        # Split inputs
        x_cont = x[:, self.numerical_indices].float()
        x_cat = _categorical_codes(x, self.categorical_indices, self.cardinalities, self.schema.feature_names)
        
        x = self.embedding_layer(x_cont, x_cat)
        x = self.backbone(x)
        
        return x[..., :self.out_targets].mean(dim=-2)

    def data_aware_initialization(self, train_dataset, num_samples: int = 2000, verbose: int = 2):
        """
        Performs data-aware initialization for the ODST trees using a dataset.
        Crucial for NODE convergence.
        """
        # 1. Prepare Data
        if verbose >= 3:
            _LOGGER.info(f"Performing NODE data-aware initialization on up to {num_samples} samples...")
        device = next(self.parameters()).device
            
        # 2. Extract Features
        # Fast path: If the dataset exposes the full feature tensor (like _PytorchDataset)
        if hasattr(train_dataset, "features") and isinstance(train_dataset.features, torch.Tensor):
             # Slice directly
             limit = min(len(train_dataset.features), num_samples)
             x_input = train_dataset.features[:limit]
        else:
            # Slow path: Iterate and stack (Generic Dataset)
            indices = range(min(len(train_dataset), num_samples))
            x_accum = []
            for i in indices:
                # Expecting (features, targets) tuple from standard datasets
                sample = train_dataset[i]
                if isinstance(sample, (tuple, list)):
                    x_accum.append(sample[0])
                elif isinstance(sample, dict) and 'features' in sample:
                    x_accum.append(sample['features'])
                elif isinstance(sample, dict) and 'x' in sample:
                    x_accum.append(sample['x'])
                else:
                    # Fallback: assume the sample itself is the feature
                    x_accum.append(sample)
            
            if not x_accum:
                if verbose >= 1:
                    _LOGGER.warning("Dataset empty or format unrecognized. Skipping NODE initialization.")
                return
                
            x_input = torch.stack(x_accum)
            
        x_input = x_input.to(device).float()
        
        # 3. Process features (Split -> Embed)
        x_cont = x_input[:, self.numerical_indices].float()
        x_cat = _categorical_codes(x_input, self.categorical_indices, self.cardinalities, self.schema.feature_names)
        
        with torch.no_grad():
            x_embedded = self.embedding_layer(x_cont, x_cat)
            
            # 4. Initialize Backbone
            if hasattr(self.backbone, 'initialize'):
                self.backbone.initialize(x_embedded)
                if verbose >= 2:
                    _LOGGER.info("NODE data-aware initialization complete. Ready to train.")
            else:
                if verbose >= 1:
                    _LOGGER.warning("NODE Backbone does not have an 'initialize' method. Skipping initialization.")
            
    def get_architecture_config(self) -> dict[str, Any]:
        """Returns the full configuration of the model."""        
        config = {
            SchemaKeys.SCHEMA_DICT: self.schema.to_dict(),
            'out_targets': self.out_targets,
            **self.model_hparams
        }
        return config

    def _get_non_decaying_parameters(self) -> set[str]:
        """
        Excludes NODE's oblivious tree routing and threshold parameters from weight decay.
        """
        return {
            "response",                 # Leaf responses
            "feature_selection_logits", # Routing probabilities
            "feature_thresholds",       # Tree boundaries
            "log_temperatures"          # Softmax temperatures
        }
        
    def extra_repr(self) -> str:
        """Provides high-level architecture details for print() and PyTorch inspection."""
        s = (
            f"out_targets={self.out_targets}, "
            f"embedding_dim={self.model_hparams['embedding_dim']}, "
            f"num_layers={self.model_hparams['num_layers']}, "
            f"num_trees_per_layer={self.model_hparams['num_trees']}, "
            f"tree_depth={self.model_hparams['tree_depth']}, "
            f"tree_output_dim={self.tree_dim}, "
            f"choice_function='{self.model_hparams['choice_function']}', "
            f"bin_function='{self.model_hparams['bin_function']}'"
        )
        if self.model_hparams['max_features'] is not None:
            s += f", max_features={self.model_hparams['max_features']}"
            
        return s

    def _get_finetune_components(self) -> dict[str, nn.Module]:
        """Maps NODE layers for the DragonFinetuner."""
        return {
            "embeddings": self.embedding_layer,
            "backbone": self.backbone,
        }
