from collections.abc import Sized
from numbers import Integral, Real
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, Subset

from ..schema import FeatureSchema

from .._core import get_logger
from ..keys._keys import SchemaKeys

from ._base_save_load import _ArchitectureBuilder
from ._embedding_layers import _categorical_codes


_LOGGER = get_logger("Dragon TabularTransformer")


__all__ = [
    "DragonTabularTransformer"
]


def _numerical_indices(schema: FeatureSchema) -> list[int]:
    categorical = schema.categorical_index_map or {}
    dense_embeddings = set(schema.embedding_feature_names or ())
    return [i for i, name in enumerate(schema.feature_names)
            if i not in categorical and name not in dense_embeddings]


# Based on FT-Transformer architecture from "Tabular Transformers for Classification and Regression" (2021)
# Changed CLS token approach to average pooling, which is more stable for tabular data and allows the model to learn from all features equally.
class DragonTabularTransformer(_ArchitectureBuilder):
    """
    A Transformer-based model for tabular data tasks.
    
    This model uses a Feature Tokenizer to convert all input features into a
    sequence of embeddings, processes the sequence with a standard Transformer 
    Encoder, and applies average pooling over the sequence for the final prediction.
    """
    def __init__(self, *,
                 schema: FeatureSchema,
                 out_targets: int,
                 embedding_dim: int = 256,
                 num_heads: int = 8,
                 num_layers: int = 6,
                 dropout: float = 0.2,
                 numerical_bin_edges: dict[str, list[float]] | None = None):
        """
        Args:
            schema (FeatureSchema): 
                The definitive FeatureSchema object.
            out_targets (int): 
                Number of output targets.
            embedding_dim (int): 
                The dimension for all feature embeddings. Must be divisible by num_heads. Common values: (64, 128, 192, 256, etc.)
            num_heads (int): 
                The number of heads in the multi-head attention mechanism. Common values: (4, 8, 16)
            num_layers (int): 
                The number of sub-encoder-layers in the transformer encoder. Common values: (4, 8, 12)
            dropout (float): 
                The dropout value.
            numerical_bin_edges (dict[str, list[float]] | None):
                Optional precomputed boundaries for restoring or reusing a fitted
                tokenizer. A new model starts with Fourier features by default.
                Call data_aware_initialization() to fit piecewise-linear embeddings.

        Example:
            model = DragonTabularTransformer(schema=schema, out_targets=1)
            model.data_aware_initialization(dataset.train_dataset)
            optimizer = torch.optim.AdamW(model.parameters())
                
        ## Note:
        
        **Embedding Dimension:** "Width" of the model. It's the N-dimension vector that will be used to represent each one of the features.
            - Each continuous feature gets its own learnable N-dimension vector.
            - Each categorical feature gets an embedding table that maps every category (e.g., "color=red", "color=blue") to a unique N-dimension vector.
            
        **Attention Heads:** Controls the "Multi-Head Attention" mechanism. Instead of looking at all the feature interactions at once, the model splits its attention into N parallel heads.
            - Embedding Dimensions get divided by the number of Attention Heads, resulting in the dimensions assigned per head.

        **Number of Layers:** "Depth" of the model. Number of identical `TransformerEncoderLayer` blocks that are stacked on top of each other.
            - Layer 1: The attention heads find simple, direct interactions between the features.
            - Layer 2: Takes the output of Layer 1 and finds interactions between those interactions and so on.
            - Trade-off: More layers are more powerful but are slower to train and more prone to overfitting. If the training loss goes down but the validation loss goes up, you might have too many layers (or need more dropout).
            
        """
        # _ArchitectureBuilder init sets up self.model_hparams
        super().__init__()
        
         # --- Get info from schema ---
        in_features = len(schema.feature_names)
        categorical_index_map = schema.categorical_index_map

         # --- Validation ---
        if categorical_index_map and (max(categorical_index_map.keys()) >= in_features):
            _LOGGER.error(f"A categorical index ({max(categorical_index_map.keys())}) is out of bounds for the provided input features ({in_features}).")
            raise ValueError()
        
        # --- Save configuration ---
        self.schema = schema # <-- Save the whole schema
        self.out_targets = out_targets
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout

        # --- 1. Feature Tokenizer ---
        self.tokenizer = _FeatureTokenizer(
            schema=schema,
            embedding_dim=embedding_dim,
            numerical_bin_edges=numerical_bin_edges
        )
        
        # --- 2. CLS Token ---
        # Removed the learnable [CLS] token approach in favor of average pooling, which is more stable for tabular data and allows the model to learn from all features equally.
        # self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim))
        
        # --- 3. Transformer Encoder ---
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True # Crucial for (batch, seq, feature) input
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers
        )
        
        # --- 4. Prediction Head ---
        # Added a LayerNorm to stabilize the pooled representations
        self.head_norm = nn.LayerNorm(embedding_dim)
        self.output_layer = nn.Linear(embedding_dim, out_targets)

    def data_aware_initialization(self, 
                                  train_dataset: Dataset | torch.Tensor, 
                                  *,
                                  n_bins: int = 16, verbose: int = 2) -> None:
        """
        Fit piecewise-linear numerical embeddings in place, once before training.

        Use this when each numerical feature should learn a different slope across
        intervals of its observed distribution. Quantiles place more boundaries in
        densely populated ranges. The boundaries stay fixed while training learns
        the embedding at each boundary. Inference interpolates between adjacent
        embeddings and extrapolates using the first or last interval. Ties collapse
        to a single boundary. A constant training column gets one learned token.

        Args:
            train_dataset: The preprocessed training split (e.g. dataset.train_dataset)
                or its 2-D feature tensor, in schema.feature_names order and in the
                same units or scaling. Every supplied row is
                used to fit the boundaries, so pass only the training split. Numerical
                values must be finite. Categorical and dense text-embedding columns
                keep their existing encoders. For indexed PyTorch datasets, each
                item can be a feature vector, (features, target), or a dictionary
                containing "features" or "x". Labels are ignored.
            n_bins: Maximum number of quantile intervals per numerical feature.
                Must be a positive integer. Defaults to 16.
            verbose: Log a summary when set to 2 or higher.

        Call after constructing the model and before creating the optimizer or
        trainer: the new embedding parameters replace the Fourier frequencies.
        Architecture and finalized-file saves include the fitted boundaries.
        Loading a fitted model restores them directly. A second initialization
        raises RuntimeError to protect learned weights. For a schema without
        numerical features the call is a no-op. Returns None.
        """
        if not self.tokenizer.numerical_indices:
            if verbose >= 2:
                _LOGGER.info("No numerical features to initialize.")
            return
        if self.tokenizer.uses_piecewise:
            message = "Piecewise-linear embeddings are already initialized for this model."
            _LOGGER.error(message)
            raise RuntimeError(message)

        # Subset changes the row selection but inherits the underlying column order.
        source = train_dataset
        while isinstance(source, Subset):
            source = source.dataset
        feature_names = getattr(source, "feature_names", None)
        if feature_names is not None and tuple(feature_names) != tuple(self.schema.feature_names):
            message = "Training dataset feature names and order must match schema.feature_names."
            _LOGGER.error(message)
            raise ValueError(message)
        features = _training_features(train_dataset)
        edges = self._fit_numerical_bins(features, self.schema, n_bins=n_bins)
        self.tokenizer.set_piecewise_embeddings(self.schema, edges)
        if verbose >= 2:
            _LOGGER.info(f"Initialized piecewise-linear embeddings for {len(edges)} numerical "
                         f"features from {features.shape[0]} training rows.")

    def _fit_numerical_bins(self, train_features: torch.Tensor, schema: FeatureSchema,
                           n_bins: int = 16) -> dict[str, list[float]]:
        """Fit per-feature quantiles in the same units and column order used by forward().

        Pass the training split after its Dragon feature scaling. The tensor must
        have all schema columns. Only numerical columns are read. Repeated quantiles
        collapse to one knot, so a feature may have fewer than n_bins intervals.
        Returns JSON-serializable float32 boundaries for numerical_bin_edges.
        """
        if isinstance(n_bins, bool) or not isinstance(n_bins, Integral):
            message = "n_bins must be a positive integer."
            _LOGGER.error(message)
            raise TypeError(message)
        if n_bins < 1:
            message = "n_bins must be at least 1."
            _LOGGER.error(message)
            raise ValueError(message)
        if (not isinstance(train_features, torch.Tensor) or train_features.is_complex()
                or train_features.layout != torch.strided):
            message = "train_features must be a dense, real-valued torch.Tensor."
            _LOGGER.error(message)
            raise TypeError(message)
        if (train_features.ndim != 2 or train_features.shape[0] == 0
                or train_features.shape[1] != len(schema.feature_names)):
            message = (f"Expected a nonempty training matrix with {len(schema.feature_names)} "
                       f"schema columns, got shape {tuple(train_features.shape)}.")
            _LOGGER.error(message)
            raise ValueError(message)

        quantiles = np.linspace(0.0, 1.0, int(n_bins) + 1)
        edges = {}
        for idx in _numerical_indices(schema):
            name = schema.feature_names[idx]
            if name in edges:
                message = f"Numerical feature {name!r} appears more than once in the schema."
                _LOGGER.error(message)
                raise ValueError(message)
            values = train_features[:, idx].detach().to(device="cpu", dtype=torch.float32).numpy()
            if not np.isfinite(values).all():
                message = f"Numerical feature {name!r} contains non-finite training values."
                _LOGGER.error(message)
                raise ValueError(message)
            # Interpolate in double precision, then deduplicate at the tokenizer's input precision.
            knots = np.quantile(values.astype(np.float64), quantiles).astype(np.float32)
            edges[name] = np.unique(knots).tolist()
        return edges
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass of the model. 
        
        Uses average pooling over the sequence dimension instead of a [CLS] token, which allows the model to learn from all features equally and is more stable for tabular data.
        """
        # 1. Get feature tokens from the tokenizer
        # -> tokens shape: (batch_size, num_features, embedding_dim)
        tokens = self.tokenizer(x)
        
        # 2. Pass the full sequence through the Transformer Encoder
        # -> transformer_out shape: (batch_size, num_features, embedding_dim)
        transformer_out = self.transformer_encoder(tokens)
        
        # 3. Apply average pooling across the sequence dimension
        # -> pooled_output shape: (batch_size, embedding_dim)
        pooled_output = transformer_out.mean(dim=1)
        
        # 4. Normalize and pass through the prediction head
        # -> logits shape: (batch_size, out_targets)
        pooled_output = self.head_norm(pooled_output)
        logits = self.output_layer(pooled_output)
        
        return logits
    
    def get_architecture_config(self) -> dict[str, Any]:
        """Returns the full configuration of the model."""
        config = {
            SchemaKeys.SCHEMA_DICT: self.schema.to_dict(),
            'out_targets': self.out_targets,
            'embedding_dim': self.embedding_dim,
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'dropout': self.dropout
        }
        if self.tokenizer.uses_piecewise:
            piecewise = self.tokenizer.piecewise
            config['numerical_bin_edges'] = piecewise.get_bin_edges() if piecewise is not None else {}
        return config
        
    def extra_repr(self) -> str:
        """Provides high-level architecture details for print() and PyTorch inspection."""
        pipeline = (
            f"Tokenizer(features={len(self.schema.feature_names)}, dim={self.embedding_dim}) -> "
            f"TransformerEncoder(layers={self.num_layers}, heads={self.num_heads}) -> "
            f"[MeanPool] -> PredictionHead(outputs={self.out_targets})"
        )
        return (
            f"out_targets={self.out_targets}, "
            f"embedding_dim={self.embedding_dim}, "
            f"num_heads={self.num_heads}, "
            f"num_layers={self.num_layers}, "
            f"dropout={self.dropout}\n"
            f"Pipeline: {pipeline}"
        )
    
    def _get_finetune_components(self) -> dict[str, nn.Module]:
        """Maps Transformer layers for the DragonFinetuner."""
        return {
            "tokenizer": self.tokenizer,
            "encoder": self.transformer_encoder,
            "head": nn.ModuleList([self.head_norm, self.output_layer])
        }


def _training_features(dataset: Dataset | torch.Tensor) -> torch.Tensor:
    if isinstance(dataset, torch.Tensor):
        return dataset

    if not isinstance(dataset, Sized) or not hasattr(dataset, "__getitem__"):
        message = "Expected a training split or feature tensor, e.g. dataset.train_dataset."
        _LOGGER.error(message)
        raise TypeError(message)

    # Only Dragon's concrete split guarantees its tensor matches the indexed rows.
    # Keep datasetmaster's optional dependencies out of the generic PyTorch path.
    if type(dataset).__module__.startswith("dragon.datasetmaster."):
        from ..datasetmaster._base_datasetmaster import _PytorchDataset

        if type(dataset) is _PytorchDataset:
            return dataset.features

    count = len(dataset)
    if count == 0:
        message = "Cannot fit numerical embeddings on an empty training split."
        _LOGGER.error(message)
        raise ValueError(message)
    rows = []
    for i in range(count):
        sample = dataset[i]
        if isinstance(sample, dict):
            sample = sample.get("features", sample.get("x"))
        elif isinstance(sample, (tuple, list)) and sample and not isinstance(sample[0], Real):
            sample = sample[0]
        try:
            row = torch.as_tensor(sample).detach().cpu()
        except (TypeError, ValueError, RuntimeError) as exc:
            message = f"Could not read a numerical feature vector from training sample {i}."
            _LOGGER.error(message)
            raise ValueError(message) from exc
        if row.ndim != 1 or (rows and row.shape != rows[0].shape):
            message = f"Expected equally sized 1-D feature vectors, got {tuple(row.shape)} at sample {i}."
            _LOGGER.error(message)
            raise ValueError(message)
        rows.append(row)
    return torch.stack(rows)


class _FeatureTokenizer(nn.Module):
    """
    Transforms raw numerical and categorical features from any column order 
    into a sequence of embeddings. Numerical columns use Fourier features or
    fitted piecewise-linear embeddings. Dense NLP embeddings use a linear projection.
    """
    def __init__(self,
                 schema: FeatureSchema,
                 embedding_dim: int,
                 numerical_sigma: float = 0.1,
                 numerical_bin_edges: dict[str, list[float]] | None = None):
        super().__init__()

        self.uses_piecewise = False

        categorical_map = schema.categorical_index_map
        
        if categorical_map:
            self.categorical_indices = list(categorical_map.keys())
            self.feature_names = schema.feature_names
            cardinalities = list(categorical_map.values())
        else:
            self.categorical_indices = []
            cardinalities = []
            
        self.nlp_indices = []
        if getattr(schema, 'embedding_feature_names', None):
            if schema.embedding_feature_names is not None:
                self.nlp_indices = [schema.feature_names.index(name) for name in schema.embedding_feature_names]
        
        self.numerical_indices = _numerical_indices(schema)
        
        self.embedding_dim = embedding_dim
        
        # Register this slot in the same order for fresh and reconstructed optimizers.
        self.add_module("piecewise", None)
        if numerical_bin_edges is not None:
            self.set_piecewise_embeddings(schema, numerical_bin_edges)
        elif self.numerical_indices:
            self.numerical_frequencies = nn.Parameter(
                torch.randn(len(self.numerical_indices), (embedding_dim + 1) // 2) * numerical_sigma
            )
        
        self.categorical_embeddings = nn.ModuleList(
            [nn.Embedding(num_embeddings=c, embedding_dim=embedding_dim) for c in cardinalities]
        )
        
        if self.nlp_indices:
            self.nlp_proj = nn.Linear(len(self.nlp_indices), embedding_dim)

        self.layer_norm = nn.LayerNorm(embedding_dim)

    def set_piecewise_embeddings(self, schema: FeatureSchema, bin_edges: dict[str, list[float]]) -> None:
        names = [schema.feature_names[i] for i in self.numerical_indices]
        if not isinstance(bin_edges, dict):
            message = "numerical_bin_edges must be a dictionary keyed by numerical feature name."
            _LOGGER.error(message)
            raise TypeError(message)
        if set(bin_edges) != set(names) or len(names) != len(bin_edges):
            message = f"numerical_bin_edges must contain exactly one entry for each numerical feature: {names}."
            _LOGGER.error(message)
            raise ValueError(message)
        if names:
            piecewise = _PiecewiseLinearEmbedding(names, bin_edges, self.embedding_dim)
            frequencies = getattr(self, "numerical_frequencies", None)
            if frequencies is not None:
                piecewise.to(frequencies)
                piecewise.requires_grad_(frequencies.requires_grad)
                del self.numerical_frequencies
            self.piecewise = piecewise.train(self.training)
        self.uses_piecewise = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens_list = []

        if self.numerical_indices:
            x_numerical = x[:, self.numerical_indices].float()
            if self.piecewise is None:
                v = x_numerical.unsqueeze(-1) * self.numerical_frequencies
                # An odd token width uses one unpaired sine channel.
                numerical_tokens = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)[..., :self.embedding_dim]
            else:
                numerical_tokens = self.piecewise(x_numerical)
            tokens_list.append(numerical_tokens)
        
        if self.categorical_indices:
            cardinalities: list[int] = [layer.num_embeddings for layer in self.categorical_embeddings] # type: ignore
            x_categorical = _categorical_codes(x, self.categorical_indices, cardinalities, getattr(self, "feature_names", ()))
            categorical_tokens = []
            for i, embed_layer in enumerate(self.categorical_embeddings):
                token = embed_layer(x_categorical[:, i]).unsqueeze(1)
                categorical_tokens.append(token)
            
            all_categorical_tokens = torch.cat(categorical_tokens, dim=1)
            tokens_list.append(all_categorical_tokens)
            
        if self.nlp_indices:
            x_nlp = x[:, self.nlp_indices].to(self.nlp_proj.weight.dtype)
            nlp_token = self.nlp_proj(x_nlp).unsqueeze(1)
            tokens_list.append(nlp_token)
        
        all_tokens = torch.cat(tokens_list, dim=1)
        all_tokens = self.layer_norm(all_tokens)
        
        return all_tokens
    
    def _get_non_decaying_parameters(self) -> set[str]:
        """
        Excludes Gaussian Fourier Feature frequencies from weight decay.
        """
        return set() if self.uses_piecewise else {"numerical_frequencies"}


class _PiecewiseLinearEmbedding(nn.Module):
    """Interpolate learned knot vectors, equivalent to an affine projection of the
    cumulative piecewise-linear encoding of Gorishniy et al. (NeurIPS 2022).
    """
    _edge_bits: torch.Tensor
    _offsets: torch.Tensor

    def __init__(self, names: list[str], bin_edges: dict[str, list[float]], embedding_dim: int):
        super().__init__()
        self.feature_names = tuple(names)
        feature_edges = []
        offsets = [0]
        for name in names:
            values = bin_edges[name]
            if (not isinstance(values, (list, tuple)) or not values
                    or any(isinstance(value, bool) or not isinstance(value, Real) for value in values)):
                message = f"Bin edges for {name!r} must be a nonempty sequence of real numbers."
                _LOGGER.error(message)
                raise ValueError(message)
            try:
                knots = torch.tensor(values, dtype=torch.float32)
            except OverflowError as exc:
                message = f"Bin edges for {name!r} must be representable in float32."
                _LOGGER.error(message)
                raise ValueError(message) from exc
            if not torch.isfinite(knots).all() or not (knots[1:] > knots[:-1]).all():
                message = f"Bin edges for {name!r} must be finite and strictly increasing in float32."
                _LOGGER.error(message)
                raise ValueError(message)
            feature_edges.append(knots)
            offsets.append(offsets[-1] + len(knots))

        padded = nn.utils.rnn.pad_sequence(feature_edges, batch_first=True, padding_value=float("inf"))
        # Keep exact float32 breakpoints even when model.half() casts the learned weights.
        self.register_buffer("_edge_bits", padded.view(torch.int32))
        self.register_buffer("_offsets", torch.tensor(offsets, dtype=torch.long))
        self.knot_embeddings = nn.Parameter(torch.empty(offsets[-1], embedding_dim))
        nn.init.normal_(self.knot_embeddings, std=embedding_dim ** -0.5)

    def get_bin_edges(self) -> dict[str, list[float]]:
        edges = self._edge_bits.view(torch.float32).cpu()
        counts = self._offsets.diff().tolist()
        return {name: row[:count].tolist() for name, row, count in zip(self.feature_names, edges, counts)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        edges = self._edge_bits.view(torch.float32)
        values = x.T.contiguous()
        last = self._offsets.diff().unsqueeze(1) - 1
        interval = torch.searchsorted(edges, values, right=True) - 1
        left = torch.minimum(interval.clamp_min(0), (last - 1).clamp_min(0))
        right = torch.minimum(left + 1, last)
        lower = edges.gather(1, left)
        upper = edges.gather(1, right)
        constant = last == 0
        # Halve coordinates before a subtraction that would overflow float32.
        rescale = torch.isinf(upper - lower) | torch.isinf(values - lower)
        scale = torch.where(rescale, 0.5, 1.0)
        lower = lower * scale
        width = (upper * scale - lower).masked_fill(constant, 1.0)
        fraction = ((values * scale - lower) / width).masked_fill(constant, 0.0)

        starts = self._offsets[:-1].unsqueeze(1)
        lower_token = self.knot_embeddings[(starts + left).T]
        upper_token = self.knot_embeddings[(starts + right).T]
        # A tail fraction can exceed the half-precision range even when the result fits.
        calc_dtype = torch.promote_types(lower_token.dtype, torch.float32)
        weight = fraction.T.unsqueeze(-1).to(calc_dtype)
        result = torch.lerp(lower_token.to(calc_dtype), upper_token.to(calc_dtype), weight)
        return result.to(lower_token.dtype)
