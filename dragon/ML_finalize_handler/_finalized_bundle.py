"""Shared construction, validation and reconstruction of inference bundles."""
from collections import OrderedDict
from copy import deepcopy
from hashlib import sha256
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from numbers import Real
from pathlib import Path
from typing import Any, Optional
import json
import math
import numpy as np
import torch
from torch import nn

from .._core import get_logger
from ..schema import FeatureSchema
from ..scaler import DragonScaler
from ..keys._keys import PyTorchCheckpointKeys as K, MLTaskKeys as T, ScalerKeys, SchemaKeys


_LOGGER = get_logger("Finalized Bundle")


ARTIFACT_TYPE = "DragonFinalizedFile"
FORMAT_VERSION = 2
TABULAR_TASKS = (T.REGRESSION, T.MULTITARGET_REGRESSION, T.BINARY_CLASSIFICATION,
                 T.MULTICLASS_CLASSIFICATION, T.MULTILABEL_BINARY_CLASSIFICATION)
VISION_TASKS = (T.BINARY_IMAGE_CLASSIFICATION, T.MULTICLASS_IMAGE_CLASSIFICATION,
                T.BINARY_SEGMENTATION, T.MULTICLASS_SEGMENTATION, T.OBJECT_DETECTION)
DIFFUSION_TASKS = (T.AUTOENCODER, T.DIFFUSION)
SUPPORTED_TASKS = (*TABULAR_TASKS, *T.ALL_SEQUENCE_TASKS, *VISION_TASKS, *DIFFUSION_TASKS)
_AUTOENCODERS = ("DragonAutoencoder", "DragonAutoencoderV2")
_GUIDED_DITS = ("DragonDiTGuided", "DragonDiTGuidedV2")
_DITS = ("DragonDiT", "DragonDiTV2", *_GUIDED_DITS)
_TRANSFORMER_MODELS = ("DragonDINOClassifier", "DragonTextClassifier")
_MODEL_REGISTRY: dict[str, type[nn.Module]] = {}
_MISSING = object()
_MODEL_MODULES = ("models", "models_nlp", "models_sequence", "models_vision", "models_diffusion") # exclude models_transformers, which requires extra dependencies


def _require(condition: bool, message: str) -> None:
    if not condition:
        _LOGGER.error(message)
        raise ValueError(message)


def _dictionary(value: object, message: str) -> dict[str, Any]:
    """Validate string-keyed configuration data before accessing its fields."""
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        _LOGGER.error(message)
        raise ValueError(message)
    return value


def _dataset_attribute(dataset: Any, name: str, default: Any = None) -> Any:
    """Read metadata through dataset wrappers, preserving explicit None values."""
    seen = set()
    while dataset is not None and id(dataset) not in seen:
        seen.add(id(dataset))
        value = getattr(dataset, name, _MISSING)
        if value is not _MISSING:
            return value
        dataset = getattr(dataset, "dataset", None)
    return default


def _portable(value: Any) -> Any:
    """Copy metadata into tensors and simple values supported by weights-only loading."""
    if value is None or type(value) in (str, bool, int, float):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, np.generic):
        return _portable(value.item())
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, dict):
        _require(all(type(k) in (str, int) for k in value), "Metadata dictionary keys must be strings or integers.")
        # PyTorch uses this attribute for module-specific state migrations.
        metadata = getattr(value, "_metadata", _MISSING)
        result: dict[str | int, Any] = (
            OrderedDict() if isinstance(value, OrderedDict) or metadata is not _MISSING else {}
        )
        result.update({k: _portable(v) for k, v in value.items()})
        if metadata is not _MISSING:
            setattr(result, "_metadata", _portable(metadata))
        return result
    if isinstance(value, (list, tuple)):
        items = [_portable(v) for v in value]
        return tuple(items) if isinstance(value, tuple) else items
    message = f"Cannot serialize metadata of type '{type(value).__name__}'. Use configuration values instead of Python objects or callables."
    _LOGGER.error(message)
    raise TypeError(message)


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, (torch.Tensor, np.ndarray)) or isinstance(right, (torch.Tensor, np.ndarray)):
        try:
            return torch.equal(torch.as_tensor(left), torch.as_tensor(right))
        except (TypeError, ValueError):
            return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


def _resolve_metadata(name: str, supplied: Any, *sources: tuple[str, Any]) -> Any:
    """Collect omitted metadata and reject disagreements between known sources."""
    resolved = supplied
    origin = "the finalization configuration"
    for source_name, value in sources:
        if value is None:
            continue
        if resolved is None:
            resolved, origin = value, source_name
        else:
            _require(_same(resolved, value), f"'{name}' differs between {origin} and {source_name}.")
    return resolved


def _builtin_models(model_name: Optional[str] = None) -> dict[str, type[nn.Module]]:
    """Resolve only the package's explicit model exports; do not import file-supplied paths."""
    result: dict[str, type[nn.Module]] = {}
    modules = [import_module(f"..{name}", package=__package__)
               for name in _MODEL_MODULES]
    if model_name in _TRANSFORMER_MODELS:
        try:
            modules.append(import_module("..models_transformers", package=__package__))
        except ImportError as exc:
            message = (f"Could not load '{model_name}' from dragon.models_transformers. "
                       "Its dependencies are provided by dragon-ml-toolbox[ML,transformers].")
            _LOGGER.error(message)
            raise ImportError(message) from exc
    for module in modules:
        for name in module.__all__:
            cls = getattr(module, name)
            if isinstance(cls, type) and issubclass(cls, nn.Module):
                result[name] = cls
    return result


def register_model(name: str, model_class: type[nn.Module], overwrite: bool = False) -> None:
    """
    Registers a custom model for automatic reconstruction from configuration.

    Args:
        name (str): Stable identifier stored in finalized files.
        model_class (type[nn.Module]): Class accepting its saved architecture configuration.
        overwrite (bool): Whether to replace a previously registered custom identifier.
    """
    _require(isinstance(name, str) and bool(name.strip()), "The model registration name must be a non-empty string.")
    _require(isinstance(model_class, type) and issubclass(model_class, nn.Module), "model_class must be a torch.nn.Module subclass.")
    _require(name not in _TRANSFORMER_MODELS and name not in _builtin_models(),
             f"'{name}' is reserved for a built-in model.")
    _require(overwrite or name not in _MODEL_REGISTRY or _MODEL_REGISTRY[name] is model_class,
             f"Model '{name}' is already registered. Use overwrite=True to replace it.")
    _MODEL_REGISTRY[name] = model_class


def _architecture(model: nn.Module) -> dict[str, Any]:
    from torchvision.ops.misc import FrozenBatchNorm2d

    model_type = type(model)
    lookup = model_type.__name__ if model_type.__module__.startswith("dragon.models_transformers.") else None
    registry = {**_builtin_models(lookup), **_MODEL_REGISTRY}
    name = next((key for key, cls in registry.items() if model_type is cls),
                f"{model_type.__module__}.{model_type.__qualname__}")
    get_config = getattr(model, "get_architecture_config", None)
    config = get_config() if callable(get_config) else None
    if config is not None:
        config = _dictionary(config, "get_architecture_config() must return a dictionary with string keys.")
    if name not in registry or config is None:
        _LOGGER.warning(f"Model '{name}' requires model= when loading unless its class and architecture configuration are registered.")
    frozen_norms = {path: float(layer.eps) for path, layer in model.named_modules()
                    if isinstance(layer, FrozenBatchNorm2d)}
    return {"model": name, "config": config, "frozen_batch_norm": frozen_norms}


def _autoencoder_fingerprint(architecture: dict[str, Any], state: dict[str, Any]) -> str:
    """Identify a trained autoencoder independently of file paths, device and serialization order."""
    _require(architecture["model"] in _AUTOENCODERS, "Expected a Dragon autoencoder architecture.")
    config = _dictionary(architecture["config"], "The autoencoder requires its architecture configuration.")
    schema = _dictionary(config.get(SchemaKeys.SCHEMA_DICT), "The autoencoder requires its feature schema.")
    # JSON object keys can be strings. Use the same numeric positions as the decoder.
    restored = FeatureSchema.from_dict(schema)
    if restored.categorical_index_map is not None:
        schema = {**schema, SchemaKeys.CATEGORICAL_INDEX_MAP: restored.categorical_index_map}
        config = {**config, SchemaKeys.SCHEMA_DICT: schema}
    description = (architecture["model"], config, restored.categorical_indices)
    digest = sha256(json.dumps(description, sort_keys=True, separators=(",", ":")).encode())
    _require(bool(state) and all(isinstance(key, str) for key in state), "Invalid autoencoder state dictionary.")
    for name in sorted(state):
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor):
            message = f"Expected a tensor for autoencoder state '{name}'."
            _LOGGER.error(message)
            raise ValueError(message)
        digest.update(json.dumps((name, str(tensor.dtype), list(tensor.shape)), separators=(",", ":")).encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _validate_diffusion_dimensions(encoder: Any, diffusion_model: Any) -> None:
    """Check the latent token layout at finalization and before generation."""
    _require(encoder.num_features == diffusion_model.seq_len,
             "The DiT seq_len must match the autoencoder feature count.")
    _require(encoder.embedding_dim == diffusion_model.embed_dim,
             "The DiT embed_dim must match the autoencoder embedding_dim.")


def _validate_model_schema(model: nn.Module, data: dict[str, Any]) -> None:
    """Check feature order and roles before loading weights, even when tensor shapes agree."""
    _require(isinstance(model, nn.Module), "model must be a torch.nn.Module instance.")
    model_schema = getattr(model, "schema", None)
    if isinstance(model_schema, FeatureSchema) and data.get(K.SCHEMA) is not None:
        model_schema._validate_feature_groups()
        _require(model_schema == FeatureSchema.from_dict(data[K.SCHEMA]),
                 "The supplied model's FeatureSchema differs from the FinalizedFile schema.")


def build_model(data: dict[str, Any], model: Optional[nn.Module] = None) -> nn.Module:
    """Reconstruct the architecture, leaving weight loading to the inference core."""
    if model is not None:
        _validate_model_schema(model, data)
        return model
    architecture = _dictionary(data.get(K.MODEL_ARCHITECTURE), "The model architecture must be a dictionary with string keys.")
    name, config = architecture["model"], architecture["config"]
    builtins = _builtin_models(name)
    registry = {**builtins, **_MODEL_REGISTRY}
    _require(isinstance(name, str) and name in registry,
             f"Cannot reconstruct model '{name}'. Register its class or provide model= explicitly.")
    config = _dictionary(config, f"Cannot reconstruct model '{name}' without a configuration with string keys. Provide model= explicitly.")
    cls = registry[name]
    kwargs: dict[str, Any] = deepcopy(config)
    prepare = getattr(cls, "_prepare_config_for_load", None)
    if callable(prepare):
        kwargs = _dictionary(prepare(kwargs), "_prepare_config_for_load() must return a dictionary with string keys.")
    # A finalized artifact already contains the trained weights.
    if name in builtins and cls.__module__.startswith("dragon.models_vision."):
        kwargs["init_with_pretrained"] = False
    restored = cls(**kwargs)
    # Some pretrained detection backbones use FrozenBatchNorm while their
    # untrained constructors use BatchNorm. Restore the saved structure and eps.
    from torchvision.ops.misc import FrozenBatchNorm2d
    for path, eps in architecture["frozen_batch_norm"].items():
        layer = restored.get_submodule(path)
        if isinstance(layer, nn.BatchNorm2d):
            channels = layer.num_features
        elif isinstance(layer, FrozenBatchNorm2d):
            channels = layer.get_buffer("weight").numel()
        else:
            message = f"The saved normalization layer '{path}' does not match the architecture."
            _LOGGER.error(message)
            raise ValueError(message)
        replacement = FrozenBatchNorm2d(channels, eps=eps)
        if not path:
            restored = replacement
        else:
            parent_path, _, child_name = path.rpartition(".")
            parent = restored.get_submodule(parent_path) if parent_path else restored
            parent._modules[child_name] = replacement
    return restored


def _validate_scaler(state: Any, enabled: Any, width: int, name: str,
                     expected_indices: Optional[tuple[int, ...]] = None) -> None:
    """Check scaler state and, for enabled feature scaling, its ordered schema positions."""
    _require(type(enabled) is bool, f"'{name}_scaling_enabled' must explicitly be True or False.")
    if not enabled:
        _require(state is None, f"'{name}' scaling is disabled but scaler state is present.")
        return
    state = _dictionary(state, f"'{name}' scaling is enabled but its scaler state is missing or invalid.")
    mean, std, indices = (state.get(k) for k in (ScalerKeys.MEAN, ScalerKeys.STD, ScalerKeys.INDICES))
    if not isinstance(indices, list) or not indices or not all(type(i) is int for i in indices):
        message = f"The {name} scaler must contain integer column indices."
        _LOGGER.error(message)
        raise ValueError(message)
    if not isinstance(mean, torch.Tensor) or not isinstance(std, torch.Tensor):
        message = f"The {name} scaler mean and standard deviations must be tensors."
        _LOGGER.error(message)
        raise ValueError(message)
    _require(len(indices) == len(set(indices)) and all(0 <= i < width for i in indices),
             f"The {name} scaler indices do not match the saved column layout.")
    if expected_indices is not None:
        _require(tuple(indices) == expected_indices,
                 "Feature scaler indices must match the scalable columns in schema order.")
    for label, tensor in (("mean", mean), ("std", std)):
        _require(tensor.ndim == 1 and tensor.numel() == len(indices),
                 f"The {name} scaler {label} must match its column indices.")
        _require(bool(torch.isfinite(tensor).all()), f"The {name} scaler {label} contains non-finite values.")
    _require(bool((std >= 0).all()), f"The {name} scaler standard deviations cannot be negative.")


def _names(value: Any, label: str) -> None:
    if not isinstance(value, list) or not value or not all(isinstance(n, str) and n for n in value):
        message = f"'{label}' must be a non-empty list of names."
        _LOGGER.error(message)
        raise ValueError(message)
    _require(len(value) == len(set(value)), f"'{label}' contains duplicate names.")


def _requires_targets(task: str, model_name: str) -> bool:
    """Identify tasks that need target names, excluding auxiliary training labels."""
    return task in TABULAR_TASKS or task in T.ALL_SEQUENCE_TASKS or (task == T.DIFFUSION and model_name in _GUIDED_DITS)


def _validate_diffusion_metadata(data: dict[str, Any]) -> None:
    """Check the model role, pairing information and task-specific metadata of one bundle."""
    architecture = data[K.MODEL_ARCHITECTURE]
    name = architecture["model"]
    fingerprint = data.get(K.AUTOENCODER_FINGERPRINT)
    _require(isinstance(fingerprint, str) and len(fingerprint) == 64 and all(c in "0123456789abcdef" for c in fingerprint),
             "A valid autoencoder fingerprint is required.")
    if data[K.TASK] == T.AUTOENCODER:
        _require(fingerprint == _autoencoder_fingerprint(architecture, data[K.MODEL_STATE]),
                 "The autoencoder fingerprint differs from its architecture or weights.")
    else:
        _require(name in _DITS, "The diffusion bundle requires a Dragon DiT architecture.")
        config = _dictionary(architecture["config"], "The DiT requires its architecture configuration.")
        for field in ("seq_len", "embed_dim", "num_heads"):
            _require(type(config.get(field)) is int and config[field] > 0, f"Invalid DiT architecture field '{field}'.")
        _require(type(config.get("depth")) is int and config["depth"] >= 0, "Invalid DiT depth.")
        _require(data.get(K.SCHEMA) is None and data.get(K.FEATURE_NAMES) is None,
                 "The feature schema belongs to the autoencoder bundle.")
    if name in _GUIDED_DITS:
        _require(data.get(K.TARGET_NAME) is not None and data.get(K.TARGET_NAMES) == [data[K.TARGET_NAME]],
                 "Guided diffusion requires exactly one matching target name.")
    else:
        _require(data.get(K.TARGET_NAME) is None and data.get(K.TARGET_NAMES) is None,
                 "Autoencoders and unguided DiTs do not use target names.")


def validate_bundle(data: dict[str, Any]) -> None:
    """Validate the complete inference contract before saving or constructing a handler."""
    _require(data.get(K.ARTIFACT_TYPE) == ARTIFACT_TYPE, "This file is not a self-contained DragonML FinalizedFile.")
    _require(type(data.get(K.FORMAT_VERSION)) is int and data[K.FORMAT_VERSION] == FORMAT_VERSION,
             f"Unsupported FinalizedFile format. Expected version {FORMAT_VERSION}.")
    task = data.get(K.TASK, "")
    _require(task in SUPPORTED_TASKS, f"Unsupported finalized inference task: '{task}'.")
    _require(type(data.get(K.EPOCH)) is int and data[K.EPOCH] >= 0, "The saved epoch must be a non-negative integer.")
    _require(isinstance(data.get(K.PACKAGE_VERSION), str) and bool(data[K.PACKAGE_VERSION]),
             "The finalized file must record its package version.")
    _require(isinstance(data.get(K.MODEL_STATE), dict), "The finalized model state is missing.")
    architecture = _dictionary(data.get(K.MODEL_ARCHITECTURE), "The model architecture must be a dictionary with string keys.")
    _require(isinstance(architecture.get("model"), str)
             and "config" in architecture and (architecture["config"] is None or isinstance(architecture["config"], dict)),
             "The model architecture must contain its identifier and configuration.")
    if architecture["config"] is not None:
        _dictionary(architecture["config"], "The architecture configuration must have string keys.")
    norms = _dictionary(architecture.get("frozen_batch_norm"), "The architecture must declare its frozen normalization layers.")
    _require(all(type(eps) in (int, float) and math.isfinite(eps) and eps >= 0 for eps in norms.values()),
             "The architecture must declare its frozen normalization layers and epsilon values.")
    _require(isinstance(data.get(K.CUSTOM_METADATA), dict), "custom_metadata must be a dictionary.")
    _require(type(data.get(K.DISTRIBUTION_MODE)) is bool, "distribution_mode must explicitly be True or False.")
    _require(not data[K.DISTRIBUTION_MODE] or task in (T.REGRESSION, T.MULTITARGET_REGRESSION),
             "Distribution outputs require a regression task.")
    scalers = _dictionary(data.get(K.SCALERS), "The finalized file must declare its scaler states in a dictionary.")
    _require(all(k in scalers for k in (ScalerKeys.FEATURE_SCALER, ScalerKeys.TARGET_SCALER)),
             "The finalized file must declare both feature and target scaler states.")
    feature_width = target_width = 0
    feature_indices = None
    if task in DIFFUSION_TASKS:
        _validate_diffusion_metadata(data)
    if _requires_targets(task, architecture["model"]):
        _names(data.get(K.TARGET_NAMES), K.TARGET_NAMES)
        target_width = len(data[K.TARGET_NAMES])
    if task not in (*VISION_TASKS, T.DIFFUSION):
        schema_data = _dictionary(data.get(K.SCHEMA), "A FeatureSchema is required for tabular and sequence inference.")
        # Restoring the schema validates all feature groups and per-source policies.
        schema = FeatureSchema.from_dict(schema_data)
        _names(data.get(K.FEATURE_NAMES), K.FEATURE_NAMES)
        _require(list(schema.feature_names) == data[K.FEATURE_NAMES], "Feature names do not match the saved schema order.")
        feature_width = schema.number_of_features
        feature_indices = schema.scalable_indices
        config = architecture["config"] or {}
        if SchemaKeys.SCHEMA_DICT in config:
            model_schema = _dictionary(config[SchemaKeys.SCHEMA_DICT], "The model schema must be a dictionary.")
            _require(FeatureSchema.from_dict(model_schema) == schema, "Model and dataset schemas differ.")
    if task in VISION_TASKS:
        _require(data.get(K.SCHEMA) is None, "Vision bundles must not contain a tabular schema.")
        _require(type(data.get(K.IN_CHANNELS)) is int and data[K.IN_CHANNELS] > 0, "Vision bundles require a positive in_channels value.")
        from ..vision_transformers._core_transforms import _build_transform_from_recipe
        recipe = _dictionary(data.get(K.TRANSFORM_RECIPE), "Vision inference requires the saved inference transformation recipe.")
        _build_transform_from_recipe(recipe, verbose=1)
    else:
        _require(data.get(K.TRANSFORM_RECIPE) is None, "Only vision bundles can contain vision transformations.")

    _validate_scaler(scalers[ScalerKeys.FEATURE_SCALER], data.get(K.FEATURE_SCALING_ENABLED),
                     feature_width, "feature", feature_indices)
    _validate_scaler(scalers[ScalerKeys.TARGET_SCALER], data.get(K.TARGET_SCALING_ENABLED), target_width, "target")
    if task in T.ALL_SEQUENCE_TASKS:
        target_types = _dictionary(data.get(K.TARGET_TYPES), "Sequence target types must be a dictionary with string keys.")
        _require(list(target_types) == data[K.TARGET_NAMES],
                 "Sequence target types must follow the saved target order.")
        _require(all(v in ("continuous", "categorical") for v in target_types.values()), "Invalid sequence target type.")
        _require(all(n in data[K.FEATURE_NAMES] for n in target_types), "Sequence targets are missing from the full schema.")
        length = data.get(K.SEQUENCE_LENGTH)
        _require(type(length) is int and length > 0, "sequence_length must be a positive integer.")
        initial = data.get(K.INITIAL_SEQUENCE)
        _require(initial is None or (isinstance(initial, torch.Tensor) and initial.shape == (length, feature_width)),
                 "initial_sequence must match the saved sequence length and full schema width.")
        config = architecture["config"] or {}
        for key, expected in (("prediction_mode", task), ("targets", data[K.TARGET_NAMES]), ("sequence_length", length)):
            _require(key not in config or _same(config[key], expected), f"Model configuration '{key}' conflicts with inference metadata.")
    classification_tasks = (T.BINARY_CLASSIFICATION, T.MULTICLASS_CLASSIFICATION,
                            T.BINARY_IMAGE_CLASSIFICATION, T.MULTICLASS_IMAGE_CLASSIFICATION,
                            T.BINARY_SEGMENTATION, T.MULTICLASS_SEGMENTATION, T.OBJECT_DETECTION)
    if task in classification_tasks:
        mapping = _dictionary(data.get(K.CLASS_MAP), "Classification and detection bundles require a class map with string keys.")
        _require(bool(mapping)
                 and all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in mapping.items()),
                 "Classification and detection bundles require a valid class map.")
        _require(len(set(mapping.values())) == len(mapping), "Class identifiers must be unique.")
        if task == T.OBJECT_DETECTION:
            _require(any(label > 0 for label in mapping.values()),
                     "A detection class map requires at least one foreground ID above zero.")
            _require(all((name.casefold() in ("background", "bg")) == (label == 0)
                         for name, label in mapping.items()),
                     "Detection reserves class ID zero for background. Use positive foreground IDs.")
            if architecture["model"] == "DragonFastRCNN":
                detector_config = _dictionary(architecture["config"], "DragonFastRCNN requires its model configuration.")
                width = detector_config.get("num_classes")
                _require(type(width) is int and width > max(mapping.values()),
                         "DragonFastRCNN num_classes must exceed the largest ID in the class map.")
    if task in T.ALL_BINARY_TASKS:
        threshold = data.get(K.CLASSIFICATION_THRESHOLD)
        _require(isinstance(threshold, (int, float)) and not isinstance(threshold, bool) and 0 <= threshold <= 1, "A finite classification threshold between 0 and 1 is required.")


def create_bundle(trainer: Any, finalize_config: Any) -> dict[str, Any]:
    """Resolve optional configuration fields, then validate a complete inference artifact."""
    model = getattr(trainer.model, "_orig_mod", trainer.model)
    dataset = trainer.train_dataset
    task = type(finalize_config).task
    _require(task == trainer.kind, "The finalization task differs from the trainer task.")
    architecture = _architecture(model)
    options = finalize_config._bundle_options(guided=architecture["model"] in _GUIDED_DITS)
    config = architecture["config"] or {}
    try:
        package_version = version("dragon-ml-toolbox")
    except PackageNotFoundError:
        package_version = "unknown"
    data: dict[str, Any] = {
        K.ARTIFACT_TYPE: ARTIFACT_TYPE, K.FORMAT_VERSION: FORMAT_VERSION,
        K.PACKAGE_VERSION: package_version, K.MODEL_ARCHITECTURE: architecture,
        K.MODEL_STATE: model.state_dict(), K.EPOCH: trainer.epoch, K.TASK: task,
        K.SCHEMA: None, K.FEATURE_NAMES: None, K.SCALERS: {}, K.TRANSFORM_RECIPE: None,
        K.IN_CHANNELS: None, K.DISTRIBUTION_MODE: bool(getattr(trainer, "_finalized_distribution_mode", False)),
    }
    for key in (K.TARGET_NAME, K.TARGET_NAMES, K.TARGET_TYPES, K.CLASS_MAP,
                K.SEQUENCE_LENGTH, K.INITIAL_SEQUENCE):
        value = options.get(key)
        if value is not None:
            data[key] = value

    if task in T.ALL_BINARY_TASKS:
        threshold = options.get(K.CLASSIFICATION_THRESHOLD)
        if threshold is None:
            threshold = getattr(trainer, "_classification_threshold", 0.5)
        _require(isinstance(threshold, Real) and 0.0 < float(threshold) < 1.0,
                 "classification_threshold must be strictly between 0 and 1.")
        data[K.CLASSIFICATION_THRESHOLD] = float(threshold)

    schema = _dataset_attribute(dataset, "schema")
    if isinstance(schema, dict):
        schema = FeatureSchema.from_dict(deepcopy(schema))
    if schema is not None and not isinstance(schema, FeatureSchema):
        message = "The dataset schema must be a FeatureSchema or its serialized dictionary."
        _LOGGER.error(message)
        raise ValueError(message)
    supplied_schema = options.get(K.SCHEMA)
    if isinstance(supplied_schema, dict):
        supplied_schema = FeatureSchema.from_dict(deepcopy(supplied_schema))
    if supplied_schema is not None and not isinstance(supplied_schema, FeatureSchema):
        message = "schema must be a FeatureSchema or its serialized dictionary."
        _LOGGER.error(message)
        raise ValueError(message)
    if schema is None:
        schema = supplied_schema
    elif supplied_schema is not None:
        _require(_same(schema.to_dict(), supplied_schema.to_dict()), "Supplied schema differs from the training dataset schema.")
    if schema is None and SchemaKeys.SCHEMA_DICT in config:
        schema = FeatureSchema.from_dict(deepcopy(config[SchemaKeys.SCHEMA_DICT]))
    if task == T.DIFFUSION:
        encoder = getattr(trainer.token_embedder, "_orig_mod", trainer.token_embedder)
        _require(architecture["model"] in _DITS, "The diffusion trainer requires a Dragon DiT architecture.")
        encoder_architecture = _architecture(encoder)
        _require(encoder_architecture["model"] in _AUTOENCODERS, "The DiT token embedder must be a Dragon autoencoder.")
        _validate_diffusion_dimensions(encoder, model)
        _require(schema is None or _same(schema.to_dict(), encoder.schema.to_dict()),
                 "The diffusion training schema differs from the autoencoder schema.")
        inputs = _dataset_attribute(dataset, "feature_names")
        _require(inputs is None or list(inputs) == list(encoder.schema.feature_names),
                 "The diffusion training feature order differs from the autoencoder feature order.")
        data[K.AUTOENCODER_FINGERPRINT] = _autoencoder_fingerprint(_portable(encoder_architecture), encoder.state_dict())
    elif task not in VISION_TASKS:
        if not isinstance(schema, FeatureSchema):
            message = "The training dataset must expose schema, or finalization must receive schema=FeatureSchema(...)."
            _LOGGER.error(message)
            raise ValueError(message)
        data[K.SCHEMA] = schema.to_dict()
        data[K.FEATURE_NAMES] = list(schema.feature_names)

    requires_targets = _requires_targets(task, architecture["model"])
    if requires_targets:
        targets = data.get(K.TARGET_NAMES)
        single_target = data.get(K.TARGET_NAME)
        if single_target is not None:
            _require(targets is None or _same(targets, [single_target]),
                     "target_name and target_names specify different target layouts.")
            targets = [single_target]
        model_targets = getattr(model, "targets", config.get("targets")) if task in T.ALL_SEQUENCE_TASKS else None
        targets = _resolve_metadata(K.TARGET_NAMES, targets,
                                    ("the training dataset", _dataset_attribute(dataset, "target_names")),
                                    ("the trainer", getattr(trainer, "target_names", None)),
                                    ("the sequence model", model_targets))
        single = task in (T.REGRESSION, T.BINARY_CLASSIFICATION, T.MULTICLASS_CLASSIFICATION, T.DIFFUSION)
        field = K.TARGET_NAME if single else K.TARGET_NAMES
        _require(targets is not None, f"Cannot determine '{field}' for {task}. Supply {field}= in the finalization configuration.")
        if not isinstance(targets, (list, tuple)):
            message = "Target names must be an ordered list or tuple of strings."
            _LOGGER.error(message)
            raise ValueError(message)
        targets = list(targets)
        _names(targets, K.TARGET_NAMES)
        data[K.TARGET_NAMES] = targets
        if single:
            _require(len(targets) == 1, "Single-target finalization requires exactly one target name.")
            data[K.TARGET_NAME] = targets[0]

    if data[K.FEATURE_NAMES] is not None:
        expected_inputs = data[K.FEATURE_NAMES]
        if task in (T.EXOGENOUS_SEQUENCE_VALUE, T.EXOGENOUS_SEQUENCE_SEQUENCE):
            expected_inputs = [n for n in expected_inputs if n not in data[K.TARGET_NAMES]]
        dataset_inputs = _dataset_attribute(dataset, "feature_names")
        _require(dataset_inputs is None or list(dataset_inputs) == expected_inputs, "The training dataset feature order differs from the saved schema.")

    for attr, enabled_key in ((ScalerKeys.FEATURE_SCALER, K.FEATURE_SCALING_ENABLED),
                              (ScalerKeys.TARGET_SCALER, K.TARGET_SCALING_ENABLED)):
        # The decoder owns feature scaling. Only a guided DiT uses a target scaler.
        unused = ((attr == ScalerKeys.FEATURE_SCALER and task == T.DIFFUSION) or
                  (attr == ScalerKeys.TARGET_SCALER and task in DIFFUSION_TASKS and not requires_targets))
        scaler = None if unused else _dataset_attribute(dataset, attr, _MISSING)
        supplied = options.get(attr, _MISSING)
        if scaler is _MISSING:
            scaler = supplied
        elif supplied is not _MISSING:
            left = scaler._get_state() if isinstance(scaler, DragonScaler) else scaler
            right = supplied._get_state() if isinstance(supplied, DragonScaler) else supplied
            _require(_same(left, right), f"Supplied '{attr}' differs from the training dataset scaler.")
        if scaler is _MISSING:
            _require(task in VISION_TASKS or options.get(enabled_key) is False,
                     f"Cannot determine '{attr}'. Supply the fitted {attr} or declare {attr}=None "
                     f"or {enabled_key}=False for unscaled data.")
            scaler = None
        state = scaler._get_state() if isinstance(scaler, DragonScaler) else scaler
        enabled = state is not None
        declared = options.get(enabled_key)
        _require(declared is None or (type(declared) is bool and declared == enabled), f"'{enabled_key}' conflicts with the actual scaler state.")
        data[enabled_key] = enabled
        data[K.SCALERS][attr] = state

    if task in T.ALL_SEQUENCE_TASKS:
        data[K.TARGET_TYPES] = _resolve_metadata(
            K.TARGET_TYPES, data.get(K.TARGET_TYPES),
            ("the training dataset", _dataset_attribute(dataset, "target_types")),
            ("the trainer", getattr(trainer, "target_types", None)),
            ("the sequence model", getattr(model, "target_types", None)))
        _require(data[K.TARGET_TYPES] is not None,
                 "Cannot determine sequence target types. Supply target_types= in the finalization configuration.")
        data[K.SEQUENCE_LENGTH] = _resolve_metadata(
            K.SEQUENCE_LENGTH, data.get(K.SEQUENCE_LENGTH),
            ("the training dataset", _dataset_attribute(dataset, "sequence_length")),
            ("the trainer", getattr(trainer, "sequence_length", None)),
            ("the sequence model", getattr(model, "sequence_length", config.get("sequence_length"))))
        _require(data[K.SEQUENCE_LENGTH] is not None,
                 "Cannot determine sequence_length. Supply sequence_length= or last_dataset_sequence= "
                 "in the finalization configuration.")
        if data.get(K.INITIAL_SEQUENCE) is None:
            data[K.INITIAL_SEQUENCE] = _dataset_attribute(dataset, "last_dataset_sequence")
    elif task in VISION_TASKS:
        recipe = _dataset_attribute(dataset, K.TRANSFORM_RECIPE)
        supplied_recipe = options.get(K.TRANSFORM_RECIPE)
        if supplied_recipe is not None and recipe is not None:
            _require(_same(recipe, supplied_recipe), "Supplied transform recipe differs from the dataset inference recipe.")
        data[K.TRANSFORM_RECIPE] = recipe if recipe is not None else supplied_recipe
        _require(data[K.TRANSFORM_RECIPE] is not None,
                 "Cannot determine the inference transformation recipe. Supply transform_recipe= "
                 "when the training dataset does not expose it.")
        channels = getattr(model, "in_channels", None)
        supplied_channels = options.get(K.IN_CHANNELS)
        _require(channels is None or supplied_channels is None or channels == supplied_channels, "in_channels differs from the model architecture.")
        data[K.IN_CHANNELS] = channels if channels is not None else supplied_channels
        _require(data[K.IN_CHANNELS] is not None,
                 "Cannot determine in_channels. Supply in_channels= when the model does not expose it.")

    if task not in (*T.ALL_SEQUENCE_TASKS, *DIFFUSION_TASKS):
        mapping = _dataset_attribute(dataset, "class_map")
        if task == T.OBJECT_DETECTION:
            from .._detection_common._detection_helpers import _merge_detection_class_maps
            data[K.CLASS_MAP] = _merge_detection_class_maps(
                mapping, getattr(trainer, "_detection_classes", None), data.get(K.CLASS_MAP)
            ) or None
        elif mapping:
            _require(data.get(K.CLASS_MAP) is None or _same(data[K.CLASS_MAP], mapping), "The class map differs from the training dataset.")
            data[K.CLASS_MAP] = mapping
        if task in (T.BINARY_CLASSIFICATION, T.MULTICLASS_CLASSIFICATION, *VISION_TASKS):
            _require(data.get(K.CLASS_MAP) is not None,
                     "Cannot determine the class map. Supply class_map= in the finalization configuration "
                     "when the training dataset does not expose it.")
    if options.get(K.DISTRIBUTION_MODE) is not None:
        _require(type(options[K.DISTRIBUTION_MODE]) is bool and options[K.DISTRIBUTION_MODE] == data[K.DISTRIBUTION_MODE],
                 "distribution_mode differs from the trainer's output interpretation.")

    data[K.CUSTOM_METADATA] = options.get(K.CUSTOM_METADATA, {})
    data = _portable(data)
    if task == T.AUTOENCODER:
        data[K.AUTOENCODER_FINGERPRINT] = _autoencoder_fingerprint(data[K.MODEL_ARCHITECTURE], data[K.MODEL_STATE])
    validate_bundle(data)
    return data
