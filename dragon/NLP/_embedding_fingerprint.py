"""Identify a loaded sentence encoder independently of its storage location."""

import json
from hashlib import sha256
from typing import Any

import torch

# Exclude details of the loading environment.
_IGNORED = {"_name_or_path", "name_or_path", "_commit_hash", "transformers_version", "device", "cache_dir"}


def _portable_config(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _portable_config(v) for k, v in value.items() if k not in _IGNORED}
    if isinstance(value, (list, tuple)):
        return [_portable_config(item) for item in value]
    return value


def _tokenizer_config(tokenizer) -> dict:
    """Include the effective tokenizer pipeline, vocabulary, special tokens and text settings."""
    config = {
        key: getattr(tokenizer, key, None) for key in (
            "model_max_length", "padding_side", "truncation_side", "special_tokens_map",
            "do_lower_case", "split_special_tokens", "chat_template", "add_prefix_space",
        )
    }
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        pipeline = json.loads(backend.to_str())
        # Transformers sets these per batch during encode(). The configured
        # sequence length and padding/truncation sides are recorded separately.
        pipeline.pop("padding", None)
        pipeline.pop("truncation", None)
        config["backend"] = pipeline
    else:
        config["vocabulary"] = tokenizer.get_vocab()
        processor = getattr(tokenizer, "sp_model", None)
        if processor is not None:
            config["sentencepiece"] = sha256(processor.serialized_model_proto()).hexdigest()
    return config


def embedding_fingerprint(model) -> str:
    """Hash the inference configuration and each named tensor once per initialization."""
    modules = []
    for name, module in model.named_children():
        settings = module.get_config_dict() if hasattr(module, "get_config_dict") else {}
        backbone = getattr(module, "auto_model", None)
        config = backbone.config.to_dict() if backbone is not None else None
        modules.append((name, type(module).__name__, _portable_config(settings),
                        _portable_config(config), getattr(module, "do_lower_case", None)))

    description = {
        "modules": modules,
        "tokenizer": _tokenizer_config(model.tokenizer),
        "prompts": model.prompts,
        "default_prompt": model.default_prompt_name,
        "truncate_dim": model.truncate_dim,
        "max_seq_length": model.max_seq_length,
    }
    digest = sha256(json.dumps(description, sort_keys=True, separators=(",", ":")).encode())
    state = model.state_dict()
    for name in sorted(state):
        tensor = state[name]
        digest.update(json.dumps((name, str(tensor.dtype), list(tensor.shape)), separators=(",", ":")).encode())
        # Avoid allocating a serialized copy of the entire model, especially for multi-GB encoders.
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()
