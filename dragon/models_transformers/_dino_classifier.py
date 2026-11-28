from pathlib import Path
from typing import Any, Self, cast

import torch
from torch import nn
from torchvision import transforms

from ..models._base_save_load import _ArchitectureHandlerMixin

from .._core import get_logger


_LOGGER = get_logger("Dragon DINO Classifier")
_CHECKPOINT = "facebook/dinov3-vits16-pretrain-lvd1689m"

# Transformers dependency
try:
    from transformers import AutoConfig, DINOv3ViTConfig, DINOv3ViTModel
except ImportError as exc:
    message = "DragonDINOClassifier requires transformers>=4.56.0. Install Dragon's [transformers] extra."
    _LOGGER.error(message)
    raise ImportError(message) from exc


__all__ = ["DragonDINOClassifier"]


def _restore_block_names(backbone: nn.Module, state_dict: dict[str, Any],
                         prefix: str, *args: Any) -> None:
    """Transformers 5 moved the encoder blocks from layer.* to model.layer.*."""
    old_prefix = prefix + "layer."
    new_prefix = prefix + "model.layer."
    if hasattr(backbone, "layer"):
        old_prefix, new_prefix = new_prefix, old_prefix
    for key in tuple(state_dict):
        if key.startswith(old_prefix):
            new_key = new_prefix + key[len(old_prefix):]
            if new_key not in state_dict:
                state_dict[new_key] = state_dict.pop(key)


class DragonDINOClassifier(_ArchitectureHandlerMixin):
    """Image classifier with a DINOv3 ViT-S/16 backbone and a linear head.
    
    Compatible with the Dragon vision pipeline.

    Meta's pretrained backbone is frozen by default. The head learns the user's
    classes from the normalized class token and the mean of the image patch
    tokens. The four register tokens are excluded from that mean.
    """
    def __init__(self, 
                 num_classes: int, 
                 *,
                 init_with_pretrained: bool = True, 
                 weights: str | Path | None = None,
                 freeze_backbone: bool = True):
        """
        Args:
            num_classes: Number of output logits. Use 1 for binary
                image classification task and the number of classes for multiclass.
            init_with_pretrained: Load pretrained weights on construction.
                Set to False for architecture reconstruction or training from scratch.
            weights: Optional local Transformers checkpoint directory containing
                config.json and safetensors weights for DINOv3 ViT-S/16.
                By default, Transformers uses the official Hugging Face checkpoint
                (cached or downloaded with the user's approved access).
            freeze_backbone: Train only the classification head by default.
                Set to False to train both the backbone and head.
                
        The pretrained backbone expects 3 RGB channels.

        Install the transformers extra for training. Pass
        floating-point RGB tensors of shape (batch, 3, height, width), normalized
        with ImageNet mean and standard deviation. Use image dimensions divisible
        by 16 to include every pixel in a patch. Configure preprocessing on the
        dataset so it can also be used for offline inference.

        Example:
            dataset.configure_transforms(resize_size=224, pre_transforms=[ResizeAspectFill()])
            model = DragonDINOClassifier(num_classes=1)
        """
        super().__init__()
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
            message = "num_classes must be a positive integer (use 1 for binary classification)."
            _LOGGER.error(message)
            raise ValueError(message)
        if weights is not None and not init_with_pretrained:
            message = "Supplying weights requires init_with_pretrained=True."
            _LOGGER.error(message)
            raise ValueError(message)
        if weights is not None and not Path(weights).expanduser().is_dir():
            message = f"Expected a local Transformers checkpoint directory, got '{weights}'."
            _LOGGER.error(message)
            raise ValueError(message)

        self.num_classes = num_classes
        self.in_channels = 3
        config = DINOv3ViTConfig(patch_size=16, hidden_size=384, intermediate_size=1536,
                                  num_hidden_layers=12, num_attention_heads=6, num_register_tokens=4)
        if init_with_pretrained:
            source = _CHECKPOINT if weights is None else str(Path(weights).expanduser().resolve())
            local_only = weights is not None
            try:
                checkpoint_config = AutoConfig.from_pretrained(source, local_files_only=local_only)
                fields = ("patch_size", "num_channels", "hidden_size", "intermediate_size",
                          "num_hidden_layers", "num_attention_heads", "num_register_tokens",
                          "use_gated_mlp", "hidden_act", "rope_theta", "layer_norm_eps",
                          "query_bias", "key_bias", "value_bias", "proj_bias", "mlp_bias",
                          "attention_dropout", "drop_path_rate", "pos_embed_shift",
                          "pos_embed_jitter", "pos_embed_rescale")
                if not isinstance(checkpoint_config, DINOv3ViTConfig) or any(
                    getattr(checkpoint_config, field) != getattr(config, field) for field in fields
                ):
                    raise ValueError("Expected the configuration of Meta's DINOv3 ViT-S/16 backbone.")
                loaded = DINOv3ViTModel.from_pretrained(
                    source, config=config, local_files_only=local_only, use_safetensors=True,
                    dtype=torch.float32, output_loading_info=True,
                )
                # Transformers returns (model, diagnostics) when output_loading_info is enabled.
                self.backbone, info = cast(tuple[DINOv3ViTModel, dict[str, Any]], loaded)
                for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
                    if info.get(key):
                        raise ValueError(f"Incomplete or incompatible backbone weights ({key}): {info[key]}")
            except (OSError, ValueError, RuntimeError) as exc:
                _LOGGER.error(f"Could not initialize DINOv3 ViT-S/16 from '{source}': {exc}")
                raise
        else:
            self.backbone = DINOv3ViTModel(config)

        self.backbone.register_load_state_dict_pre_hook(_restore_block_names)
        self.backbone.requires_grad_(not freeze_backbone)
        self.head = nn.Linear(2 * config.hidden_size, num_classes)
        self._pretrained_default_transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]) if init_with_pretrained else None
        self.train(self.training)

    def train(self, mode: bool = True) -> Self:
        """Keep positional augmentation disabled while the backbone is frozen."""
        super().train(mode)
        if mode and not any(parameter.requires_grad for parameter in self.backbone.parameters()):
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (batch, num_classes) for preprocessed RGB images."""
        if x.ndim != 4 or x.shape[1] != self.in_channels or min(x.shape[-2:]) < 16:
            message = f"Expected a batch of RGB images at least 16 by 16 pixels, got shape {tuple(x.shape)}."
            _LOGGER.error(message)
            raise ValueError(message)
        if not x.is_floating_point():
            message = "DINO inputs must be floating-point tensors with the dataset normalization applied."
            _LOGGER.error(message)
            raise TypeError(message)
        tokens = self.backbone(pixel_values=x, return_dict=True).last_hidden_state
        first_patch = 1 + self.backbone.config.num_register_tokens
        image_features = torch.cat((tokens[:, 0], tokens[:, first_patch:].mean(dim=1)), dim=-1)
        return self.head(image_features)

    def get_architecture_config(self) -> dict[str, Any]:
        """Save the classifier dimensions and whole-backbone freeze setting."""
        return {
            "num_classes": self.num_classes,
            "freeze_backbone": not any(parameter.requires_grad for parameter in self.backbone.parameters()),
        }

    @classmethod
    def _prepare_config_for_load(cls, config: dict[str, Any]) -> dict[str, Any]:
        """Reconstruct locally. The finalized file supplies both backbone and head weights."""
        return {**config, "init_with_pretrained": False}

    def _get_finetune_components(self) -> dict[str, nn.Module]:
        """Expose the encoder and classification head to DragonFinetuner."""
        return {"backbone": self.backbone, "head": self.head}
