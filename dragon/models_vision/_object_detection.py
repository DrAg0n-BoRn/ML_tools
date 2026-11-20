from math import isfinite
from collections.abc import Sequence

import torch
from torch import nn
from torchvision.models import detection as detection_models, get_model_weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from typing import Any, Optional, cast

from ..models._base_save_load import _ArchitectureHandlerMixin

from .._core import get_logger


_LOGGER = get_logger("Dragon FastRCNN")


__all__ = [
    "DragonFastRCNN",
]


# Object Detection
class DragonFastRCNN(_ArchitectureHandlerMixin):
    """
    Object Detection
    
    A customizable wrapper for the torchvision Faster R-CNN family.
    
    This wrapper allows for customizing the model backbone, input channels,
    and the number of output classes for transfer learning.

    NOTE: Use an Object Detection compatible trainer.
    """
    def __init__(self,
                 num_classes: int,
                 in_channels: int = 3,
                 model_name: str = 'fasterrcnn_resnet50_fpn_v2',
                 init_with_pretrained: bool = False,
                 *,
                 image_mean: Optional[Sequence[float]] = None,
                 image_std: Optional[Sequence[float]] = None):
        """
        Args:
            num_classes (int):
                Number of output classes (including background).
            in_channels (int):
                Number of input channels (e.g., 1 for grayscale, 3 for RGB).
            model_name (str):
                The name of the Faster R-CNN model to use.
            init_with_pretrained (bool):
                If True, initializes the model with weights pretrained on COCO.
                This flag is for initialization only and is NOT saved in the
                architecture config. Defaults to False.
            image_mean, image_std (Sequence[float] | None):
                Model-side normalization, one value per channel. Defaults to torchvision
                ImageNet statistics for RGB and identity for other channel counts.
                Use zeros and ones if the dataset already normalizes the inputs.
                
        <br>
        
        ## <a href="https://docs.pytorch.org/vision/stable/models/faster_rcnn.html">Faster R-CNN Models</a>
        """
        super().__init__()
        
        if type(num_classes) is not int or num_classes < 2 or type(in_channels) is not int or in_channels < 1:
            message = "num_classes must include background and a foreground class; in_channels must be positive."
            _LOGGER.error(message)
            raise ValueError(message)
        if (not isinstance(model_name, str) or not model_name.startswith("fasterrcnn_")
                or not callable(getattr(detection_models, model_name, None))):
            message = f"Unknown torchvision Faster R-CNN model {model_name!r}."
            _LOGGER.error(message)
            raise ValueError(message)
        if (image_mean is None) != (image_std is None):
            message = "Supply both image_mean and image_std, or omit both."
            _LOGGER.error(message)
            raise ValueError(message)
        if image_mean is None or image_std is None:
            means = [0.485, 0.456, 0.406] if in_channels == 3 else [0.0] * in_channels
            stds = [0.229, 0.224, 0.225] if in_channels == 3 else [1.0] * in_channels
        else:
            means, stds = list(image_mean), list(image_std)
            if (len(means) != in_channels or len(stds) != in_channels
                    or not all(isfinite(x) for x in means) or not all(isfinite(x) and x > 0 for x in stds)):
                message = "Supply one finite mean and one finite positive standard deviation per input channel."
                _LOGGER.error(message)
                raise ValueError(message)

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.model_name = model_name
        model_constructor = getattr(detection_models, model_name)
        weights = getattr(get_model_weights(model_constructor), "DEFAULT") if init_with_pretrained else None
        self._pretrained_default_transforms = weights.transforms() if weights is not None else None
        self.model = model_constructor(weights=weights, weights_backbone=None,
                                       num_classes=num_classes if weights is None else None,
                                       image_mean=means, image_std=stds)
        predictor = self.model.roi_heads.box_predictor
        if predictor.cls_score.out_features != num_classes:
            self.model.roi_heads.box_predictor = FastRCNNPredictor(predictor.cls_score.in_features, num_classes)

        if in_channels != 3:
            # ResNet and MobileNet expose the input convolution at different paths.
            body = self.model.backbone.body
            path, original = next((name, layer) for name, layer in body.named_modules()
                                  if isinstance(layer, nn.Conv2d))
            padding = original.padding if isinstance(original.padding, str) else cast(tuple[int, int], original.padding)
            conv = nn.Conv2d(in_channels, original.out_channels, kernel_size=cast(tuple[int, int], original.kernel_size),
                             stride=cast(tuple[int, int], original.stride), padding=padding,
                             dilation=cast(tuple[int, int], original.dilation),
                             groups=original.groups, bias=original.bias is not None,
                             padding_mode=original.padding_mode)
            if weights is not None:
                with torch.no_grad():
                    conv.weight.copy_(original.weight.mean(dim=1, keepdim=True).expand_as(conv.weight))
                    if conv.bias is not None and original.bias is not None:
                        conv.bias.copy_(original.bias)
            conv.requires_grad_(original.weight.requires_grad)
            body.set_submodule(path, conv)

    def forward(self, images: list[torch.Tensor], targets: Optional[list[dict[str, torch.Tensor]]] = None):
        """
        Defines the forward pass.
        
        - In train mode, expects (images, targets) and returns a dict of losses.
        - In eval mode, expects (images) and returns a list of prediction dicts.
        """
        for image in images:
            if image.ndim != 3 or image.shape[0] != self.in_channels:
                message = f"Expected a detection image of shape ({self.in_channels}, H, W), received {tuple(image.shape)}."
                _LOGGER.error(message)
                raise ValueError(message)
        return self.model(images, targets)

    def get_architecture_config(self) -> dict[str, Any]:
        """
        Returns the structural configuration of the model.
        The 'init_with_pretrained' flag is intentionally omitted,
        as .load() should restore the architecture, not the weights.
        """
        return {
            'num_classes': self.num_classes,
            'in_channels': self.in_channels,
            'model_name': self.model_name,
            'image_mean': list(self.model.transform.image_mean),
            'image_std': list(self.model.transform.image_std),
        }
        
    def extra_repr(self) -> str:
        """Provides high-level architecture details for print() and PyTorch inspection."""
        return (
            f"model_name='{self.model_name}', "
            f"in_channels={self.in_channels}, "
            f"num_classes={self.num_classes}"
        )
    
    def _get_finetune_components(self) -> dict[str, nn.Module]:
        """Maps Faster R-CNN components for the DragonFinetuner."""
        return {
            "backbone": self.model.backbone,
            "rpn": self.model.rpn,
            "roi_heads": self.model.roi_heads,
        }
