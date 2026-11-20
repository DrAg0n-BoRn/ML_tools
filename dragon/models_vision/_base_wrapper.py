import torch
from torch import nn
import torchvision.models as vision_models
from typing import Any, Optional
from abc import ABC, abstractmethod

from ..models._base_save_load import _ArchitectureHandlerMixin

from .._core import get_logger


_LOGGER = get_logger("Dragon VisionModel")


__all__ = [
    "_BaseVisionWrapper",
    "_BaseSegmentationWrapper",
]


class _BaseVisionWrapper(_ArchitectureHandlerMixin, ABC):
    """
    Abstract base class for torchvision model wrappers.
    
    Handles common logic for:
    - Model instantiation (with/without pretrained weights)
    - Input layer modification (for custom in_channels)
    - Output layer modification (for custom num_classes)
    - Architecture saving/loading and representation
    """
    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 model_name: str,
                 init_with_pretrained: bool):
        super().__init__()
        
        # --- 1. Validation and Configuration ---
        if not hasattr(vision_models, model_name):
            _LOGGER.error(f"'{model_name}' is not a valid model name in torchvision.models.")
            raise ValueError()

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.model_name = model_name
        self._pretrained_default_transforms = None

        # --- 2. Instantiate the base model ---
        if init_with_pretrained:
            try:
                weights_enum = vision_models.get_model_weights(model_name)
                weights = getattr(weights_enum, "DEFAULT", None)
            except ValueError:
                weights = None
            
            # Save transformations for pretrained models
            if weights:
                self._pretrained_default_transforms = weights.transforms()
            
            if weights is None and init_with_pretrained:
                 _LOGGER.warning(f"Could not find modern weights for {model_name}. Using 'pretrained=True' legacy fallback.")
                 self.model = getattr(vision_models, model_name)(pretrained=True)
            else:
                 self.model = getattr(vision_models, model_name)(weights=weights)
        else:
            self.model = getattr(vision_models, model_name)(weights=None)

        # --- 3. Modify the input layer (using abstract method) ---
        if in_channels != 3:
            original_conv1 = self._get_input_layer()
            
            new_conv1 = nn.Conv2d(
                in_channels,
                original_conv1.out_channels,
                kernel_size=original_conv1.kernel_size, # type: ignore
                stride=original_conv1.stride, # type: ignore
                padding=original_conv1.padding, # type: ignore
                bias=(original_conv1.bias is not None)
            )
            
            # (Optional) Average original weights if starting from pretrained
            if init_with_pretrained and original_conv1.in_channels == 3:
                with torch.no_grad():
                    avg_weights = torch.mean(original_conv1.weight, dim=1, keepdim=True)
                    new_conv1.weight[:] = avg_weights.repeat(1, in_channels, 1, 1)

            self._set_input_layer(new_conv1)

        # --- 4. Modify the output layer (using abstract method) ---
        original_fc = self._get_output_layer()
        if original_fc is None: # Handle case where layer isn't found
             _LOGGER.error(f"Model '{model_name}' has an unexpected classifier structure. Cannot replace final layer.")
             raise AttributeError("Could not find final classifier layer.")

        num_filters = original_fc.in_features
        self._set_output_layer(nn.Linear(num_filters, num_classes))

    @abstractmethod
    def _get_input_layer(self) -> nn.Conv2d:
        """Returns the first convolutional layer of the model."""
        raise NotImplementedError

    @abstractmethod
    def _set_input_layer(self, layer: nn.Conv2d):
        """Sets the first convolutional layer of the model."""
        raise NotImplementedError

    @abstractmethod
    def _get_output_layer(self) -> Optional[nn.Linear]:
        """Returns the final fully-connected layer of the model."""
        raise NotImplementedError

    @abstractmethod
    def _set_output_layer(self, layer: nn.Linear):
        """Sets the final fully-connected layer of the model."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Defines the forward pass of the model."""
        return self.model(x)

    def get_architecture_config(self) -> dict[str, Any]:
        """
        Returns the structural configuration of the model.
        The 'init_with_pretrained' flag is intentionally omitted,
        as .load() should restore the architecture, not the weights.
        """
        return {
            'num_classes': self.num_classes,
            'in_channels': self.in_channels,
            'model_name': self.model_name
        }
    
    def extra_repr(self) -> str:
        """Provides high-level architecture details for print() and PyTorch inspection."""
        return (
            f"model_name='{self.model_name}', "
            f"in_channels={self.in_channels}, "
            f"num_classes={self.num_classes}"
        )
        
    def _get_finetune_components(self) -> dict[str, nn.Module]:
        """
        Maps vision classification components for the DragonFinetuner.
        
        Dynamically splits the torchvision model into a 'backbone' and a 'head'.
        """
        # Determine the head layer container
        if hasattr(self.model, "classifier"):
            head = self.model.classifier
            head_name = "classifier"
        elif hasattr(self.model, "fc"):
            head = self.model.fc
            head_name = "fc"
        else:
            # Fallback using abstract output layer getter
            head = self._get_output_layer()
            head_name = None

        if head_name is not None and head is not None:
            # Group all non-head child modules into the backbone
            backbone_modules = [m for name, m in self.model.named_children() if name != head_name]
            return {
                "backbone": nn.ModuleList(backbone_modules),
                "head": head
            }

        return {"entire_model": self.model}


# Image segmentation
class _BaseSegmentationWrapper(_ArchitectureHandlerMixin, ABC):
    """
    Abstract base class for torchvision segmentation model wrappers.
    
    Handles common logic for:
    - Model instantiation (with/without pretrained weights and custom num_classes)
    - Input layer modification (for custom in_channels)
    - Forward pass dictionary unpacking (returns 'out' tensor)
    - Architecture saving/loading and representation
    """
    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 model_name: str,
                 init_with_pretrained: bool):
        super().__init__()
        
        # --- 1. Validation and Configuration ---
        if not hasattr(vision_models.segmentation, model_name):
            _LOGGER.error(f"'{model_name}' is not a valid model name in torchvision.models.segmentation.")
            raise ValueError()

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.model_name = model_name
        self._pretrained_default_transforms = None

        # --- 2. Instantiate the base model ---
        model_constructor = getattr(vision_models.segmentation, model_name)

        if init_with_pretrained:
            try:
                weights_enum = vision_models.get_model_weights(model_name)
                weights = getattr(weights_enum, "DEFAULT", None)
            except ValueError:
                weights = None

            if weights is None:
                _LOGGER.warning(f"Could not find modern weights for {model_name}. Using 'pretrained=True' legacy fallback.")
                self.model = model_constructor(pretrained=True)
            else:
                self._pretrained_default_transforms = weights.transforms()
                # Load the original class count and auxiliary head required by the weights.
                self.model = model_constructor(weights=weights)

            output_layer = self.model.classifier[-1]
            if not isinstance(output_layer, nn.Conv2d):
                _LOGGER.error(f"The segmentation classifier for '{model_name}' must end with a Conv2d layer.")
                raise TypeError()
            if output_layer.out_channels != num_classes:
                self.model.classifier[-1] = nn.Conv2d(
                    output_layer.in_channels,
                    num_classes,
                    kernel_size=(output_layer.kernel_size[0], output_layer.kernel_size[1]),
                    stride=(output_layer.stride[0], output_layer.stride[1]),
                    padding=(output_layer.padding if isinstance(output_layer.padding, str)
                             else (output_layer.padding[0], output_layer.padding[1])),
                    dilation=(output_layer.dilation[0], output_layer.dilation[1]),
                    groups=output_layer.groups,
                    bias=(output_layer.bias is not None),
                    padding_mode=output_layer.padding_mode,
                    device=output_layer.weight.device,
                    dtype=output_layer.weight.dtype,
                )
        else:
            self.model = model_constructor(
                num_classes=num_classes,
                weights=None,
                weights_backbone=None,
                aux_loss=False,
            )

        # The pipeline trains only the main output. Torchvision expects this attribute.
        self.model.aux_classifier = None

        # --- 3. Modify the input layer (using abstract method) ---
        if in_channels != 3:
            original_conv1 = self._get_input_layer()
            
            new_conv1 = nn.Conv2d(
                in_channels,
                original_conv1.out_channels,
                kernel_size=original_conv1.kernel_size, # type: ignore
                stride=original_conv1.stride, # type: ignore
                padding=original_conv1.padding, # type: ignore
                bias=(original_conv1.bias is not None)
            )
            
            # (Optional) Average original weights if starting from pretrained
            if init_with_pretrained and original_conv1.in_channels == 3:
                with torch.no_grad():
                    avg_weights = torch.mean(original_conv1.weight, dim=1, keepdim=True)
                    new_conv1.weight[:] = avg_weights.repeat(1, in_channels, 1, 1)

            self._set_input_layer(new_conv1)

    @abstractmethod
    def _get_input_layer(self) -> nn.Conv2d:
        """Returns the first convolutional layer of the model (in the backbone)."""
        raise NotImplementedError

    @abstractmethod
    def _set_input_layer(self, layer: nn.Conv2d):
        """Sets the first convolutional layer of the model (in the backbone)."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass.
        Returns the 'out' tensor from the segmentation model's output dict.
        """
        output_dict = self.model(x)
        return output_dict['out'] # Key for standard torchvision seg models

    def get_architecture_config(self) -> dict[str, Any]:
        """
        Returns the structural configuration of the model.
        The 'init_with_pretrained' flag is intentionally omitted,
        as .load() should restore the architecture, not the weights.
        """
        return {
            'num_classes': self.num_classes,
            'in_channels': self.in_channels,
            'model_name': self.model_name
        }
        
    def extra_repr(self) -> str:
        """Provides high-level architecture details for print() and PyTorch inspection."""
        return (
            f"model_name='{self.model_name}', "
            f"in_channels={self.in_channels}, "
            f"num_classes={self.num_classes}"
        )
        
    def _get_finetune_components(self) -> dict[str, nn.Module]:
        """Maps segmentation model components for the DragonFinetuner."""
        return {
            "backbone": self.model.backbone,
            "classifier": self.model.classifier,
        }
