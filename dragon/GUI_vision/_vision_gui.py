"""Interactive single-image inference for finalized Dragon vision models."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from PIL import Image

from .._core import get_logger
from ..keys._keys import MLTaskKeys as T, PyTorchInferenceKeys as K

if TYPE_CHECKING:
    from torch import nn
    from ..inference_vision import (
        DragonObjectDetectionInference, DragonSegmentationInference, DragonVisionClassificationInference,
    )


_LOGGER = get_logger("Vision GUI")


def _invalid(message: str) -> ValueError:
    _LOGGER.error(message)
    return ValueError(message)


class DragonVisionGUI:
    """Predicts one image using a vision model and the preprocessing saved at finalization."""

    def __init__(
        self, handler: DragonVisionClassificationInference | DragonSegmentationInference | DragonObjectDetectionInference,
    ) -> None:
        from ..inference_vision import (
            DragonObjectDetectionInference, DragonSegmentationInference, DragonVisionClassificationInference,
        )

        if not isinstance(handler, (DragonVisionClassificationInference, DragonSegmentationInference,
                                    DragonObjectDetectionInference)):
            message = "Expected a Dragon vision classification, segmentation, or object detection inference handler."
            _LOGGER.error(message)
            raise TypeError(message)
        self.handler = handler
        self.task = handler.task

    @classmethod
    def from_finalizedfile(
        cls, filepath: str | Path, device: str = "cpu", *, model: nn.Module | None = None,
    ) -> Self:
        """
        Loads the matching image classification, segmentation, or object detection handler.

        Args:
            filepath (str | Path): Trusted vision FinalizedFile containing the inference recipe.
                Alternatively, pass a trusted directory containing exactly one file
                whose name starts with "DragonFinalizedFile".
            device (str): Device used for prediction, e.g. 'cpu', 'cuda', or 'mps'.
            model (nn.Module | None): Custom architecture to receive the saved weights.

        Returns:
            DragonVisionGUI: The predictor with its model and preprocessing loaded.
        """
        from ..ML_finalize_handler import FinalizedFileHandler
        from ..inference_vision import (
            DragonObjectDetectionInference, DragonSegmentationInference, DragonVisionClassificationInference,
        )

        bundle = FinalizedFileHandler(filepath, require_bundle=True)
        if bundle.task in DragonVisionClassificationInference._finalized_tasks:
            handler_type = DragonVisionClassificationInference
        elif bundle.task in DragonSegmentationInference._finalized_tasks:
            handler_type = DragonSegmentationInference
        elif bundle.task == T.OBJECT_DETECTION:
            handler_type = DragonObjectDetectionInference
        else:
            raise _invalid(f"Expected a finalized vision model. Received task {bundle.task!r}.")
        return cls(handler_type(model=bundle.build_model(model), state_dict=bundle, device=device))

    @classmethod
    def from_inference(
        cls, handler: DragonVisionClassificationInference | DragonSegmentationInference | DragonObjectDetectionInference,
    ) -> Self:
        """
        Reuses a loaded vision handler and its current inference transform.

        Args:
            handler: A configured vision classification, segmentation or object detection handler.

        Returns:
            DragonVisionGUI: The predictor bound to the supplied handler.
        """
        return cls(handler)

    def predict(self, image: Image.Image | str | Path) -> tuple[Image.Image, dict[str, Any]]:
        """
        Predicts a single source image and draws the full-resolution result in memory.

        Args:
            image (Image.Image | str | Path): PIL image or image file path. The saved
                input channel count selects grayscale, RGB, or RGBA conversion.

        Returns:
            tuple[Image.Image, dict[str, Any]]: RGB overlay and task results. Classification
                includes the native label and probabilities plus 'confidence' for the displayed
                class. Segmentation includes a source-sized label mask, probabilities in
                (C, H, W) order, and 'pixel_counts' by class. Object detection returns source
                xyxy boxes, labels, scores, and class names for boxes intersecting the image.
                Save the overlay explicitly with its PIL save() method as needed.

        Raises:
            ValueError: If the channels or spatial transform cannot be mapped to the source
                image. Spatial models require full-coverage transforms with geometry adapters.
        """
        from ..inference_vision import DragonObjectDetectionInference, DragonVisionClassificationInference

        handler = self.handler
        mode = {1: "L", 3: "RGB", 4: "RGBA"}.get(handler.expected_in_channels)
        if mode is None:
            raise _invalid(f"Image input supports 1, 3 or 4 channels. The model expects {handler.expected_in_channels}.")
        if isinstance(image, (str, Path)):
            with Image.open(Path(image).expanduser()) as source:
                pixels = source.convert(mode)
        elif isinstance(image, Image.Image):
            pixels = image.convert(mode)
        else:
            message = "image must be a PIL image or an image file path."
            _LOGGER.error(message)
            raise TypeError(message)

        if isinstance(handler, DragonObjectDetectionInference):
            return handler.predict_from_pil(pixels)
        if isinstance(handler, DragonVisionClassificationInference):
            result = handler._predict_from_pil_raw(pixels)
            label = int(result[K.LABELS])
            probabilities = np.asarray(result[K.PROBABILITIES]).reshape(-1)
            if self.task == T.BINARY_IMAGE_CLASSIFICATION:
                positive = float(probabilities.item())
                confidence = positive if label == 1 else 1 - positive
            else:
                confidence = float(probabilities[label])
            result["confidence"] = confidence
        else:
            # Use the same geometry adapters as tiled inference on the whole image.
            tensor, operations = handler._transform_spatial_tile(pixels)
            raw = handler.predict_numpy(tensor)
            probs = handler._restore_tile_probabilities(raw[K.PROBABILITIES],
                                                       (tensor.shape[-1], tensor.shape[-2]), operations)
            if probs.shape[1:] != (pixels.height, pixels.width):
                raise _invalid("Restored segmentation probabilities differ from the source image size.")
            mask = handler._labels_from_probabilities(probs)
            result = {K.PROBABILITIES: probs, K.LABELS: mask, "pixel_counts": handler._count_pixels(mask)}
        canvas = pixels if pixels.mode == "RGB" else pixels.convert("RGB")
        overlay = handler._create_overlapped_image(canvas, result)
        return overlay, result

    def run(self, *, title: str = "Vision prediction", theme: str | None = None,
            font: tuple[str, int] | None = None) -> None:
        """
        Opens a desktop window for selecting images and inspecting predictions.

        Args:
            title (str): Window title.
            theme (str | None): Optional FreeSimpleGUI theme name.
            font (tuple[str, int] | None): Optional font family and point size.
        """
        from ._window import run_window

        run_window(self, title=title, theme=theme, font=font)
