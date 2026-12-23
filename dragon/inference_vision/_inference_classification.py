import torch
from torch import nn
import numpy as np
from pathlib import Path
from typing import Union, Literal, Any, Optional
from collections.abc import Callable
from PIL import Image, ImageDraw

from ..ML_finalize_handler import FinalizedFileHandler
from ..vision_utilities._tiling import DragonTiler

from .._core import get_logger
from ..keys._keys import PyTorchInferenceKeys, MLTaskKeys

from ._base_vision_inference import _BaseVisionInferenceHandler


_LOGGER = get_logger("Vision Classification Inference")


__all__ = [
    "DragonVisionClassificationInference"
]


class DragonVisionClassificationInference(_BaseVisionInferenceHandler):
    """
    Handles loading a PyTorch vision model's state dictionary and performing inference 
    for image classification tasks.
    """
    _finalized_tasks = (MLTaskKeys.BINARY_IMAGE_CLASSIFICATION, MLTaskKeys.MULTICLASS_IMAGE_CLASSIFICATION,)

    def __init__(self,
                 model: nn.Module,
                 state_dict: Union[str, Path, FinalizedFileHandler],
                 task: Optional[Literal["binary image classification", "multiclass image classification"]] = None,
                 device: str = 'cpu',
                 transform_source: Optional[Union[str, Path, Callable]] = None):
        """
        Initializes the vision classification inference handler.

        Args:
            model (nn.Module): An instantiated PyTorch model.
            state_dict (str | Path): Path to the saved .pth model state_dict file or a FinalizedFile format.
            task (str, optional): The type of classification task. If None, detected from file.
            device (str): The device to run inference on ('cpu', 'cuda', 'mps').
            transform_source (str | Path | Callable | None): 
                - A path to a .json recipe file (str or Path).
                - A pre-built transformation pipeline (Callable).
                - None, in which case .set_transform() must be called explicitly to set transformations.
        """
        super().__init__(model=model, 
                         state_dict=state_dict, 
                         task=task,
                         device=device, 
                         transform_source=transform_source)

        # --- Validate Task ---
        valid_tasks = [
            MLTaskKeys.BINARY_IMAGE_CLASSIFICATION, 
            MLTaskKeys.MULTICLASS_IMAGE_CLASSIFICATION
        ]
        
        if self.task not in valid_tasks:
            _LOGGER.error(f"'task' recognized as '{self.task}', but this handler only supports: {valid_tasks}.")
            raise ValueError()

    def predict_batch(self, inputs: Union[torch.Tensor, list[torch.Tensor]],
                      batch_size: int = 2,
                      output_device: str | None = None) -> dict[str, Any]:
        """Classify preprocessed images in input order.

        Args:
            inputs (torch.Tensor | list[torch.Tensor]): A single image of shape
                (C, H, W), a batch of shape (N, C, H, W), or a nonempty list of
                equally shaped image tensors. Apply the model's transforms first.
            batch_size (int): Positive maximum images per forward pass. Defaults to 2.
            output_device (str | None): None keeps tensors on the model device.
                Use "cpu" to offload each completed batch to host memory.

        Returns:
            dict[str, Any]: "labels" contains N class IDs. For binary models,
                "probabilities" has shape (N,) for class 1 and the configured threshold
                determines the labels. For K classes, multiclass probabilities have
                shape (N, K) in class ID order. A single image retains N = 1.
        """
        return self._predict_image_batches(inputs, self._predict_chunk, batch_size, output_device)

    def _predict_chunk(self, processed_inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict one batch of images already on the model device."""
        with torch.no_grad():
            output = self.model(processed_inputs)
            
            if self.task == MLTaskKeys.MULTICLASS_IMAGE_CLASSIFICATION:
                probs = torch.softmax(output, dim=1)
                labels = torch.argmax(probs, dim=1)
                return {
                    PyTorchInferenceKeys.LABELS: labels,
                    PyTorchInferenceKeys.PROBABILITIES: probs
                }
            
            elif self.task == MLTaskKeys.BINARY_IMAGE_CLASSIFICATION:
                if output.ndim == 2 and output.shape[1] == 1:
                    output = output.squeeze(1)
                    
                probs = torch.sigmoid(output)
                labels = (probs >= self._classification_threshold).int()
                return {
                    PyTorchInferenceKeys.LABELS: labels,       
                    PyTorchInferenceKeys.PROBABILITIES: probs  
                }
            
            else:
                _LOGGER.error(f"Unknown task: {self.task}. Cannot perform prediction.")
                raise ValueError()

    def predict(self, single_input: torch.Tensor) -> dict[str, Any]:
        """Core single-sample prediction method."""
        if not isinstance(single_input, torch.Tensor) or single_input.ndim != 3:
             _LOGGER.error(f"Input for predict() must be a 3D tensor (C, H, W). Got {single_input.ndim}D.")
             raise ValueError()
        
        batched_input = single_input.unsqueeze(0)
        batch_results = self.predict_batch(batched_input)

        single_results = {key: value[0] for key, value in batch_results.items()}
        return single_results

    def predict_batch_numpy(self, inputs: Union[torch.Tensor, list[torch.Tensor]],
                            batch_size: int = 2) -> dict[str, Any]:
        """Classify images in order and collect each batch on the CPU.

        Args:
            inputs (torch.Tensor | list[torch.Tensor]): A preprocessed image of
                shape (C, H, W), a batch of shape (N, C, H, W), or a nonempty
                list of equally shaped image tensors.
            batch_size (int): Positive maximum images per forward pass. Defaults to 2.

        Returns:
            dict[str, Any]: NumPy "labels" of shape (N,) and "probabilities" of
                shape (N,) for binary classification or (N, K) for K classes. A class
                map also supplies a list of "label_names" in input order.
        """
        tensor_results = self.predict_batch(inputs, batch_size=batch_size, output_device="cpu")
        numpy_results = {key: value.numpy() for key, value in tensor_results.items()}
        
        if self._idx_to_class and PyTorchInferenceKeys.LABELS in numpy_results:
            int_labels = numpy_results[PyTorchInferenceKeys.LABELS]
            numpy_results[PyTorchInferenceKeys.LABEL_NAMES] = [
                self._idx_to_class.get(label_id, "Unknown")
                for label_id in int_labels
            ]
        
        return numpy_results

    def predict_numpy(self, single_input: torch.Tensor) -> dict[str, Any]:
        """Convenience wrapper for predict that returns NumPy arrays/scalars."""
        tensor_results = self.predict(single_input)
        
        int_label = tensor_results[PyTorchInferenceKeys.LABELS].item()
        label_name = "Unknown"
        if self._idx_to_class:
            label_name = self._idx_to_class.get(int_label, "Unknown")

        return {
            PyTorchInferenceKeys.LABELS: int_label,
            PyTorchInferenceKeys.LABEL_NAMES: label_name,
            PyTorchInferenceKeys.PROBABILITIES: tensor_results[PyTorchInferenceKeys.PROBABILITIES].cpu().numpy()
        }

    def _create_overlapped_image(self, original_image: Image.Image, predictions: dict[str, Any]) -> Image.Image:
        """
        Draws the predicted class and its probability on the original image.

        For binary classification, the stored probability represents class 1.
        Displays its complement when the predicted label is class 0, without
        changing the prediction dictionary or the classification threshold.
        """
        result_image = original_image.copy()
        draw = ImageDraw.Draw(result_image)
        
        label_id = predictions.get(PyTorchInferenceKeys.LABELS, -1)
        label_name = predictions.get(PyTorchInferenceKeys.LABEL_NAMES, "Unknown")
        prob = predictions.get(PyTorchInferenceKeys.PROBABILITIES, 0.0)
        
        if isinstance(prob, np.ndarray):
            prob_val = float(np.max(prob)) if self.task == MLTaskKeys.MULTICLASS_IMAGE_CLASSIFICATION else float(prob)
        else:
            prob_val = float(prob)
            
        if self.task == MLTaskKeys.BINARY_IMAGE_CLASSIFICATION and label_id == 0:
            prob_val = 1.0 - prob_val

        text = f"{label_name} ({prob_val:.2f})"
        
        # Fetch color from initialized map, fallback to a random color if missing
        color = self._color_map.get(label_id, tuple(np.random.randint(0, 255, 3).tolist()))
        
        # Simple text bounding box for readability
        text_bbox = draw.textbbox((10, 10), text)
        
        # Expand bounding box slightly for padding
        padded_bbox = [text_bbox[0] - 5, text_bbox[1] - 5, text_bbox[2] + 5, text_bbox[3] + 5]
        
        # Draw a black background with a colored outline for the text box
        draw.rectangle(padded_bbox, fill="black", outline=color, width=2)
        draw.text((10, 10), text, fill=color)
        
        return result_image

    def predict_from_tiles(self, 
                           tiler: Union[DragonTiler, str, Path],
                           *, 
                           output_dir: Optional[Union[str, Path]] = None,
                           save_overlay: bool = True, 
                           verbose: int = 2) -> dict[str, dict[str, Any]]:
        """
        Reconstructs each original image and predicts one class for that image.

        Args:
            tiler (DragonTiler | str | Path): Tiler instance or saved project/manifest.
                Complete image coverage is required, including original padding metadata.
            output_dir (str | Path | None): New/empty result directory. Defaults to a
                unique directory under the tile project's inference/ directory.
            save_overlay (bool): Saves one <source_id>_overlapped.png per source.
            verbose (int): Verbosity level for logging.

        Returns:
            dict[str, dict[str, Any]]: Source IDs mapped to the usual labels,
                label_names and probabilities. Predictions and a separate inference
                manifest are saved in last_tiled_output_dir. The tiling manifest
                stays unchanged. There is no voting over tile classifications.

        The reconstructed source passes through the existing classification transform.
        Model input size and memory requirements therefore match whole-image inference.
        """
        tiler, metadata, _ = self._prepare_tile_project(tiler)
        root, run = self._start_tile_run(tiler, metadata, output_dir,
                                       {"aggregation": "reconstruct_then_classify", "save_overlay": save_overlay})
        results = {}
        for source_id in metadata["sources"]:
            with tiler.reconstruct_image(source_id) as source:
                image = self._tile_input_image(source)
                prediction = self._predict_from_pil_raw(image)
                self._save_tile_arrays(root / "sources" / f"{source_id}.npz", prediction)
                entry = {"prediction": f"sources/{source_id}.npz"}
                if save_overlay:
                    # RGB is required for colored labels even for grayscale model inputs.
                    overlay = self._create_overlapped_image(source.convert("RGB"), prediction)
                    overlay.save(root / "sources" / f"{source_id}_overlapped.png")
                    entry["overlay"] = f"sources/{source_id}_overlapped.png"
                run["sources"][source_id] = entry
                results[source_id] = prediction
            self._save_tile_run(root, run)
        run["state"] = "complete"
        self._save_tile_run(root, run)
        if verbose >= 2:
            _LOGGER.info(f"Classified {len(results)} reconstructed images. Results saved to '{root}'.")
        return results
