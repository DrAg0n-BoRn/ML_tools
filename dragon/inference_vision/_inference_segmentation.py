import torch
from torch import nn
import numpy as np
from pathlib import Path
from typing import Union, Literal, Any, Optional
from collections.abc import Callable
from PIL import Image

from ..ML_finalize_handler import FinalizedFileHandler
from ..vision_utilities._tiling import DragonTiler

from .._core import get_logger
from ..keys._keys import PyTorchInferenceKeys, MLTaskKeys

from ._base_vision_inference import _BaseVisionInferenceHandler


_LOGGER = get_logger("Segmentation Inference")


__all__ = [
    "DragonSegmentationInference"
]


class DragonSegmentationInference(_BaseVisionInferenceHandler):
    """
    Handles loading a PyTorch vision model's state dictionary and performing inference 
    for image segmentation tasks.
    """
    _finalized_tasks = (MLTaskKeys.BINARY_SEGMENTATION, MLTaskKeys.MULTICLASS_SEGMENTATION,)

    def __init__(self,
                 model: nn.Module,
                 state_dict: Union[str, Path, FinalizedFileHandler],
                 task: Optional[Literal["binary segmentation", "multiclass segmentation"]] = None,
                 device: str = 'cpu',
                 transform_source: Optional[Union[str, Path, Callable]] = None):
        """
        Initializes the segmentation inference handler.
        
        Args:
            model (nn.Module): The PyTorch model architecture.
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
                         device=device, 
                         task=task,
                         transform_source=transform_source)

        # --- Validate Task ---
        valid_tasks = [
            MLTaskKeys.BINARY_SEGMENTATION, 
            MLTaskKeys.MULTICLASS_SEGMENTATION
        ]
        
        if self.task not in valid_tasks:
            _LOGGER.error(f"'task' recognized as '{self.task}', but this handler only supports: {valid_tasks}.")
            raise ValueError()

    def predict_batch(self, inputs: Union[torch.Tensor, list[torch.Tensor]],
                      batch_size: int = 2,
                      output_device: str | None = None) -> dict[str, Any]:
        """Predict pixel labels and probabilities for preprocessed images in order.

        Args:
            inputs (torch.Tensor | list[torch.Tensor]): A single image of shape
                (C, H, W), a batch of shape (N, C, H, W), or a nonempty list
                of equally shaped image tensors. Apply the model's transforms first.
            batch_size (int): Positive maximum images per forward pass. Defaults to 2.
            output_device (str | None): None keeps masks and probability maps on
                the model device. Use "cpu" to offload each completed batch.

        Returns:
            dict[str, Any]: For binary segmentation, "labels" and "probabilities"
                retain the model output shape, typically (N, 1, H, W). The configured
                threshold determines the mask. For K classes, multiclass "probabilities"
                has shape (N, K, H, W) and "labels" has shape (N, H, W). H and W refer
                to the output resolution. A single image retains N = 1.
        """
        return self._predict_image_batches(inputs, self._predict_chunk, batch_size, output_device)

    def _predict_chunk(self, processed_inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict one batch of images already on the model device."""
        with torch.no_grad():
            output = self.model(processed_inputs)
            
            if self.task == MLTaskKeys.BINARY_SEGMENTATION:
                probs = torch.sigmoid(output)
                labels = (probs >= self._classification_threshold).int()
                return {
                    PyTorchInferenceKeys.LABELS: labels,       
                    PyTorchInferenceKeys.PROBABILITIES: probs  
                }
                
            elif self.task == MLTaskKeys.MULTICLASS_SEGMENTATION:
                probs = torch.softmax(output, dim=1)
                labels = torch.argmax(probs, dim=1)
                return {
                    PyTorchInferenceKeys.LABELS: labels,
                    PyTorchInferenceKeys.PROBABILITIES: probs
                }
            
            else:
                _LOGGER.error(f"Unknown task: {self.task}")
                raise ValueError()

    def predict(self, single_input: torch.Tensor) -> dict[str, Any]:
        """
        Core single-sample prediction method.
        
        Args:
            single_input (torch.Tensor): A single image as a 3D tensor (C, H, W).
        Returns:
            dict[str, Any]: A dictionary containing predicted labels and probabilities for the single input.
        """
        if not isinstance(single_input, torch.Tensor) or single_input.ndim != 3:
             _LOGGER.error(f"Input for predict() must be a 3D tensor (C, H, W). Got {single_input.ndim}D.")
             raise ValueError()
        
        batched_input = single_input.unsqueeze(0)
        batch_results = self.predict_batch(batched_input)

        single_results = {key: value[0] for key, value in batch_results.items()}
        return single_results

    def predict_batch_numpy(self, inputs: Union[torch.Tensor, list[torch.Tensor]],
                            batch_size: int = 2) -> dict[str, Any]:
        """Collect each batch of segmentation masks and probabilities on the CPU.

        Args:
            inputs (torch.Tensor | list[torch.Tensor]): A preprocessed image of
                shape (C, H, W), a batch of shape (N, C, H, W), or a nonempty
                list of equally shaped image tensors.
            batch_size (int): Positive maximum images per forward pass. Defaults to 2.

        Returns:
            dict[str, Any]: NumPy arrays in input order at the model's output
                resolution. Binary "labels" and "probabilities" typically have shape
                (N, 1, H, W). Multiclass "labels" has shape (N, H, W) and
                "probabilities" has shape (N, K, H, W) for K classes.
        """
        tensor_results = self.predict_batch(inputs, batch_size=batch_size, output_device="cpu")
        return {key: value.numpy() for key, value in tensor_results.items()}

    def predict_numpy(self, single_input: torch.Tensor) -> dict[str, Any]:
        """
        Convenience wrapper for predict that returns NumPy arrays.
        
        Args:
            single_input (torch.Tensor): A single image as a 3D tensor (C, H, W).
        Returns:
            dict[str, Any]: A dictionary containing predicted labels and probabilities as NumPy arrays for the single input.
        """
        tensor_results = self.predict(single_input)
        return {
            PyTorchInferenceKeys.LABELS: tensor_results[PyTorchInferenceKeys.LABELS].cpu().numpy(),
            PyTorchInferenceKeys.PROBABILITIES: tensor_results[PyTorchInferenceKeys.PROBABILITIES].cpu().numpy()
        }
        
    def _create_overlapped_image(self, original_image: Image.Image, predictions: dict[str, Any]) -> Image.Image:
        """
        Helper method to create a PIL Image with the predicted mask overlapped on the 
        original image converted to grayscale.
        """
        if PyTorchInferenceKeys.LABELS not in predictions:
            _LOGGER.error(f"Predictions dictionary must contain {PyTorchInferenceKeys.LABELS} to generate an overlapped image.")
            return original_image
            
        mask = predictions[PyTorchInferenceKeys.LABELS]
        
        # Ensure mask is 2D (H, W). Binary segmentation might return (1, H, W)
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask.squeeze(0)

        # Resize mask back to original image size
        mask_pil = Image.fromarray(mask.astype(np.int32))
        mask_pil = mask_pil.resize(original_image.size, Image.Resampling.NEAREST)
        mask_resized = np.array(mask_pil)

        # Convert base image to grayscale, then to RGBA for blending
        base_img = original_image.convert("L").convert("RGBA")
        
        # Initialize an empty transparent overlay
        overlay = np.zeros((original_image.size[1], original_image.size[0], 4), dtype=np.uint8)
        
        if self.task == MLTaskKeys.BINARY_SEGMENTATION:
            # Red overlay for positive class
            overlay[mask_resized == 1] = [255, 0, 0, 128]
        else:
            unique_labels = np.unique(mask_resized)
            for label in unique_labels:
                if label == 0:
                    continue
                
                # Fetch color from centralized map, fallback if missing, and append alpha
                base_color = self._color_map.get(label, tuple(np.random.randint(0, 255, 3).tolist()))
                color = list(base_color) + [128]
                overlay[mask_resized == label] = color
                
        overlay_img = Image.fromarray(overlay, mode="RGBA")
        
        # Alpha composite and convert back to RGB
        return Image.alpha_composite(base_img, overlay_img).convert("RGB") 
    
    def _count_pixels(self, mask: np.ndarray) -> dict[str, int]:
        """
        Counts the number of pixels for each class in the segmentation mask.
        
        Args:
            mask (np.ndarray): A 2D array representing the segmentation mask.
        Returns:
            dict[str, int]: A dictionary mapping class labels to their respective pixel counts.
        """
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask.squeeze(0)
            
        if mask.ndim != 2:
            _LOGGER.error(f"Mask must be a 2D array for pixel counting. Got {mask.ndim}D.")
            raise ValueError()
        
        # pixel values per class 
        unique, counts = np.unique(mask, return_counts=True)
        pixel_counts: dict[str, int] = {}
        
        for label, count in zip(unique, counts):
            class_name = self._idx_to_class.get(int(label), f"Class_{int(label)}") if self._idx_to_class else f"Class_{int(label)}"
            pixel_counts[class_name] = int(count)
            
        return pixel_counts
    
    def predict_count_pixels_from_file(self, image_path: Union[str, Path], verbose: int = 2) -> dict[str, int]:
        """
        Predicts the segmentation mask for a single image file and counts the number of pixels for each class.
        
        Args:
            image_path (Union[str, Path]): The path to the image file.
            verbose (int): The verbosity level for logging.
            
        Returns:
            dict[str, int]: A dictionary mapping class labels to their respective pixel counts in the image
        """
        
        results = self.predict_from_file(image_path=image_path, 
                                        save_overlay=False,
                                        verbose=verbose)
        
        mask = results[PyTorchInferenceKeys.LABELS]
        
        # count pixels per class
        pixel_counts = self._count_pixels(mask)
        
        if verbose >= 3:
            _LOGGER.info(f"Pixel counts for '{image_path}': {pixel_counts}")
            
        return pixel_counts
    
    def predict_count_pixels_from_tiled_directory(self, 
                                                  directory_path: Union[str, Path],
                                                  valid_extensions: Optional[list[str]] = None,
                                                  verbose: int = 2) -> dict[str, int]:
        """
        Counts fused source pixels from a DragonTiler project, excluding overlap/padding.

        Args:
            directory_path (str | Path): Project directory, manifest path, or its images/
                directory. A geometry manifest is now required; legacy filename-only
                tile folders cannot identify padding or duplicate source pixels.
            valid_extensions (list[str] | None): Retained for call compatibility. When
                supplied, raises an error: the manifest must determine the complete tile set.
            verbose (int): Verbosity level for logging.

        Returns:
            dict[str, int]: Class counts summed over all reconstructed source masks.
                Use predict_count_pixels_from_tiles() to retain per-source counts.
        """
        if valid_extensions is not None:
            _LOGGER.error("Do not filter manifest-managed tiles by extension; complete coverage is required.")
            raise ValueError()
        path = Path(directory_path).expanduser().resolve()
        if path.name == "images" and (path.parent / DragonTiler.MANIFEST_FILENAME).is_file():
            path = path.parent
        counts = self.predict_count_pixels_from_tiles(path, verbose=verbose)
        total = {}
        for source_counts in counts.values():
            for class_name, count in source_counts.items():
                total[class_name] = total.get(class_name, 0) + count
        return total

    def _labels_from_probabilities(self, probabilities: np.ndarray) -> np.ndarray:
        if self.task == MLTaskKeys.BINARY_SEGMENTATION:
            if probabilities.shape[0] != 1:
                _LOGGER.error("Binary segmentation must return one probability channel.")
                raise ValueError()
            return (probabilities[0] >= self._classification_threshold).astype(np.int64)
        return probabilities.argmax(axis=0).astype(np.int64)

    def predict_from_tiles(self,
                           tiler: Union[DragonTiler, str, Path],
                           *, 
                           output_dir: Optional[Union[str, Path]] = None,
                           save_overlay: bool = True, 
                           save_tile_overlays: bool = False,
                           save_tile_predictions: bool = True, 
                           verbose: int = 2) -> dict[str, dict[str, Any]]:
        """
        Predicts tiles and fuses probabilities in each original image's coordinates.

        Args:
            tiler (DragonTiler | str | Path): Tiler instance or project/manifest path.
                Complete source coverage is required; dropped-mask holes raise an error.
            output_dir (str | Path | None): New/empty result directory; defaults to a
                unique inference/ directory inside the tile project.
            save_overlay (bool): Saves full-source images with '_overlapped.png'.
            save_tile_overlays (bool): Also saves overlays in original tile coordinates.
            save_tile_predictions (bool): Saves raw model-grid labels/probabilities
                per tile, together with the applied geometry in the inference manifest.
            verbose (int): Verbosity level for logging.

        Returns:
            dict[str, dict[str, Any]]: Source IDs mapped to labels (H, W) and
                probabilities (C, H, W), including C=1 for binary tasks. Arrays are
                read-only NumPy memory maps backed by last_tiled_output_dir. Copy an
                array before modifying it; retain that directory while using results.

        Probabilities are restored through supported resize/padding/flip transforms,
        cropped to valid pixels and averaged uniformly over overlapping tiles. Labels
        are computed only after fusion. Padding never contributes to the result.
        Crops and opaque transforms raise an error instead of guessing their geometry.
        Disk-backed accumulation limits RAM usage; full-image overlays still need RAM.
        Tiling metadata is unchanged; inference metadata/results live separately.
        """
        from tempfile import TemporaryDirectory

        tiler, metadata, entries = self._prepare_tile_project(tiler)
        root, run = self._start_tile_run(tiler, metadata, output_dir,
                                       {"aggregation": "mean_probabilities", "save_overlay": save_overlay,
                                        "save_tile_overlays": save_tile_overlays,
                                        "save_tile_predictions": save_tile_predictions})
        results = {}
        for source_id, source in metadata["sources"].items():
            width, height = source["size_wh"]
            probability_path = root / "sources" / f"{source_id}_probabilities.npy"
            label_path = root / "sources" / f"{source_id}_labels.npy"
            probabilities = None
            with TemporaryDirectory(prefix="coverage_", dir=root) as scratch:
                coverage = np.lib.format.open_memmap(Path(scratch) / "coverage.npy", mode="w+", dtype=np.uint32, shape=(height, width))
                coverage[:] = 0
                for tile_id, record in entries[source_id]:
                    with Image.open(tiler.project_dir / record["image_path"]) as source_tile:
                        image = self._tile_input_image(source_tile)
                    tensor, operations = self._transform_spatial_tile(image)
                    raw = self.predict_numpy(tensor)
                    restored = self._restore_tile_probabilities(raw[PyTorchInferenceKeys.PROBABILITIES],
                                                               (tensor.shape[-1], tensor.shape[-2]), operations)
                    window = metadata["config"]["window_size"]
                    if restored.shape[1:] != (window, window) or np.any((restored < 0) | (restored > 1)):
                        _LOGGER.error("Restored tile probabilities have invalid dimensions or values.")
                        raise ValueError()
                    if self.task == MLTaskKeys.BINARY_SEGMENTATION and restored.shape[0] != 1:
                        _LOGGER.error("Binary segmentation must return one probability channel.")
                        raise ValueError()
                    if probabilities is None:
                        probabilities = np.lib.format.open_memmap(probability_path, mode="w+", dtype=np.float32,
                                                                 shape=(restored.shape[0], height, width))
                        probabilities[:] = 0
                    if probabilities.shape[0] != restored.shape[0]:
                        _LOGGER.error("Probability channel count changed between tiles.")
                        raise ValueError()
                    left, top, right, bottom = record["source_box_xyxy"]
                    x0, y0, x1, y1 = record["valid_box_xyxy"]
                    probabilities[:, top:bottom, left:right] += restored[:, y0:y1, x0:x1]
                    coverage[top:bottom, left:right] += 1
                    entry = {"transformed_size_wh": [tensor.shape[-1], tensor.shape[-2]], "operations": operations}
                    if save_tile_predictions:
                        self._save_tile_arrays(root / "tiles" / f"{tile_id}.npz", raw)
                        entry["raw_prediction"] = f"tiles/{tile_id}.npz"
                    if save_tile_overlays:
                        overlay = self._create_overlapped_image(image, {PyTorchInferenceKeys.LABELS: self._labels_from_probabilities(restored)})
                        overlay.save(root / "tiles" / f"{tile_id}_overlapped.png")
                        entry["overlay"] = f"tiles/{tile_id}_overlapped.png"
                    run["tiles"][tile_id] = entry
                if probabilities is None:
                    _LOGGER.error(f"No prediction tiles are available for '{source_id}'.")
                    raise ValueError()
                labels = np.lib.format.open_memmap(label_path, mode="w+", dtype=np.int64, shape=(height, width))
                for row in range(0, height, 256):
                    counts = coverage[row:row + 256]
                    if np.any(counts == 0):
                        _LOGGER.error(f"Uncovered source pixels in '{source_id}'.")
                        raise ValueError()
                    block = probabilities[:, row:row + 256]
                    block /= counts[None]
                    labels[row:row + 256] = self._labels_from_probabilities(block)
                    del counts, block
                labels.flush()
                probabilities.flush()
                # Close the temporary memory map before its directory is removed (Windows).
                del coverage
            del labels, probabilities
            prediction = {PyTorchInferenceKeys.LABELS: np.load(label_path, mmap_mode="r", allow_pickle=False),
                          PyTorchInferenceKeys.PROBABILITIES: np.load(probability_path, mmap_mode="r", allow_pickle=False)}
            entry = {"labels": f"sources/{source_id}_labels.npy", "probabilities": f"sources/{source_id}_probabilities.npy"}
            if save_overlay:
                with tiler.reconstruct_image(source_id) as image:
                    overlay = self._create_overlapped_image(image, prediction)
                    overlay.save(root / "sources" / f"{source_id}_overlapped.png")
                entry["overlay"] = f"sources/{source_id}_overlapped.png"
            results[source_id] = prediction
            run["sources"][source_id] = entry
            self._save_tile_run(root, run)
        run["state"] = "complete"
        self._save_tile_run(root, run)
        if verbose >= 2:
            _LOGGER.info(f"Segmented {len(results)} source images. Results saved to '{root}'.")
        return results

    def predict_count_pixels_from_tiles(self, tiler, *, output_dir: Optional[Union[str, Path]] = None,
                                        verbose: int = 2) -> dict[str, dict[str, int]]:
        """
        Predicts and counts classes once per original pixel, excluding tile padding.

        Args:
            tiler (DragonTiler | str | Path): Tiler instance or project/manifest path.
            output_dir (str | Path | None): New/empty result directory for fused outputs.
            verbose (int): Verbosity level for logging.

        Returns:
            dict[str, dict[str, int]]: Source IDs mapped to class names and pixel counts.
                Counts are based on fused labels; overlapping pixels are counted once.
        """
        predictions = self.predict_from_tiles(tiler, output_dir=output_dir, save_overlay=False,
                                              save_tile_predictions=False, verbose=verbose)
        return {source_id: self._count_pixels(result[PyTorchInferenceKeys.LABELS])
                for source_id, result in predictions.items()}
