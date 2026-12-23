import torch
from torch import nn
import numpy as np
from numbers import Real
from pathlib import Path
from typing import Union, Any, Optional
from collections.abc import Callable
from PIL import Image, ImageDraw

from ..ML_finalize_handler import FinalizedFileHandler
from ..inference._batching import _batch_slices, _output_device
from ..vision_utilities._tiling import DragonTiler

from .._core import get_logger
from ..keys._keys import PyTorchInferenceKeys, MLTaskKeys, ObjectDetectionKeys

from ._base_vision_inference import _BaseVisionInferenceHandler


_LOGGER = get_logger("Object Detection Inference")


__all__ = [
    "DragonObjectDetectionInference"
]


def _threshold(value: float, name: str) -> float:
    """Validates a probability threshold and converts NumPy scalars for JSON metadata."""
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= float(value) <= 1:
        _LOGGER.error(f"{name} must be a finite number in [0, 1].")
        raise ValueError()
    return float(value)


class DragonObjectDetectionInference(_BaseVisionInferenceHandler):
    """
    Handles loading a PyTorch vision model's state dictionary and performing inference 
    for object detection tasks.
    """
    _finalized_tasks = (MLTaskKeys.OBJECT_DETECTION,)

    def __init__(self,
                 model: nn.Module,
                 state_dict: Union[str, Path, FinalizedFileHandler],
                 device: str = 'cpu',
                 transform_source: Optional[Union[str, Path, Callable, dict[str, Any]]] = None):
        """
        Initializes the object detection inference handler.
        
        Args:
            model (nn.Module): The PyTorch model architecture.
            state_dict (str | Path | FinalizedFileHandler): Saved model file or loaded FinalizedFile.
            device (str): The device to run inference on ('cpu' or 'cuda').
            transform_source (str | Path | Callable | dict | None):
                - A path to a .json recipe file (str or Path).
                - A pre-built transformation pipeline (Callable).
                - A recipe dictionary, or None to use the recipe stored in a FinalizedFile.
                  For older files without a recipe, call set_transform() before predicting on PIL images.
        """
        super().__init__(model=model, 
                         state_dict=state_dict, 
                         device=device, 
                         task=MLTaskKeys.OBJECT_DETECTION,
                         transform_source=transform_source)

    def _preprocess_batch(self, inputs: Union[np.ndarray, torch.Tensor, list[torch.Tensor]]) -> list[torch.Tensor]:
        """
        Validate a slice of BCHW data or a list of CHW tensors and transfer it to the model.
        """
        if isinstance(inputs, np.ndarray):
            if inputs.dtype.kind != "f":
                _LOGGER.error("Detection requires preprocessed floating-point arrays. Use predict_from_pil() for image data.")
                raise TypeError()
            # NumPy views can have negative strides or read-only storage.
            inputs = torch.from_numpy(np.array(inputs, dtype=np.float32, order="C", copy=True))
        if isinstance(inputs, torch.Tensor):
            inputs = list(inputs)
        if not isinstance(inputs, list) or not inputs:
            _LOGGER.error("Detection requires a nonempty batch of images.")
            raise ValueError()
        for image in inputs:
            if not isinstance(image, torch.Tensor) or image.ndim != 3:
                _LOGGER.error("Each detection image must be a CHW tensor.")
                raise ValueError()
            if image.shape[0] != self.expected_in_channels or min(image.shape[1:]) < 1:
                _LOGGER.error(f"Each detection image requires {self.expected_in_channels} channels and positive height and width.")
                raise ValueError()
            if not image.is_floating_point():
                _LOGGER.error("Detection requires preprocessed floating-point tensors. Use predict_from_pil() for image data.")
                raise TypeError()
        return [t.float().to(self.device) for t in inputs]

    @torch.no_grad()
    def predict_batch(self, inputs: Union[np.ndarray, torch.Tensor, list[torch.Tensor]],
                      batch_size: int = 2,
                      output_device: str | None = None) -> dict[str, Any]:
        """
        Detect objects in input order, keeping each image's detections together.

        Args:
            inputs (np.ndarray | torch.Tensor | list[torch.Tensor]): Preprocessed
                floating-point data of shape (C, H, W) or (N, C, H, W). A nonempty
                list of (C, H, W) tensors may contain images of different sizes.
            batch_size (int): Positive maximum images per forward pass. Defaults to 2.
            output_device (str | None): None keeps tensors on their original device.
                Use "cpu" to offload all detection tensors after each batch.

        Returns:
            dict[str, Any]: "predictions" contains one dictionary per image, even
                for zero detections. For D detections, "boxes" has shape (D, 4) with
                (x1, y1, x2, y2) coordinates in input image pixels. Integer "labels"
                and confidence "scores" have shape (D,). Extra model fields are retained.
        """
        device = _output_device(output_device)
        if isinstance(inputs, (np.ndarray, torch.Tensor)) and inputs.ndim == 3:
            inputs = inputs[None, ...]
        elif not isinstance(inputs, list) and not (isinstance(inputs, (np.ndarray, torch.Tensor)) and inputs.ndim == 4):
            message = "Expected CHW or BCHW input or a list of CHW tensors for detection."
            _LOGGER.error(message)
            raise ValueError(message)

        predictions: list[dict[str, Any]] = []
        as_tuple = False
        for rows in _batch_slices(len(inputs), batch_size):
            batch = self._predict_chunk(inputs[rows])
            as_tuple = isinstance(batch, tuple)
            if device is None:
                predictions.extend(batch)
            else:
                predictions.extend(
                    {key: value.to(device) if isinstance(value, torch.Tensor) else value
                     for key, value in image.items()}
                    for image in batch
                )
            del batch
        return {PyTorchInferenceKeys.PREDICTIONS: tuple(predictions) if as_tuple else predictions}

    def _predict_chunk(self, inputs: Union[np.ndarray, torch.Tensor, list[torch.Tensor]]
                       ) -> list[dict[str, Any]] | tuple[dict[str, Any], ...]:
        """Validate a detector's variable-length outputs before collecting the next batch."""
        processed_inputs = self._preprocess_batch(inputs)
        
        output = self.model(processed_inputs)
            
        if not isinstance(output, (list, tuple)) or len(output) != len(processed_inputs):
            _LOGGER.error("The detector must return one prediction dictionary per input image.")
            raise ValueError()
        for prediction in output:
            if not isinstance(prediction, dict) or not all(
                isinstance(prediction.get(key), torch.Tensor)
                for key in (ObjectDetectionKeys.BOXES, ObjectDetectionKeys.LABELS, ObjectDetectionKeys.SCORES)
            ):
                _LOGGER.error("A detection prediction must contain tensors for boxes, labels and scores.")
                raise ValueError()
            boxes = prediction[ObjectDetectionKeys.BOXES]
            labels = prediction[ObjectDetectionKeys.LABELS]
            scores = prediction[ObjectDetectionKeys.SCORES]
            if boxes.ndim != 2 or boxes.shape[1] != 4 or labels.shape != (len(boxes),) or scores.shape != (len(boxes),):
                _LOGGER.error("Detection boxes must have shape (N, 4), with one label and score per box.")
                raise ValueError()
            if labels.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64) or not scores.is_floating_point():
                _LOGGER.error("Detection labels must be integers and scores must be floating-point probabilities.")
                raise ValueError()
        return output

    def predict(self, single_input: Union[np.ndarray, torch.Tensor]) -> dict[str, Any]:
        """
        Core single-sample prediction method.
        
        Args:
            single_input (np.ndarray | torch.Tensor): A preprocessed floating-point image (C, H, W).
        Returns:
            dict[str, Any]: A dictionary containing predicted bounding boxes, labels, and scores for the single input.
        """
        if not isinstance(single_input, (np.ndarray, torch.Tensor)) or single_input.ndim != 3:
            _LOGGER.error("Input for predict() must be a floating-point array or tensor with shape (C, H, W).")
            raise ValueError()

        batch_results = self.predict_batch(single_input)

        return batch_results[PyTorchInferenceKeys.PREDICTIONS][0]

    def predict_batch_numpy(self, inputs: Union[np.ndarray, torch.Tensor, list[torch.Tensor]],
                            batch_size: int = 2) -> dict[str, Any]:
        """
        Collect each batch of detections on the CPU and return NumPy arrays.

        Args:
            inputs (np.ndarray | torch.Tensor | list[torch.Tensor]): Preprocessed
                floating-point data of shape (C, H, W) or (N, C, H, W), or a
                nonempty list of (C, H, W) tensors with potentially different sizes.
            batch_size (int): Positive maximum images per forward pass. Defaults to 2.

        Returns:
            dict[str, Any]: "predictions" is a list of dictionaries in input order.
                Each contains "boxes" of shape (D, 4) in input pixel coordinates and
                "labels" and "scores" of shape (D,), where D can be zero. Extra tensor
                fields are also converted to arrays. Bfloat16 values become float32.
        """
        tensor_results = self.predict_batch(inputs, batch_size=batch_size, output_device="cpu")
        
        numpy_results = [self._numpy_detection(pred) for pred in tensor_results[PyTorchInferenceKeys.PREDICTIONS]]
        return {PyTorchInferenceKeys.PREDICTIONS: numpy_results}

    def predict_numpy(self, single_input: Union[np.ndarray, torch.Tensor]) -> dict[str, Any]:
        """
        Convenience wrapper for predict that returns NumPy arrays.
        
        Args:
            single_input (np.ndarray | torch.Tensor): A preprocessed floating-point image (C, H, W).
        Returns:
            dict[str, Any]: A dictionary containing predicted bounding boxes, labels, and scores as NumPy arrays for the single input.
        """
        return self._numpy_detection(self.predict(single_input))

    @staticmethod
    def _numpy_detection(prediction: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
        """Keeps native tensor fields and promotes bfloat16 outputs for NumPy."""
        arrays = {}
        for key, value in prediction.items():
            tensor = value.detach().cpu()
            arrays[key] = (tensor.float() if tensor.dtype == torch.bfloat16 else tensor).numpy()
        return arrays
    
    def _restore_detections(self, raw: dict[str, Any], operations: list[dict[str, Any]],
                            bounds: tuple[int, int, int, int], score_threshold: float = 0.0
                            ) -> tuple[dict[str, Any], np.ndarray]:
        """Restores xyxy boxes and selects detections inside the valid source rectangle."""
        boxes = self._restore_tile_boxes(raw[ObjectDetectionKeys.BOXES], operations)
        labels = np.asarray(raw[ObjectDetectionKeys.LABELS])
        scores = np.asarray(raw[ObjectDetectionKeys.SCORES])
        if np.any(labels < 1):
            _LOGGER.error("Detection labels must be positive foreground class IDs. Zero is reserved for background.")
            raise ValueError()
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            _LOGGER.error("Detection scores must be finite probabilities in [0, 1].")
            raise ValueError()
        x0, y0, x1, y1 = bounds
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], x0, x1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], y0, y1)
        selected = np.flatnonzero((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
                                  & (scores >= score_threshold))
        result = {ObjectDetectionKeys.BOXES: boxes[selected], ObjectDetectionKeys.LABELS: labels[selected],
                  ObjectDetectionKeys.SCORES: scores[selected]}
        return result, selected

    def predict_from_pil(self, image: Image.Image) -> tuple[Image.Image, dict[str, Any]]:
        """
        Predicts objects in an image using the configured inference transformation.

        Args:
            image (Image.Image): Original PIL image. The saved channel count selects
                grayscale, RGB or RGBA input. Spatial transformations require geometry adapters.

        Returns:
            tuple[Image.Image, dict[str, Any]]: RGB overlay and source-coordinate xyxy
                boxes, numeric labels, scores and label names. Boxes are clipped to the
                original image and detections entirely outside it are discarded. Use
                predict_numpy() to access extra model fields in model-input coordinates.
        """
        pixels = self._tile_input_image(image)
        tensor, operations = self._transform_spatial_tile(pixels)
        result, _ = self._restore_detections(self.predict_numpy(tensor), operations,
                                             (0, 0, image.width, image.height))
        names = self._idx_to_class or {}
        result[PyTorchInferenceKeys.LABEL_NAMES] = [
            names.get(int(label), str(label)) for label in result[ObjectDetectionKeys.LABELS]
        ]
        return self._create_overlapped_image(pixels, result), result

    def _create_overlapped_image(self, original_image: Image.Image, predictions: dict[str, Any]) -> Image.Image:
        """Draws each source-coordinate detection with its class name and score."""
        result_image = original_image.convert("RGB")
        draw = ImageDraw.Draw(result_image)
        names = self._idx_to_class or {}
        for box, label, score in zip(predictions[ObjectDetectionKeys.BOXES], predictions[ObjectDetectionKeys.LABELS],
                                     predictions[ObjectDetectionKeys.SCORES], strict=True):
            label_id = int(label)
            color = self._color_map.get(label_id, (255, 0, 0))
            # PIL rectangles include the last pixel, while detection boxes use exclusive upper bounds.
            x0, y0 = np.floor(box[:2]).astype(int).tolist()
            x1, y1 = (np.ceil(box[2:]).astype(int) - 1).tolist()
            draw.rectangle((x0, y0, x1, y1), outline=color, width=3)
            draw.text((x0, max(0, y0 - 15)), f"{names.get(label_id, str(label_id))}: {score:.2f}", fill=color)
        return result_image

    @staticmethod
    def _class_aware_nms(boxes: np.ndarray, labels: np.ndarray, scores: np.ndarray,
                         threshold: Optional[float]) -> np.ndarray:
        """Returns stable score-ordered indices; suppression compares only equal classes."""
        order = np.argsort(-scores, kind="stable")
        if threshold is None:
            return order
        kept = []
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        while order.size:
            current = order[0]
            kept.append(current)
            remaining = order[1:]
            left_top = np.maximum(boxes[current, :2], boxes[remaining, :2])
            right_bottom = np.minimum(boxes[current, 2:], boxes[remaining, 2:])
            size = np.maximum(0, right_bottom - left_top)
            intersection = size[:, 0] * size[:, 1]
            union = areas[current] + areas[remaining] - intersection
            iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
            order = remaining[~((labels[remaining] == labels[current]) & (iou > threshold))]
        return np.asarray(kept, dtype=np.int64)

    def predict_from_tiles(self, 
                           tiler: Union[DragonTiler, str, Path],
                           *, 
                           output_dir: Optional[Union[str, Path]] = None,
                           score_threshold: float = 0.0, 
                           nms_iou_threshold: Optional[float] = 0.5,
                           save_overlay: bool = True, 
                           save_tile_overlays: bool = False,
                           save_tile_predictions: bool = True, verbose: int = 2) -> dict[str, dict[str, Any]]:
        """
        Detects objects per tile and returns boxes in original-image coordinates.

        Args:
            tiler (DragonTiler | str | Path): Tiler instance or project/manifest path.
                Complete source coverage is required.
            output_dir (str | Path | None): New/empty directory; defaults to a unique
                inference/ directory within the tile project.
            score_threshold (float): Minimum retained detection score in [0, 1].
            nms_iou_threshold (float | None): Class-aware suppression threshold in
                [0, 1]. None preserves all valid detections, including duplicates.
            save_overlay (bool): Saves full-source images with '_overlapped.png'.
            save_tile_overlays (bool): Also saves overlays aligned to the raw tiles.
            save_tile_predictions (bool): Saves all original model output fields per
                tile, with transform geometry in the separate inference manifest.
            verbose (int): Verbosity level for logging.

        Returns:
            dict[str, dict[str, Any]]: Source IDs mapped to boxes (N, 4), labels (N),
                scores (N), tile_ids (N) and tile_detection_indices (N). Box coordinates
                use absolute xyxy pixels with exclusive right/bottom boundaries.
                Saved merged arrays and metadata are in last_tiled_output_dir.

        Supported resize/pad/flip operations are inverted before boxes are clipped
        to valid tile content and shifted into the source image. Boxes wholly in
        padding are discarded. NMS reduces overlap duplicates but cannot guarantee
        joining objects split across a tile boundary; overlap should suit object size.
        Extra model fields (e.g. keypoints) remain available from raw tile archives
        and tensor predictions in their original model-input coordinates.
        """
        score_threshold = _threshold(score_threshold, "score_threshold")
        if nms_iou_threshold is not None:
            nms_iou_threshold = _threshold(nms_iou_threshold, "nms_iou_threshold")
        tiler, metadata, entries = self._prepare_tile_project(tiler)
        root, run = self._start_tile_run(tiler, metadata, output_dir,
                                       {"aggregation": "class_aware_nms", "score_threshold": score_threshold,
                                        "nms_iou_threshold": nms_iou_threshold, "save_overlay": save_overlay,
                                        "save_tile_overlays": save_tile_overlays, "save_tile_predictions": save_tile_predictions})
        results = {}
        for source_id in metadata["sources"]:
            all_boxes, all_labels, all_scores, all_tiles, all_indices = [], [], [], [], []
            for tile_id, record in entries[source_id]:
                with Image.open(tiler.project_dir / record["image_path"]) as source_tile:
                    image = self._tile_input_image(source_tile)
                tensor, operations = self._transform_spatial_tile(image)
                raw = self.predict_numpy(tensor)
                x0, y0, x1, y1 = record["valid_box_xyxy"]
                detection, selected = self._restore_detections(raw, operations, (x0, y0, x1, y1), score_threshold)
                entry = {"transformed_size_wh": [tensor.shape[-1], tensor.shape[-2]], "operations": operations}
                if save_tile_predictions:
                    self._save_tile_arrays(root / "tiles" / f"{tile_id}.npz", raw)
                    entry["raw_prediction"] = f"tiles/{tile_id}.npz"
                if save_tile_overlays:
                    overlay = self._create_overlapped_image(image, detection)
                    overlay.save(root / "tiles" / f"{tile_id}_overlapped.png")
                    entry["overlay"] = f"tiles/{tile_id}_overlapped.png"
                left, top, _, _ = record["source_box_xyxy"]
                shifted = detection[ObjectDetectionKeys.BOXES] + np.asarray([left - x0, top - y0] * 2, dtype=np.float32)
                all_boxes.append(shifted)
                all_labels.append(detection[ObjectDetectionKeys.LABELS])
                all_scores.append(detection[ObjectDetectionKeys.SCORES])
                all_tiles.extend([tile_id] * len(selected))
                all_indices.append(selected)
                run["tiles"][tile_id] = entry
            boxes = np.concatenate(all_boxes, axis=0)
            labels = np.concatenate(all_labels)
            scores = np.concatenate(all_scores)
            keep = self._class_aware_nms(boxes, labels, scores, nms_iou_threshold)
            prediction = {ObjectDetectionKeys.BOXES: boxes[keep], ObjectDetectionKeys.LABELS: labels[keep],
                          ObjectDetectionKeys.SCORES: scores[keep], "tile_ids": np.asarray(all_tiles, dtype=str)[keep],
                          "tile_detection_indices": np.concatenate(all_indices)[keep]}
            self._save_tile_arrays(root / "sources" / f"{source_id}.npz", prediction)
            entry = {"prediction": f"sources/{source_id}.npz"}
            if save_overlay:
                with tiler.reconstruct_image(source_id) as image:
                    overlay = self._create_overlapped_image(image, prediction)
                    overlay.save(root / "sources" / f"{source_id}_overlapped.png")
                entry["overlay"] = f"sources/{source_id}_overlapped.png"
            run["sources"][source_id] = entry
            results[source_id] = prediction
            self._save_tile_run(root, run)
        run["state"] = "complete"
        self._save_tile_run(root, run)
        if verbose >= 2:
            _LOGGER.info(f"Detected objects in {len(results)} source images. Results saved to '{root}'.")
        return results
