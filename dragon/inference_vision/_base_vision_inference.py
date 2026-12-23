import json
import os
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from torch import nn
import numpy as np
from pathlib import Path
from typing import Union, Optional, Any
from collections.abc import Callable
from PIL import Image
from abc import abstractmethod

from ..vision_transformers._geometry_helpers import (
    apply_transform_with_geometry,
    restore_probabilities,
    restore_boxes,
)

from ..ML_finalize_handler import FinalizedFileHandler
from ..vision_transformers._core_transforms import _load_recipe_and_build_transform, _build_transform_from_recipe
from ..inference._base_inference import _CoreInferenceHandler, _ClassificationMixin
from ..inference._batching import _predict_batches
from ..vision_utilities._tiling import DragonTiler

from .._core import get_logger
from ..keys._keys import VisionKeys, PyTorchCheckpointKeys
from ..path_manager import make_fullpath


_LOGGER = get_logger("Vision Inference")


__all__ = [
    "_BaseVisionInferenceHandler"
]


_VISION_PALETTE_50 = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
    (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0),
    (170, 255, 195), (128, 128, 0), (255, 215, 180), (0, 0, 128), (128, 128, 128),
    (255, 100, 100), (100, 255, 100), (100, 100, 255), (255, 255, 100), (255, 100, 255),
    (100, 255, 255), (150, 50, 50), (50, 150, 50), (50, 50, 150), (150, 150, 50),
    (150, 50, 150), (50, 150, 150), (200, 100, 50), (50, 200, 100), (100, 50, 200),
    (200, 50, 100), (100, 200, 50), (50, 100, 200), (255, 150, 0), (0, 255, 150),
    (150, 0, 255), (255, 0, 150), (150, 255, 0), (0, 150, 255), (100, 0, 0),
    (0, 100, 0), (0, 0, 100), (100, 100, 0), (100, 0, 100), (0, 100, 100)
]


class _BaseVisionInferenceHandler(_CoreInferenceHandler, _ClassificationMixin):
    """
    Abstract base class for PyTorch vision inference handlers.
    Manages image transformations, directory loading, and file predictions.
    """
    def __init__(self,
                 model: nn.Module,
                 state_dict: Union[str, Path, FinalizedFileHandler],
                 device: str = 'cpu',
                 task: Optional[str] = None,
                 transform_source: Optional[Union[str, Path, Callable, dict[str, Any]]] = None):
        
        # 1. Initialize Universal Core
        _CoreInferenceHandler.__init__(self, model=model, state_dict=state_dict, device=device, task=task)
        
        # 2. Initialize Classification Mixin and load cleanly typed metadata
        _ClassificationMixin.__init__(self)
        self._load_classification_metadata(self._file_handler.parse_classification_metadata())

        self._transform: Optional[Callable] = None
        self._is_transformed: bool = False
        
        # --- Model specific channels ---
        self.expected_in_channels: int = 3
        if hasattr(model, 'in_channels'):
            self.expected_in_channels = model.in_channels # type: ignore
            _LOGGER.info(f"Model expects {self.expected_in_channels} input channels.")
        elif not self._file_handler.is_bundle:
            _LOGGER.warning("Could not determine 'in_channels' from model. Defaulting to 3 (RGB). Modify with '.expected_in_channels'.")
        
        if self._file_handler.is_bundle:
            bundle = self._file_handler.bundle
            saved_channels = bundle[PyTorchCheckpointKeys.IN_CHANNELS]
            if hasattr(model, 'in_channels') and model.in_channels != saved_channels:
                _LOGGER.error("Model input channels differ from the finalized metadata.")
                raise ValueError()
            self.expected_in_channels = saved_channels
            if transform_source is not None:
                _LOGGER.error("The FinalizedFile contains its inference recipe. Omit transform_source when loading the bundle.")
                raise ValueError()
            transform_source = bundle[PyTorchCheckpointKeys.TRANSFORM_RECIPE]

        if transform_source:
            self.set_transform(transform_source)
            self._is_transformed = True
        
        # Initialize color map for visualization only if not already set
        if not hasattr(self, '_color_map'):
            self._initialize_color_map()
    
    def _predict_image_batches(self, inputs: torch.Tensor | list[torch.Tensor],
                               predict: Callable[[torch.Tensor], dict[str, torch.Tensor]],
                               batch_size: int,
                               output_device: str | None) -> dict[str, torch.Tensor]:
        """Validate dense image inputs and stack only the current slice."""
        if isinstance(inputs, list):
            if not inputs or not all(isinstance(image, torch.Tensor) and image.ndim == 3
                                     and image.shape == inputs[0].shape for image in inputs):
                message = "Expected a nonempty list of CHW tensors with matching shapes."
                _LOGGER.error(message)
                raise ValueError(message)
        elif isinstance(inputs, torch.Tensor) and inputs.ndim == 3:
            inputs = inputs.unsqueeze(0)
        elif not isinstance(inputs, torch.Tensor) or inputs.ndim != 4:
            message = "Expected a CHW or BCHW tensor or a list of CHW tensors."
            _LOGGER.error(message)
            raise ValueError(message)

        def predict_chunk(images: torch.Tensor | list[torch.Tensor]) -> dict[str, torch.Tensor]:
            batch = torch.stack(images) if isinstance(images, list) else images
            return predict(batch.to(device=self.device, dtype=torch.float32))

        return _predict_batches(inputs, predict_chunk, batch_size, output_device)

    def _initialize_color_map(self) -> None:
        """Generates and saves a fixed color palette for the labels."""
        self._color_map = {} # Reset and initialize the attribute
        
        if self._idx_to_class is not None and len(self._idx_to_class) > 0:
            all_labels = sorted(list(self._idx_to_class.keys()))
        else:
            # Fallback if no class map is present
            all_labels = list(range(100))
            
        rng = np.random.RandomState(42)
        for i, label in enumerate(all_labels):
            if i < len(_VISION_PALETTE_50):
                self._color_map[label] = _VISION_PALETTE_50[i]
            else:
                self._color_map[label] = tuple(rng.randint(0, 255, 3).tolist())

    def set_class_map(self, class_map: dict[str, int], force_overwrite: bool = False) -> None:
        """
        Sets the class name mapping and regenerates the color palette to match the new labels.
        
        Args:
            class_map (dict[str, int]): Mapping of class names to integer labels.
            force_overwrite (bool): If True, overwrites any existing class map.
        """
        super().set_class_map(class_map, force_overwrite)
        self._initialize_color_map()

    def set_transform(self, transform_source: Union[str, Path, Callable, dict[str, Any]]):
        """
        Sets or updates the inference transformation pipeline.
        """
        if self._is_transformed:
            _LOGGER.warning("Transformations were previously applied. Applying new transformations...")
            
        if isinstance(transform_source, (str, Path)):
            _LOGGER.info(f"Loading transform from recipe file: '{transform_source}'")
            try:
                self._transform = _load_recipe_and_build_transform(transform_source)
            except Exception as e:
                _LOGGER.error(f"Failed to load transform from recipe '{transform_source}': {e}")
                raise
        elif isinstance(transform_source, dict):
            self._transform = _build_transform_from_recipe(transform_source)
        elif isinstance(transform_source, Callable):
            _LOGGER.info("Inference transform has been set from a direct Callable.")
            self._transform = transform_source
        else:
            _LOGGER.error(f"Invalid transform_source type: {type(transform_source)}. Must be str, Path, a recipe dictionary, or Callable.")
            raise TypeError()

    def predict_from_pil(self, image: Image.Image) -> tuple[Image.Image, dict[str, Any]]:
        """
        Applies the stored transform to a single PIL image and returns the overlapped image and prediction results.
        
        Args:
            image (Image.Image): Input PIL image.
        Returns:
            tuple[Image.Image, dict[str, Any]]: A tuple containing the overlapped PIL image and the prediction results as a dictionary.
        """
        results = self._predict_from_pil_raw(image)
        overlapped_image = self._create_overlapped_image(image, results)
        return overlapped_image, results

    def _predict_from_pil_raw(self, image: Image.Image) -> dict[str, Any]:
        """Applies the existing callable transform without requiring an overlay."""
        if self._transform is None:
            _LOGGER.error("Cannot predict from PIL image: No transform has been set. Call .set_transform() or provide transform_source in __init__.")
            raise RuntimeError()

        try:
            transformed_image = self._transform(image)
        except Exception as e:
            _LOGGER.error(f"Error applying transform to PIL image: {e}")
            raise
            
        if not isinstance(transformed_image, torch.Tensor):
            _LOGGER.error("The provided transform did not return a torch.Tensor. Does it include transforms.ToTensor()?")
            raise ValueError()
            
        if transformed_image.ndim != 3:
            _LOGGER.warning(f"Expected transform to output a 3D (C, H, W) tensor, but got {transformed_image.ndim}D. Attempting to proceed.")
            if transformed_image.ndim == 4 and transformed_image.shape[0] == 1:
                transformed_image = transformed_image.squeeze(0)
                _LOGGER.warning("Removed an extra batch dimension.")
            else:
                _LOGGER.error(f"Transform must output a 3D (C, H, W) tensor, got {transformed_image.shape}.")
                raise ValueError()

        return self.predict_numpy(transformed_image)

    def predict_from_file(self, 
                          image_path: Union[str, Path], 
                          save_overlay: bool = True,
                          verbose: int = 2) -> dict[str, Any]:
        """
        Loads a single image from a file, applies the stored transform, and returns the prediction.
        
        Args:
            image_path (Union[str, Path]): Path to the image file.
            save_overlay (bool): If True, saves the overlapped image in the same directory with a suffix.
            verbose (int): Verbosity level for logging.
            
        Returns:
            dict[str, Any]: Dictionary containing prediction results.
        """
        full_path = make_fullpath(image_path, make=False, enforce="file")
        
        try:
            pil_mode: str
            if self.expected_in_channels == 1:
                pil_mode = "L"
            elif self.expected_in_channels == 4:
                pil_mode = "RGBA"
            else:
                if self.expected_in_channels != 3 and verbose >= 1:
                    _LOGGER.warning(f"Model expects {self.expected_in_channels} channels. PIL conversion is limited, defaulting to 3 channels (RGB).")
                pil_mode = "RGB"
                
            image = Image.open(full_path).convert(pil_mode)
        except Exception as e:
            _LOGGER.error(f"Failed to load and convert image from '{image_path}': {e}")
            raise

        overlapped_image, results = self.predict_from_pil(image)
        
        if save_overlay:
            overlay_path = full_path.parent / f"{full_path.stem}{VisionKeys.OVERLAPPED_SUFFIX}"
            try:
                overlapped_image.save(overlay_path)
                if verbose >= 2:
                    _LOGGER.info(f"Saved overlapped image to '{overlay_path}'.")
            except Exception as e:
                _LOGGER.error(f"Failed to save overlapped image to '{overlay_path}': {e}")

        return results
    
    def _iterate_directory_for_images(self, dir_path: Path, valid_extensions: Optional[list[str]] = None) -> list[Path]:
        """
        Private helper method to scan a directory for image files matching the specified extensions.
        
        Excludes files that already have the overlapped suffix to avoid reprocessing.
        """
        if valid_extensions is None:
            valid_extensions = [".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif"]
        
        valid_extensions = [ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in valid_extensions]
        
        found_images = [
            p for p in dir_path.iterdir() 
            if p.is_file() 
            and p.suffix.lower() in valid_extensions
            and not p.name.endswith(VisionKeys.OVERLAPPED_SUFFIX)
        ]
    
        return found_images
    
    def predict_from_directory(
        self, 
        directory_path: Union[str, Path], 
        valid_extensions: Optional[list[str]] = None,
        verbose: int = 2
    ) -> None:
        """
        Scans a directory for images matching the target formats and saves overlapped predictions.
        
        Images that already have the 'overlapped' suffix will be ignored to prevent reprocessing.
        
        Args:
            directory_path (Union[str, Path]): Path to the directory containing images.
            valid_extensions (Optional[list[str]]): List of valid image file extensions. Defaults to common formats.
            verbose (int): Verbosity level for logging.
        """
        dir_path = make_fullpath(directory_path, make=False, enforce="directory")
        
        found_images = self._iterate_directory_for_images(dir_path, valid_extensions)
        
        if not found_images:
            if verbose >= 1:
                _LOGGER.warning(f"No images found in '{dir_path}' matching extensions: {valid_extensions}")
            return
            
        if verbose >= 2:
            _LOGGER.info(f"Found {len(found_images)} images in '{dir_path}'. Processing...")
            
        for img_path in found_images:
            try:
                inner_verbose = 3 if verbose >= 3 else (0 if verbose <= 0 else 1)
                _ = self.predict_from_file(img_path, save_overlay=True, verbose=inner_verbose)
            except Exception as e:
                _LOGGER.error(f"Failed to process image '{img_path.name}': {e}")
            
        if verbose >= 2:
            _LOGGER.info(f"Directory processing completed for '{dir_path}'.")
    
    @staticmethod
    def clear_overlapped_images(directory_path: Union[str, Path], verbose: int = 2) -> None:
        """
        Deletes all files ending with the overlapped suffix in the target directory and its subdirectories.
        
        Args:
            directory_path (Union[str, Path]): Path to the directory to clean (subdirectories will be searched).
            verbose (int): Verbosity level for logging.
        """
        dir_path = make_fullpath(directory_path, make=False, enforce="directory")
        pattern = f"*{VisionKeys.OVERLAPPED_SUFFIX}"
        
        overlapped_files = list(dir_path.rglob(pattern))
        
        if not overlapped_files:
            if verbose >= 2:
                _LOGGER.info(f"No overlapped images found in '{dir_path}' to delete.")
            return
            
        deleted_count = 0
        for file_path in overlapped_files:
            if file_path.is_file():
                try:
                    file_path.unlink()
                    deleted_count += 1
                except Exception as e:
                    _LOGGER.error(f"Failed to delete '{file_path}': {e}")
                    
        if verbose >= 2:
            _LOGGER.info(f"Successfully deleted {deleted_count} overlapped images from '{dir_path}'.")

    @property
    def last_tiled_output_dir(self) -> Optional[Path]:
        """Returns the most recent tiled inference run directory, if one was started."""
        return getattr(self, "_last_tiled_output_dir", None)

    def _prepare_tile_project(self, tiler):
        if isinstance(tiler, (str, Path)):
            tiler = DragonTiler.load(tiler)
        if not isinstance(tiler, DragonTiler):
            _LOGGER.error("tiler must be a DragonTiler instance or a saved project/manifest path.")
            raise TypeError()
        report = tiler.validate("tiles")
        if any(report["uncovered_pixels"].values()):
            _LOGGER.error("Tiled inference requires complete source coverage. Recreate the project without empty-mask filtering.")
            raise ValueError()
        metadata = tiler.metadata
        entries = {source_id: sorted(
            ((tile_id, record) for tile_id, record in metadata["tiles"].items()
             if record["source_id"] == source_id and record["state"] == "written"),
            key=lambda item: (item[1]["source_box_xyxy"][1], item[1]["source_box_xyxy"][0], item[0]))
            for source_id in metadata["sources"]}
        return tiler, metadata, entries

    def _start_tile_run(self, tiler, metadata: dict[str, Any], output_dir, options: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
        root = (Path(output_dir).expanduser().resolve() if output_dir is not None else
                tiler.project_dir / "inference" / f"run_{uuid4().hex}")
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            _LOGGER.error(f"Inference output directory must be new or empty: '{root}'.")
            raise ValueError()
        root.mkdir(parents=True, exist_ok=True)
        for name in ("sources", "tiles"):
            (root / name).mkdir()
        self._last_tiled_output_dir = root
        run = {"format": "dragon-tiled-inference", "schema_version": 1,
               "state": "running", "task": self.task, "project_id": metadata["project_id"],
               "geometry_sha256": metadata["geometry_sha256"], "class_map": self._class_map,
               "classification_threshold": self._classification_threshold,
               "transform": repr(self._transform), "options": options,
               "source_geometry": {key: {"image_path": value["image_path"], "size_wh": value["size_wh"]}
                                   for key, value in metadata["sources"].items()},
               "tile_geometry": {key: {k: record[k] for k in ("source_id", "source_box_xyxy", "valid_box_xyxy")}
                                 for key, record in metadata["tiles"].items() if record["state"] == "written"},
               "tiles": {}, "sources": {}}
        self._save_tile_run(root, run)
        return root, run

    @staticmethod
    def _save_tile_run(root: Path, run: dict[str, Any]) -> None:
        path = root / "inference_manifest.json"
        temporary = root / f".{uuid4().hex}.json.tmp"
        try:
            temporary.write_text(json.dumps(run, indent=4, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _save_tile_arrays(path: Path, predictions: dict[str, Any]) -> None:
        temporary = path.with_name(f".{uuid4().hex}.npz.tmp")
        try:
            arrays = {key: np.asarray(value) for key, value in predictions.items()}
            if any(value.dtype.hasobject for value in arrays.values()):
                _LOGGER.error("Tiled prediction fields must contain numeric arrays or strings, not Python objects.")
                raise ValueError()
            # An NPZ is a ZIP archive of named NPY arrays. Writing each entry
            # avoids collisions with savez_compressed keyword parameters and
            # keeps the archive format compatible with NumPy >= 2.0.
            with temporary.open("xb") as stream:
                with ZipFile(stream, mode="w", compression=ZIP_DEFLATED) as archive:
                    for name, array in arrays.items():
                        with archive.open(f"{name}.npy", mode="w", force_zip64=True) as entry:
                            np.save(entry, array, allow_pickle=False)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _tile_input_image(self, image: Image.Image) -> Image.Image:
        modes = {1: "L", 3: "RGB", 4: "RGBA"}
        if self.expected_in_channels not in modes:
            _LOGGER.error("PIL tiled inference supports models with 1, 3 or 4 input channels.")
            raise ValueError()
        return image.convert(modes[self.expected_in_channels])

    def _transform_spatial_tile(self, image: Image.Image) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """
        Applies the configured transform and obtains its recorded pixel geometry.

        Uses the same transform instance loaded from transform_source. Geometry
        adapters are maintained in vision_transformers; custom transforms can be
        registered there without changing this handler or its prediction methods.
        """
        if self._transform is None:
            _LOGGER.error("No inference transform is configured. Call set_transform() first.")
            raise RuntimeError()
        tensor, operations = apply_transform_with_geometry(self._transform, image)
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
            _LOGGER.error("Inference transforms must return a tensor with shape (C, H, W).")
            raise ValueError()
        return tensor, operations

    @staticmethod
    def _restore_tile_probabilities(probabilities: np.ndarray, tensor_wh: tuple[int, int],
                                    operations: list[dict[str, Any]]) -> np.ndarray:
        """Delegates probability restoration to vision_transformers."""
        return restore_probabilities(probabilities, tensor_wh, operations)

    @staticmethod
    def _restore_tile_boxes(boxes: np.ndarray, operations: list[dict[str, Any]]) -> np.ndarray:
        """Delegates box restoration to vision_transformers."""
        return restore_boxes(boxes, operations)

    @abstractmethod
    def predict_numpy(self, single_input: torch.Tensor) -> dict[str, Any]:
        """Convenience wrapper for predict that returns NumPy arrays."""
        pass

    @abstractmethod
    def _create_overlapped_image(self, original_image: Image.Image, predictions: dict[str, Any]) -> Image.Image:
        """Helper method to create a PIL Image with the predictions overlapped."""
        pass
