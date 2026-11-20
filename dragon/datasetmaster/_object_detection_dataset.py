import random
from math import isfinite
import json
from typing import Union, Optional, Callable, Any
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF
from sklearn.model_selection import train_test_split

from ..path_manager import make_fullpath
from .._core import get_logger
from .._detection_common._detection_helpers import _merge_detection_class_maps
from ..keys._keys import VisionTransformRecipeKeys, ObjectDetectionKeys, MLTaskKeys, VisionDatasetManifestKeys

from ._base_vision_dataset import _BaseVisionDataset


_LOGGER = get_logger("Object Detection Dataset")


__all__ = ["DragonDatasetObjectDetection"]


# Object detection
def _od_collate_fn(batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]]) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    """
    Custom collate function for object detection.
    
    Takes a list of (image, target) tuples and zips them into two lists:
    (list_of_images, list_of_targets).
    This is required for models like Faster R-CNN, which accept a list
    of images of varying sizes.
    """
    return [image for image, _ in batch], [target for _, target in batch]


class _ObjectDetectionDataset(Dataset):
    """
    Internal helper class to load image-annotation pairs.
    
    Loads an image in the configured PIL mode and parses its JSON annotation file
    to create the required target dictionary (boxes, labels).
    """
    def __init__(self, image_paths: list[Path], annotation_paths: list[Path], transform: Optional[Callable] = None):
        self.image_paths = image_paths
        self.annotation_paths = annotation_paths
        self.transform = transform
        self.image_mode = "RGB"
        
        # --- Propagate 'classes' and 'class_map' if they exist ---
        self.classes: list[str] = []
        self.class_map: dict[str, int] = {}

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        ann_path = self.annotation_paths[idx]
        try:
            with Image.open(img_path) as source:
                image = source.convert(self.image_mode)
            with ann_path.open(encoding="utf-8") as stream:
                annotation = json.load(stream)
            target = self._read_target(annotation, image.size)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError) as error:
            message = f"Invalid detection sample {img_path.name!r} / {ann_path.name!r}: {error}"
            _LOGGER.error(message)
            raise ValueError(message) from error

        if self.transform:
            image, target = self.transform(image, target)
        return image, target

    def _read_target(self, annotation: dict, size: tuple[int, int]) -> dict[str, torch.Tensor]:
        """Reads source-pixel xyxy boxes and one foreground class ID per box."""
        boxes = annotation[ObjectDetectionKeys.BOXES]
        labels = annotation[ObjectDetectionKeys.LABELS]
        if not isinstance(boxes, list) or not isinstance(labels, list) or len(boxes) != len(labels):
            raise ValueError("Provide equally sized boxes and labels lists.")
        if any(not isinstance(box, list) or len(box) != 4 or
               any(type(x) not in (float, int) for x in box) for box in boxes):
            raise ValueError("Each bounding box requires four numeric xyxy coordinates.")
        if any(type(label) is not int or label <= 0 for label in labels):
            raise ValueError("Each annotated object requires a positive integer class ID.")
        if self.class_map and not set(labels).issubset(self.class_map.values()):
            raise ValueError("Annotation contains a class ID absent from class_map.")

        coords = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        width, height = size
        if not (torch.isfinite(coords).all() and (coords[:, :2] >= 0).all()
                and (coords[:, 2] <= width).all() and (coords[:, 3] <= height).all()
                and (coords[:, 2:] > coords[:, :2]).all()):
            raise ValueError(f"Boxes must have positive area and lie within the {width}x{height} image.")
        target = {ObjectDetectionKeys.BOXES: coords,
                  ObjectDetectionKeys.LABELS: torch.tensor(labels, dtype=torch.int64)}
        if "iscrowd" in annotation:
            crowd = annotation["iscrowd"]
            if not isinstance(crowd, list) or len(crowd) != len(labels) or any(
                type(value) not in (bool, int) or value not in (0, 1) for value in crowd
            ):
                raise ValueError("iscrowd requires one binary flag per box.")
            target["iscrowd"] = torch.tensor(crowd, dtype=torch.int64)
        if "area" in annotation:
            areas = annotation["area"]
            if not isinstance(areas, list) or len(areas) != len(labels) or any(
                type(value) not in (float, int) or not isfinite(value) or value < 0 for value in areas
            ):
                raise ValueError("area requires one finite nonnegative area per box.")
            target["area"] = torch.tensor(areas, dtype=torch.float64)
        return target


# Internal Paired Transform Helpers for Object Detection
class _OD_PairedCompose:
    """A 'Compose' for paired image/target_dict transforms."""
    def __init__(self, transforms: list[Callable]):
        self.transforms = transforms

    def __call__(self, image: Any, target: Any) -> tuple[Any, Any]:
        for t in self.transforms:
            image, target = t(image, target)
        return image, target

class _OD_PairedToTensor:
    """Converts a PIL Image to Tensor, passes targets dict through."""
    def __call__(self, image: Image.Image, target: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
        return TF.to_tensor(image), target

class _OD_PairedNormalize:
    """Normalizes the image tensor and leaves the target dict untouched."""
    def __init__(self, mean: list[float], std: list[float]):
        self.normalize = transforms.Normalize(mean, std)
    
    def __call__(self, image: torch.Tensor, target: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
        image_normalized = self.normalize(image)
        return image_normalized, target

class _OD_PairedRandomHorizontalFlip:
    """Applies the same random horizontal flip to both image and targets['boxes']."""
    def __init__(self, p: float = 0.5):
        self.p = p
    
    def __call__(self, image: Image.Image, target: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
        if random.random() < self.p:
            w = image.width
            flipped_image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            
            # Flip boxes
            boxes = target[ObjectDetectionKeys.BOXES].clone() # [N, 4]
            
            # xmin' = w - xmax
            # xmax' = w - xmin
            boxes[:, 0] = w - target[ObjectDetectionKeys.BOXES][:, 2] # xmin'
            boxes[:, 2] = w - target[ObjectDetectionKeys.BOXES][:, 0] # xmax'
            target[ObjectDetectionKeys.BOXES] = boxes
            
            return flipped_image, target
            
        return image, target


class DragonDatasetObjectDetection(_BaseVisionDataset):
    """
    Creates processed PyTorch datasets for object detection from image
    and JSON annotation folders.

    This maker finds all matching image-annotation pairs from two directories,
    splits them, and applies identical transformations (including augmentations)
    to both the image and its corresponding target dictionary.
    
    The `DragonFastRCNN` model expects a list of images and a list of targets,
    so this class provides a `collate_fn` to be used with a DataLoader.
    
    Workflow:
    1. `maker = DragonDatasetObjectDetection.from_folders(img_dir, ann_dir)`
    2. `maker.set_class_map({'background': 0, 'person': 1, 'car': 2})`
    3. `maker.split_data(val_size=0.2)`
    4. `maker.configure_transforms()`
    5. `collate_fn = maker.collate_fn`
    """
    IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    
    def __init__(self):
        super().__init__()
        self.image_paths: list[Path] = []
        self.annotation_paths: list[Path] = []
        
        self.train_transform: Optional[Callable] = None
        self.val_transform: Optional[Callable] = None

    @classmethod
    def from_folders(cls, image_dir: Union[str, Path], annotation_dir: Union[str, Path]) -> 'DragonDatasetObjectDetection':
        """
        Creates a maker instance by loading all matching image-annotation pairs
        from two corresponding directories.
        
        This method assumes that for an image `images/img_001.png`, there
        is a corresponding annotation `annotations/img_001.json`.
        
        The JSON file must contain "boxes" and "labels" keys:
        `{"boxes": [[x1,y1,x2,y2], ...], "labels": [1, 2, ...]}`.
        Use empty lists for an image without objects. COCO evaluation can also use
        optional per-object `area` and `iscrowd` lists.

        Args:
            image_dir (str | Path): Path to the directory containing input images.
            annotation_dir (str | Path): Path to the directory containing .json
                                         annotation files.

        Returns:
            DragonDatasetObjectDetection: A new instance with all pairs loaded.
        """
        maker = cls()
        img_path_obj = make_fullpath(image_dir, enforce="directory")
        ann_path_obj = make_fullpath(annotation_dir, enforce="directory")
        
        # --- Manifest Tracking ---
        maker._creation_mode = "from_folders"
        maker._source_paths = {"image_dir": img_path_obj, "annotation_dir": ann_path_obj}

        # Find all images
        image_files = sorted([
            p for p in img_path_obj.glob('*.*') 
            if p.is_file() and p.suffix.lower() in cls.IMG_EXTENSIONS
        ])
        
        if not image_files:
            _LOGGER.error(f"No images with extensions {cls.IMG_EXTENSIONS} found in {image_dir}")
            raise FileNotFoundError()

        _LOGGER.info(f"Found {len(image_files)} images. Searching for matching .json annotations in {annotation_dir}...")
        
        pairs: dict[Path, Path] = {}

        for img_file in image_files:
            # Find annotation with same stem + .json
            ann_file = ann_path_obj / (img_file.stem + ".json")
            
            if ann_file.is_file():
                if ann_file in pairs:
                    message = (f"Both {pairs[ann_file].name!r} and {img_file.name!r} match annotation "
                               f"{ann_file.name!r}. Give each image and its annotation a unique shared stem.")
                    _LOGGER.error(message)
                    raise ValueError(message)
                pairs[ann_file] = img_file
            else:
                _LOGGER.warning(f"No corresponding .json annotation found for image: {img_file.name}")
        
        if not pairs:
            _LOGGER.error("No matching image-annotation pairs were found.")
            raise FileNotFoundError()
            
        _LOGGER.info(f"Successfully found {len(pairs)} image-annotation pairs.")
        maker.image_paths = list(pairs.values())
        maker.annotation_paths = list(pairs)
        
        return maker

    def set_class_map(self, class_map: dict[str, int]) -> None:
        """
        Sets a map of class names to detection label IDs. This is used by the
        trainer for clear evaluation reports.
        
        **Important:** For object detection models, 'background' MUST
        be included as class 0.
        Example: `{'background': 0, 'person': 1, 'car': 2}`
        
        Propagates the class names and mapping to any datasets that have already been created (train/val/test).

        Args:
            class_map (Dict[str, int]): A dictionary mapping the string name to its integer label.
        """
        if not isinstance(class_map, dict) or class_map.get("background") != 0 or len(class_map) < 2:
            message = "Provide unique nonnegative integer class IDs, including 'background': 0 and a foreground class."
            _LOGGER.error(message)
            raise ValueError(message)

        self.class_map = _merge_detection_class_maps(class_map)
        self.classes = sorted(self.class_map, key=self.class_map.__getitem__)
        
        # Propagate to dataset subsets if they have already been created
        if self._is_split:
            if self._train_dataset is not None:
                self._train_dataset.classes = self.classes # type: ignore
                self._train_dataset.class_map = self.class_map # type: ignore
            if self._val_dataset is not None:
                self._val_dataset.classes = self.classes # type: ignore
                self._val_dataset.class_map = self.class_map # type: ignore
            if self._test_dataset is not None:
                self._test_dataset.classes = self.classes # type: ignore
                self._test_dataset.class_map = self.class_map # type: ignore
            
        _LOGGER.info(f"Class map set: {class_map}")

    def split_data(self, val_size: float = 0.2, 
                   test_size: float = 0.0, 
                   random_state: Optional[int] = 42) -> None:
        """
        Splits the loaded image-annotation pairs into train, validation, and test sets.

        Args:
            val_size (float): Proportion of the dataset to reserve for validation.
            test_size (float): Proportion of the dataset to reserve for testing.
            random_state (int | None): Seed for reproducible splits.

        """
        if self._is_split:
            _LOGGER.warning("Data has already been split.")
            return

        if not (0 < val_size < 1 and 0 <= test_size < 1 and val_size + test_size < 1):
            message = "val_size must be positive, test_size nonnegative, and their sum below 1."
            _LOGGER.error(message)
            raise ValueError(message)
        
        if not self.image_paths:
            _LOGGER.error("There is no data to split. Use .from_folders() first.")
            raise RuntimeError()
        
        # --- Manifest Tracking ---
        split_config = {
            "val_size": val_size,
            "test_size": test_size,
            "random_state": random_state
        }
        
        indices = list(range(len(self.image_paths)))

        # Split indices
        train_indices, val_test_indices = train_test_split(
            indices, test_size=(val_size + test_size), random_state=random_state
        )
        
        # Helper to get paths from indices
        def get_paths(idx_list):
            return [self.image_paths[i] for i in idx_list], [self.annotation_paths[i] for i in idx_list]

        train_imgs, train_anns = get_paths(train_indices)
        
        if test_size > 0:
            val_indices, test_indices = train_test_split(
                val_test_indices, test_size=(test_size / (val_size + test_size)), 
                random_state=random_state
            )
            val_imgs, val_anns = get_paths(val_indices)
            test_imgs, test_anns = get_paths(test_indices)
            
            self._test_dataset = _ObjectDetectionDataset(test_imgs, test_anns, transform=None)
            self._test_dataset.class_map = self.class_map
            self._test_dataset.classes = self.classes
            _LOGGER.info(f"Test set created with {len(self._test_dataset)} images.")
        else:
            self._test_dataset = None
            val_imgs, val_anns = get_paths(val_test_indices)
        
        self._train_dataset = _ObjectDetectionDataset(train_imgs, train_anns, transform=None)
        self._val_dataset = _ObjectDetectionDataset(val_imgs, val_anns, transform=None)
        
        # Propagate class names to datasets for MLTrainer
        self._train_dataset.classes = self.classes
        self._val_dataset.classes = self.classes
        self._train_dataset.class_map = self.class_map
        self._val_dataset.class_map = self.class_map

        self._split_config = split_config
        self._is_split = True
        _LOGGER.info(f"Data split into: \n- Training: {len(self._train_dataset)} images \n- Validation: {len(self._val_dataset)} images")

    # The abstract maker accepts task-specific keywords. Expose only the detection parameters.
    def configure_transforms(self,  # pyright: ignore[reportIncompatibleMethodOverride]
                             mean: Optional[tuple[float, ...]] = None,
                             std: Optional[tuple[float, ...]] = None,
                             random_horizontal_flip_probability: float = 0.5,
                             *, image_channels: int = 3
                             ) -> None:
        """
        Configures and applies the image and target transformations.
        
        This method must be called AFTER data is split.
        
        For object detection models like Faster R-CNN, images are NOT
        resized or cropped, as the model handles variable input sizes. By default the
        dataset returns floats in [0, 1] and Faster R-CNN normalizes them internally.
        When using explicit dataset normalization with DragonFastRCNN, set image_mean
        to zeros and image_std to ones on the model to normalize only once.

        Args:
            mean (Tuple[float, ...] | None): The mean values for image normalization.
            std (Tuple[float, ...] | None): The std dev values for image normalization.
            random_horizontal_flip_probability (float): Probability of applying horizontal flip during training.
            image_channels (int): Load grayscale (1), RGB (3), or RGBA (4) images.
        """
        if not self._is_split:
            _LOGGER.error("Transforms must be configured AFTER splitting data. Call .split_data() first.")
            raise RuntimeError()
        
        modes = {1: "L", 3: "RGB", 4: "RGBA"}
        if type(image_channels) is not int or image_channels not in modes:
            message = "image_channels must be 1 (grayscale), 3 (RGB), or 4 (RGBA)."
            _LOGGER.error(message)
            raise ValueError(message)
        if not 0 <= random_horizontal_flip_probability <= 1:
            message = "random_horizontal_flip_probability must be between 0 and 1."
            _LOGGER.error(message)
            raise ValueError(message)
        if (mean is None) != (std is None):
            message = "Supply both mean and std for dataset normalization."
            _LOGGER.error(message)
            raise ValueError(message)

        inference_steps: list[Callable] = [_OD_PairedToTensor()]
        recipe_components = {}
        if mean is not None and std is not None:
            if (len(mean) != image_channels or len(std) != image_channels or
                    not all(isfinite(x) for x in mean) or not all(isfinite(x) and x > 0 for x in std)):
                message = "Supply one finite mean and one finite positive std per input channel."
                _LOGGER.error(message)
                raise ValueError(message)
            inference_steps.append(_OD_PairedNormalize(list(mean), list(std)))
            recipe_components = {VisionTransformRecipeKeys.MEAN: list(mean),
                                 VisionTransformRecipeKeys.STD: list(std)}
        self._val_recipe_components = recipe_components
        self._has_mean_std = mean is not None
        self._config_kwargs = {"mean": list(mean) if mean is not None else None,
                               "std": list(std) if std is not None else None, "image_channels": image_channels,
                               "random_horizontal_flip_probability": random_horizontal_flip_probability}
        self.val_transform = _OD_PairedCompose(inference_steps)
        self.train_transform = _OD_PairedCompose([_OD_PairedRandomHorizontalFlip(random_horizontal_flip_probability),
                                                  *inference_steps])
        for subset in (self._train_dataset, self._val_dataset, self._test_dataset):
            if isinstance(subset, _ObjectDetectionDataset):
                subset.image_mode = modes[image_channels]
                subset.transform = self.train_transform if subset is self._train_dataset else self.val_transform

        self._are_transforms_configured = True
        self._populate_transform_recipe()
        _LOGGER.info("Paired object detection transforms configured and applied.")
    
    @property
    def collate_fn(self) -> Callable:
        """
        Returns the collate function required by a DataLoader for this
        dataset. This function ensures that images and targets are
        batched as separate lists.
        """
        return _od_collate_fn
    
    def _get_task_name(self) -> str:
        return MLTaskKeys.OBJECT_DETECTION
    
    def _build_recipe_pipeline(self) -> list[dict[str, Any]]:
        pipeline = [
            {VisionTransformRecipeKeys.NAME: "ToTensor", "kwargs": {}}
        ]
        if self._has_mean_std and self._val_recipe_components:
            pipeline.append(
                {VisionTransformRecipeKeys.NAME: "Normalize", "kwargs": {
                    "mean": self._val_recipe_components[VisionTransformRecipeKeys.MEAN],
                    "std": self._val_recipe_components[VisionTransformRecipeKeys.STD]
                }}
            )
        return pipeline
    
    @classmethod
    def from_manifest(cls, manifest_filepath: Union[str, Path]) -> 'DragonDatasetObjectDetection':
        """
        Instantiates the object detection dataset completely from a saved JSON manifest.
        
        Args:
            manifest_filepath (Union[str, Path]): Path to the saved manifest JSON.
            
        Returns:
            DragonDatasetObjectDetection: A fully reconstructed dataset ready for training/evaluation.
        """
        manifest_path = make_fullpath(manifest_filepath, enforce="file")
        
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
            
        if manifest.get(VisionDatasetManifestKeys.DATASET_CLASS) != cls.__name__:
            _LOGGER.error(f"Manifest dataset class '{manifest.get(VisionDatasetManifestKeys.DATASET_CLASS)}' does not match '{cls.__name__}'.")
            raise ValueError()
        
        paths = manifest.get(VisionDatasetManifestKeys.PATHS, None)
        if not paths:
            _LOGGER.error(f"Manifest is missing '{VisionDatasetManifestKeys.PATHS}' key.")
            raise ValueError()
        manifest_dir = manifest_path.parent
        
        resolved_paths = {}
        for key, rel_path in paths.items():
            resolved_paths[key] = (manifest_dir / rel_path).resolve()
        
        creation_mode = manifest.get(VisionDatasetManifestKeys.CREATION_MODE)
        # 1. Initialize from folders
        
        if creation_mode == "from_folders":
            maker = cls.from_folders(
                image_dir=resolved_paths["image_dir"],
                annotation_dir=resolved_paths["annotation_dir"]
            )
        else:
            _LOGGER.error(f"Unknown creation mode: {creation_mode}")
            raise ValueError()

        # 2. Set Class Map (required if manifest wast created)
        saved_class_map = manifest.get(VisionDatasetManifestKeys.CLASS_MAP, None)
        if not saved_class_map:
            _LOGGER.error(f"Manifest is missing '{VisionDatasetManifestKeys.CLASS_MAP}' key.")
            raise ValueError()
        maker.set_class_map(saved_class_map)
            
        # 3. Apply Splits
        split_config = manifest.get(VisionDatasetManifestKeys.SPLIT_CONFIG, None)
        if not split_config:
            _LOGGER.error(f"Manifest is missing '{VisionDatasetManifestKeys.SPLIT_CONFIG}' key.")
            raise ValueError()
        
        val_size = split_config.get("val_size", None)
        if val_size is None:
            _LOGGER.error(f"Manifest '{VisionDatasetManifestKeys.SPLIT_CONFIG}' is missing 'val_size'.")
            raise ValueError()
        test_size = split_config.get("test_size", 0.0)
        random_state = split_config.get("random_state", 42)
        
        maker.split_data(
            val_size=val_size,
            test_size=test_size,
            random_state=random_state
        )
        
        # 4. Configure Transforms
        recipe = manifest.get(VisionDatasetManifestKeys.TRANSFORM_RECIPE, {})
        config = recipe.get(VisionTransformRecipeKeys.CONFIGURATION, {})
        
        if not config:
            _LOGGER.warning(f"Manifest is missing '{VisionTransformRecipeKeys.CONFIGURATION}' in '{VisionDatasetManifestKeys.TRANSFORM_RECIPE}'. Using default transforms.")
            maker.configure_transforms()
        else:
            maker.configure_transforms(**config)
        
        _LOGGER.info(f"📜 Dataset built from manifest '{manifest_path.name}'.")
        
        return maker
    
    def __repr__(self) -> str:
        s = f"<{self.__class__.__name__}>:\n"
        s += f"  Total Image-Annotation Pairs: {len(self.image_paths)}\n"
        s += f"  Split: {self._is_split}\n"
        s += f"  Transforms Configured: {self._are_transforms_configured}\n"
        
        if self.class_map:
            classes = list(self.class_map.keys())
            if len(classes) > 4:
                class_str = f"[{', '.join(f'{repr(c)}' for c in classes[:4])}, ...]"
            else:
                class_str = str(classes)
            s += f"  Classes ({len(self.class_map)}): {class_str}\n"

        if self._is_split:
            train_len = len(self._train_dataset) if self._train_dataset else 0 # type: ignore
            val_len = len(self._val_dataset) if self._val_dataset else 0 # type: ignore
            test_len = len(self._test_dataset) if self._test_dataset else 0 # type: ignore
            s += f"  Datasets (Train|Val|Test): {train_len} | {val_len} | {test_len}\n"
            
        return s
