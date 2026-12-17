from typing import Union, Optional, Any, Literal
from PIL import Image
from torchvision import transforms
from pathlib import Path

from .._core import get_logger
from ..keys._keys import VisionTransformRecipeKeys
from ..path_manager import make_fullpath
from .._helpers._image_paths import _check_unique_stems

from ._core_transforms import _build_transform_from_recipe


_LOGGER = get_logger("Offline Augmentation")


__all__ = [
    "create_offline_augmentations"
]

def create_offline_augmentations(
    input_directory: Union[str, Path],
    output_directory: Union[str, Path],
    results_per_image: int,
    recipe: Optional[dict[str, Any]] = None,
    save_format: Literal["WEBP", "JPEG", "PNG", "BMP", "TIF"] = "WEBP",
    save_quality: int = 80
) -> None:
    """
    Reads all valid images from an input directory, applies augmentations,
    and saves the new images to an output directory (offline augmentation).

    Skips subdirectories in the input path.

    Args:
        input_directory (Union[str, Path]): Path to the directory of source images.
        output_directory (Union[str, Path]): Path to save the augmented images.
        results_per_image (int): The number of augmented versions to create
                                 for each source image.
        recipe (Optional[Dict[str, Any]]): A transform recipe dictionary. If None,
                                           a default set of strong, random
                                           augmentations will be used.
        save_format (str): The format to save images (e.g., "WEBP", "JPEG", "PNG").
                           Defaults to "WEBP" for good compression.
        save_quality (int): The quality for lossy formats (1-100). Defaults to 80.
    """
    VALID_IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')
    
    # --- 1. Validate Paths ---
    in_path = make_fullpath(input_directory, enforce="directory")
    out_path = make_fullpath(output_directory, make=True, enforce="directory")
    
    _LOGGER.info(f"Starting offline augmentation:\n\tInput: {in_path}\n\tOutput: {out_path}")

    # --- 2. Find Images ---
    image_files = [
        f for f in in_path.iterdir()
        if f.is_file() and f.suffix.lower() in VALID_IMG_EXTENSIONS
    ]
    
    _check_unique_stems(image_files)
    format_upper = save_format.upper()
    encoder = "TIFF" if format_upper == "TIF" else format_upper
    Image.init()
    if encoder not in Image.SAVE:
        message = f"Unsupported image encoder: '{save_format}'."
        _LOGGER.error(message)
        raise ValueError(message)

    # --- 3. Define Transform Pipeline ---
    transform_pipeline: transforms.Compose
    
    if recipe is not None:
        _LOGGER.info("Building transformations from provided recipe.")
        # Older offline recipes could omit kwargs when all defaults were used.
        if isinstance(recipe, dict) and isinstance(recipe.get(VisionTransformRecipeKeys.PIPELINE), list):
            steps = recipe[VisionTransformRecipeKeys.PIPELINE]
            recipe = {**recipe, VisionTransformRecipeKeys.PIPELINE: [
                {VisionTransformRecipeKeys.KWARGS: {}, **step} if isinstance(step, dict) else step
                for step in steps
            ]}
        transform_pipeline = _build_transform_from_recipe(recipe)
    else:
        _LOGGER.info("No recipe provided. Using default random augmentation pipeline.")
        # Default "random" pipeline
        transform_pipeline = transforms.Compose([
            transforms.RandomResizedCrop(256, scale=(0.4, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=90),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.4),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=3)
            ], p=0.3)
        ])

    # --- 4. Process Images ---
    if not image_files:
        _LOGGER.warning(f"No valid image files found in {in_path}.")
        return

    _LOGGER.info(f"Found {len(image_files)} images to process.")

    save_options: dict[str, Any] = {"optimize": True}
    if encoder in ("WEBP", "JPEG"):
        save_options["quality"] = save_quality
    total_saved = 0
    
    for img_path in image_files:
        _LOGGER.debug(f"Processing {img_path.name}...")
        try:
            with Image.open(img_path) as image:
                original_image = image.convert("RGB")
            
            for i in range(results_per_image):
                new_stem = f"{img_path.stem}_aug_{i+1:03d}"
                output_path = out_path / f"{new_stem}.{format_upper.lower()}"
                
                # Apply transform
                transformed_image = transform_pipeline(original_image)
                
                # Save
                transformed_image.save(output_path, format=encoder, **save_options)
                total_saved += 1
                
        except Exception as e:
            _LOGGER.warning(f"Failed to process or save augmentations for {img_path.name}: {e}")

    _LOGGER.info(f"Offline augmentation complete. Saved {total_saved} new images.")
