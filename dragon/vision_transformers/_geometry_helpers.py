from copy import deepcopy
import json
from typing import Any, Literal, NoReturn, Optional, TypeAlias, Union
from collections.abc import Callable
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import transforms as T
from torchvision.transforms import functional as TF
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as V2F
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights

from .._core import get_logger

from ._core_transforms import (
    TRANSFORM_REGISTRY, ResizeAspectFill, LetterboxResize,
    HistogramEqualization, RandomHistogramEqualization,
)


_LOGGER = get_logger("Vision Transform Geometry")


__all__ = [
    "ImageLike", 
    "GeometryOperation", 
    "GeometryAdapter",
    "register_transform", 
    "register_geometry_adapter", 
    "register_geometry_operation",
    "apply_transform_with_geometry", 
    "restore_probabilities", 
    "restore_boxes",
]

ImageLike: TypeAlias = Union[Image.Image, torch.Tensor]
GeometryOperation: TypeAlias = dict[str, Any]
GeometryAdapter: TypeAlias = Callable[[Any, ImageLike], tuple[ImageLike, list[GeometryOperation]]]
_ProbabilityRestorer: TypeAlias = Callable[[torch.Tensor, GeometryOperation], torch.Tensor]
_BoxRestorer: TypeAlias = Callable[[np.ndarray, GeometryOperation], np.ndarray]

_TRANSFORM_ADAPTERS: dict[type, GeometryAdapter] = {}
_OPERATION_RESTORERS: dict[str, tuple[_ProbabilityRestorer, _BoxRestorer]] = {}


def _fail(message: str) -> NoReturn:
    _LOGGER.error(message)
    raise ValueError()


def _size(image: ImageLike) -> list[int]:
    if isinstance(image, Image.Image):
        result = list(image.size)
    elif isinstance(image, torch.Tensor) and image.ndim in (2, 3):
        result = [int(image.shape[-1]), int(image.shape[-2])]
    else:
        _LOGGER.error("Geometry tracking requires a PIL image or an unbatched image tensor.")
        raise TypeError()
    if min(result) <= 0:
        _fail("Image dimensions must be positive.")
    return result


def _validate_size(value: Any, field: str) -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2 or any(type(v) is not int or v <= 0 for v in value):
        _fail(f"'{field}' must contain two positive integers in [width, height] order.")
    return list(value)


def _validate_operations(operations: list[GeometryOperation], *,
                         input_wh: Optional[list[int]] = None,
                         output_wh: Optional[list[int]] = None) -> None:
    if not isinstance(operations, list):
        _fail("A geometry trace must be a list of operation dictionaries.")
    expected = input_wh
    for operation in operations:
        if not isinstance(operation, dict):
            _fail("Each geometry operation must be a dictionary.")
        kind = operation.get("kind")
        if not isinstance(kind, str) or kind not in _OPERATION_RESTORERS:
            _fail(f"Unknown geometry operation '{kind}'. Register its inverse callbacks first.")
        before = _validate_size(operation.get("before"), "before")
        after = _validate_size(operation.get("after"), "after")
        if expected is not None and before != expected:
            _fail("Geometry operation sizes do not form a continuous sequence.")
        if kind in ("hflip", "vflip") and before != after:
            _fail("A flip cannot change image dimensions.")
        if kind == "pad":
            offset = operation.get("offset")
            if (not isinstance(offset, (list, tuple)) or len(offset) != 2 or
                    any(type(v) is not int or v < 0 for v in offset) or
                    offset[0] + before[0] > after[0] or offset[1] + before[1] > after[1]):
                _fail("Padding offsets must place the complete original image inside the output.")
        expected = after
    if output_wh is not None and expected is not None and expected != output_wh:
        _fail("The recorded geometry does not match the transform's output size.")
    try:
        json.dumps(operations, allow_nan=False)
    except (TypeError, ValueError) as e:
        _LOGGER.error("Geometry operations must contain finite, JSON-compatible metadata.")
        raise ValueError() from e


def register_geometry_adapter(transform_class: type, adapter: GeometryAdapter, *,
                              overwrite: bool = False) -> None:
    """
    Registers geometry tracking for an existing transform class.

    Args:
        transform_class (type): Exact class of the transform instance. Subclasses
            need their own registration because they may override spatial behavior.
        adapter (Callable): Function accepting (transform, image) and returning
            (output_image_or_tensor, operations). It must apply the supplied
            instance once and record the actual geometry, including random choices.
            Every operation requires 'kind', 'before' and 'after'; sizes are [W, H].
            Padding also requires 'offset': [left, top]. Additional JSON-compatible
            parameters may be included for custom registered operation kinds.
        overwrite (bool): Allows replacing an existing adapter. Defaults to False.

    Does not alter saved recipes or TRANSFORM_REGISTRY. Use register_transform()
    to register a custom class for recipe loading and spatial inference together.
    Full coverage must be preserved; discarded source regions cannot be recovered.
    """
    if not isinstance(transform_class, type) or not callable(adapter):
        _LOGGER.error("Geometry registration requires a transform class and a callable adapter.")
        raise TypeError()
    if transform_class in _TRANSFORM_ADAPTERS and not overwrite:
        _fail(f"Geometry is already registered for '{transform_class.__name__}'. Use overwrite=True to replace it.")
    _TRANSFORM_ADAPTERS[transform_class] = adapter


def register_transform(transform_class: type, *,
                       geometry: Union[Literal["preserve"], GeometryAdapter, None] = None,
                       overwrite: bool = False) -> None:
    """
    Registers a custom transform for saved recipes and optional geometry tracking.

    Args:
        transform_class (type): Callable class registered under its class name in
            the existing TRANSFORM_REGISTRY. Its constructor must accept the saved
            recipe's keyword arguments. A different class cannot shadow a standard
            torchvision transform name.
        geometry (str | Callable | None): 'preserve' explicitly declares that pixel
            coordinates remain unchanged, including orientation. Size is checked
            at runtime. An adapter callable applies and records spatial changes.
            None enables recipe loading only; tiled spatial inference still requires
            an adapter. Defaults to None.
        overwrite (bool): Allows replacing an existing custom registration or
            geometry adapter. Defaults to False.

    Existing JSON recipe format and the forward pipeline remain unchanged.
    For dataset recipe saving, instances may expose their constructor arguments
    through VisionTransformRecipeKeys.KWARGS, as the built-in custom transforms do.
    The classification dataset otherwise uses its constructor-attribute inspection.
    Register custom classes again when loading their recipes in another process.
    """
    if not isinstance(transform_class, type) or not any("__call__" in base.__dict__ for base in transform_class.__mro__):
        _LOGGER.error("transform_class must be a callable class.")
        raise TypeError()
    adapter: Optional[GeometryAdapter]
    if geometry is None:
        adapter = None
    elif isinstance(geometry, str) and geometry == "preserve":
        adapter = _apply_preserving
    elif callable(geometry):
        adapter = geometry
    else:
        _fail("geometry must be 'preserve', an adapter callable, or None.")
    name = transform_class.__name__
    standard = getattr(T, name, None)
    if standard is not None and standard is not transform_class:
        _fail(f"Custom transform '{name}' conflicts with a standard torchvision name. Use a unique class name.")
    previous = TRANSFORM_REGISTRY.get(name)
    if previous is not None and previous is not transform_class and not overwrite:
        _fail(f"Recipe transform '{name}' is already registered. Use overwrite=True to replace it.")
    if adapter is not None and transform_class in _TRANSFORM_ADAPTERS and not overwrite:
        _fail(f"Geometry is already registered for '{name}'. Use overwrite=True to replace it.")
    # Validate both registrations before mutating either registry.
    TRANSFORM_REGISTRY[name] = transform_class
    if adapter is not None:
        _TRANSFORM_ADAPTERS[transform_class] = adapter


def register_geometry_operation(kind: str, *, restore_probabilities: _ProbabilityRestorer,
                                restore_boxes: _BoxRestorer, overwrite: bool = False) -> None:
    """
    Registers inverse mappings for an additional geometry operation kind.

    Args:
        kind (str): Unique name saved in each operation's 'kind' field.
        restore_probabilities (Callable): Receives a CPU float32 tensor (C, H, W)
            in the operation's 'after' coordinates and its metadata dictionary.
            Returns a CPU floating tensor with the same channels and the 'before'
            dimensions. It must recover every original source location.
        restore_boxes (Callable): Receives a float32 NumPy array (N, 4) and the same
            metadata. Returns (N, 4) boxes in 'before' coordinates, preserving row
            order, using absolute xyxy coordinates with exclusive right/bottom edges.
        overwrite (bool): Allows replacing an existing operation. Defaults to False.

    Metadata must be JSON-compatible. Restoration callbacks are registered Python
    code and must be available when replaying a saved trace in another process.
    Unknown operation kinds raise an error instead of being silently ignored.
    """
    if not isinstance(kind, str) or not kind:
        _fail("Geometry operation kind must be a nonempty string.")
    if not callable(restore_probabilities) or not callable(restore_boxes):
        _LOGGER.error("Both geometry restoration callbacks must be callable.")
        raise TypeError()
    if kind in _OPERATION_RESTORERS and not overwrite:
        _fail(f"Geometry operation '{kind}' is already registered. Use overwrite=True to replace it.")
    _OPERATION_RESTORERS[kind] = (restore_probabilities, restore_boxes)


def apply_transform_with_geometry(transform: Callable, image: ImageLike) -> tuple[ImageLike, list[GeometryOperation]]:
    """
    Applies a configured transform and returns its output and actual spatial trace.

    Args:
        transform (Callable): The existing transform instance or composition built
            from transform_source. Its order and parameter values are preserved.
        image (Image.Image | torch.Tensor): One image, as PIL or an unbatched tensor.

    Returns:
        tuple[Image.Image | torch.Tensor, list[dict[str, Any]]]: Transformed image
            and a detached, JSON-compatible geometry trace. Output may remain PIL
            for intermediate transforms; inference pipelines must end in a CHW tensor.

    Supports registered transforms, including standard v1/v2 Compose and nn.Sequential.
    Unknown classes require explicit registration. This function does not reload a
    recipe, choose replacement preprocessing or apply a transform a second time.
    """
    before = _size(image)
    adapter = _TRANSFORM_ADAPTERS.get(type(transform))
    if adapter is None:
        _fail(f"No geometry adapter for '{type(transform).__name__}'. Register the class with register_transform(..., geometry='preserve') or a spatial adapter before tiled inference.")
    result = adapter(transform, image)
    if not isinstance(result, tuple) or len(result) != 2:
        _fail("A geometry adapter must return (output, operations).")
    output, operations = result
    after = _size(output)
    _validate_operations(operations, input_wh=before, output_wh=after)
    return output, deepcopy(operations)


def _resize_probabilities(values: torch.Tensor, wh: list[int]) -> torch.Tensor:
    if tuple(values.shape[-2:]) == (wh[1], wh[0]):
        return values
    return torch.nn.functional.interpolate(values.unsqueeze(0), size=(wh[1], wh[0]),
                                           mode="bilinear", align_corners=False)[0]


def restore_probabilities(probabilities: np.ndarray, tensor_wh: tuple[int, int],
                          operations: list[GeometryOperation]) -> np.ndarray:
    """
    Restores segmentation probabilities from model coordinates to original coordinates.

    Args:
        probabilities (np.ndarray): Finite probabilities with shape (C, H, W), or
            (H, W) for a single channel. The model grid may differ from its input grid.
        tensor_wh (tuple[int, int]): Width and height of the tensor supplied to the model.
        operations (list[dict[str, Any]]): Forward geometry trace from preprocessing.

    Returns:
        np.ndarray: Float32 probabilities with shape (C, original_height, original_width).
            Probability maps are resized bilinearly; labels must be assigned afterwards.
            The input array is not modified, including by custom inverse callbacks.

    Resizes the model output to tensor_wh first, then replays inverse operations
    in reverse order. Padding is removed and flips are reversed. No labels, class
    counts or thresholds are interpreted by this function.
    """
    wh = _validate_size(tensor_wh, "tensor_wh")
    _validate_operations(operations, output_wh=wh)
    # Custom inverses may operate in place. Isolate their working storage so raw
    # model probabilities remain intact for callers and saved per-tile predictions.
    values = torch.from_numpy(np.array(probabilities, dtype=np.float32, order="C", copy=True))
    if values.ndim == 2:
        values = values.unsqueeze(0)
    if values.ndim != 3 or min(values.shape) < 1 or not bool(torch.isfinite(values).all()):
        _fail("Segmentation probabilities must be finite with shape (C, H, W).")
    channels = values.shape[0]
    values = _resize_probabilities(values, wh)
    with torch.no_grad():
        for operation in reversed(operations):
            callback = _OPERATION_RESTORERS[operation["kind"]][0]
            values = callback(values, deepcopy(operation))
            width, height = operation["before"]
            if (not isinstance(values, torch.Tensor) or values.device.type != "cpu" or
                    not values.is_floating_point() or tuple(values.shape) != (channels, height, width)):
                _fail(f"Invalid restored probability shape, dtype or device for '{operation['kind']}'.")
            values = values.to(dtype=torch.float32)
            if not bool(torch.isfinite(values).all()):
                _fail(f"Nonfinite probabilities returned by '{operation['kind']}'.")
    return values.detach().numpy()


def restore_boxes(boxes: np.ndarray, operations: list[GeometryOperation]) -> np.ndarray:
    """
    Restores detection boxes by reversing the recorded preprocessing geometry.

    Args:
        boxes (np.ndarray): Finite absolute xyxy boxes with shape (N, 4) in the
            transformed input's pixel coordinates. Empty arrays must have shape (0, 4).
        operations (list[dict[str, Any]]): Forward geometry trace from preprocessing.

    Returns:
        np.ndarray: Float32 boxes with shape (N, 4) in the original image coordinates.
            Row order is preserved and the input array is not modified.

    This function does not clip boxes, filter scores or suppress duplicates.
    Tiled inference performs those steps after restoring the original tile coordinates.
    """
    _validate_operations(operations)
    values = np.array(boxes, dtype=np.float32, copy=True)
    if values.ndim != 2 or values.shape[1] != 4 or not np.isfinite(values).all():
        _fail("Detection boxes must be finite xyxy coordinates with shape (N, 4).")
    expected = values.shape
    for operation in reversed(operations):
        callback = _OPERATION_RESTORERS[operation["kind"]][1]
        restored = callback(values, deepcopy(operation))
        if not isinstance(restored, np.ndarray) or restored.shape != expected or restored.dtype.kind not in "fiu":
            _fail(f"Invalid restored boxes returned by '{operation['kind']}'.")
        values = np.asarray(restored, dtype=np.float32)
        if not np.isfinite(values).all():
            _fail(f"Nonfinite boxes returned by '{operation['kind']}'.")
    return values


# Built-in adapters use the configured instances; no recipe parameters are replaced.
def _apply_preserving(transform: Any, image: ImageLike) -> tuple[ImageLike, list[GeometryOperation]]:
    return transform(image), []


def _apply_compose(transform: Any, image: ImageLike) -> tuple[ImageLike, list[GeometryOperation]]:
    operations: list[GeometryOperation] = []
    children = transform if type(transform) is nn.Sequential else transform.transforms
    for child in children:
        image, child_operations = apply_transform_with_geometry(child, image)
        operations.extend(child_operations)
    return image, operations


def _apply_resize(transform: Any, image: ImageLike) -> tuple[ImageLike, list[GeometryOperation]]:
    before = _size(image)
    output = transform(image)
    return output, [{"kind": "resize", "before": before, "after": _size(output)}]


def _apply_pad(transform: Any, image: ImageLike) -> tuple[ImageLike, list[GeometryOperation]]:
    before = _size(image)
    padding = transform.padding
    padding = [padding] * 4 if isinstance(padding, int) else list(padding)
    if len(padding) == 1:
        padding *= 4
    elif len(padding) == 2:
        padding *= 2
    if len(padding) != 4 or any(type(v) is not int or v < 0 for v in padding):
        _fail("Spatial inference requires nonnegative integer padding.")
    output = transform(image)
    return output, [{"kind": "pad", "before": before, "after": _size(output), "offset": padding[:2]}]


def _apply_center_crop(transform: Any, image: ImageLike) -> tuple[ImageLike, list[GeometryOperation]]:
    before = _size(image)
    target = transform.size
    target = [target, target] if isinstance(target, int) else list(target)
    if len(target) == 1:
        target *= 2
    after = [target[1], target[0]]
    if after[0] < before[0] or after[1] < before[1]:
        _fail("CenterCrop would discard source pixels. Use a full-coverage resize/pad transform for spatial inference.")
    output = transform(image)
    return output, [{"kind": "pad", "before": before, "after": _size(output),
                     "offset": [(after[0] - before[0]) // 2, (after[1] - before[1]) // 2]}]


def _apply_square_pad(transform: Any, image: ImageLike) -> tuple[ImageLike, list[GeometryOperation]]:
    before = _size(image)
    output = transform(image)
    after = _size(output)
    return output, [{"kind": "pad", "before": before, "after": after,
                     "offset": [(after[0] - before[0]) // 2, (after[1] - before[1]) // 2]}]


def _apply_letterbox(transform: Any, image: ImageLike) -> tuple[ImageLike, list[GeometryOperation]]:
    before = _size(image)
    output = transform(image)
    after = _size(output)
    ratio = min(after[0] / before[0], after[1] / before[1])
    resized = [round(before[0] * ratio), round(before[1] * ratio)]
    return output, [{"kind": "resize", "before": before, "after": resized},
                    {"kind": "pad", "before": resized, "after": after,
                     "offset": [(after[0] - resized[0]) // 2, (after[1] - resized[1]) // 2]}]


def _apply_flip(
    transform: Any,
    image: ImageLike,
    ) -> tuple[ImageLike, list[GeometryOperation]]:
    # Sample once so the recorded geometry matches the applied flip.
    if torch.rand(1).item() >= transform.p:
        return image, []

    before = _size(image)
    horizontal = type(transform) in (
        T.RandomHorizontalFlip,
        v2.RandomHorizontalFlip,
    )

    output: ImageLike

    if isinstance(image, Image.Image):
        transpose_method = (
            Image.Transpose.FLIP_LEFT_RIGHT
            if horizontal
            else Image.Transpose.FLIP_TOP_BOTTOM
        )
        output = image.transpose(transpose_method)

    elif type(transform) in (
        v2.RandomHorizontalFlip,
        v2.RandomVerticalFlip,
    ):
        output = (
            V2F.horizontal_flip(image)
            if horizontal
            else V2F.vertical_flip(image)
        )

    else:
        output = TF.hflip(image) if horizontal else TF.vflip(image)

    return output, [{
        "kind": "hflip" if horizontal else "vflip",
        "before": before,
        "after": before,
    }]


def _undo_resize_probabilities(values: torch.Tensor, operation: GeometryOperation) -> torch.Tensor:
    return _resize_probabilities(values, operation["before"])


def _undo_resize_boxes(values: np.ndarray, operation: GeometryOperation) -> np.ndarray:
    before, after = operation["before"], operation["after"]
    output = values.copy()
    output *= [before[0] / after[0], before[1] / after[1]] * 2
    return output


def _undo_pad_probabilities(values: torch.Tensor, operation: GeometryOperation) -> torch.Tensor:
    left, top = operation["offset"]
    width, height = operation["before"]
    return values[:, top:top + height, left:left + width]


def _undo_pad_boxes(values: np.ndarray, operation: GeometryOperation) -> np.ndarray:
    left, top = operation["offset"]
    return values - np.asarray([left, top, left, top], dtype=np.float32)


def _undo_hflip_probabilities(values: torch.Tensor, operation: GeometryOperation) -> torch.Tensor:
    return values.flip(-1)


def _undo_hflip_boxes(values: np.ndarray, operation: GeometryOperation) -> np.ndarray:
    output = values.copy()
    output[:, [0, 2]] = operation["before"][0] - values[:, [2, 0]]
    return output


def _undo_vflip_probabilities(values: torch.Tensor, operation: GeometryOperation) -> torch.Tensor:
    return values.flip(-2)


def _undo_vflip_boxes(values: np.ndarray, operation: GeometryOperation) -> np.ndarray:
    output = values.copy()
    output[:, [1, 3]] = operation["before"][1] - values[:, [3, 1]]
    return output


def _register_builtins() -> None:
    register_geometry_operation("resize", restore_probabilities=_undo_resize_probabilities, restore_boxes=_undo_resize_boxes)
    register_geometry_operation("pad", restore_probabilities=_undo_pad_probabilities, restore_boxes=_undo_pad_boxes)
    register_geometry_operation("hflip", restore_probabilities=_undo_hflip_probabilities, restore_boxes=_undo_hflip_boxes)
    register_geometry_operation("vflip", restore_probabilities=_undo_vflip_probabilities, restore_boxes=_undo_vflip_boxes)
    for transform_class in (T.Compose, v2.Compose, nn.Sequential):
        register_geometry_adapter(transform_class, _apply_compose)
    for transform_class in (T.Resize, v2.Resize):
        register_geometry_adapter(transform_class, _apply_resize)
    for transform_class in (T.Pad, v2.Pad):
        register_geometry_adapter(transform_class, _apply_pad)
    for transform_class in (T.CenterCrop, v2.CenterCrop):
        register_geometry_adapter(transform_class, _apply_center_crop)
    for transform_class in (T.RandomHorizontalFlip, T.RandomVerticalFlip, v2.RandomHorizontalFlip, v2.RandomVerticalFlip):
        register_geometry_adapter(transform_class, _apply_flip)
    register_geometry_adapter(ResizeAspectFill, _apply_square_pad)
    register_geometry_adapter(LetterboxResize, _apply_letterbox)
    preserving = (
        T.ToTensor, T.PILToTensor, T.ToPILImage, T.Normalize, T.ConvertImageDtype,
        T.Grayscale, T.ColorJitter, T.GaussianBlur, T.RandomGrayscale, T.RandomErasing,
        T.RandomAutocontrast, T.RandomEqualize, T.RandomInvert, T.RandomPosterize,
        T.RandomSolarize, T.RandomAdjustSharpness, nn.Identity,
        v2.ToImage, v2.ToDtype, v2.ToPureTensor, v2.ToTensor, v2.PILToTensor,
        v2.ToPILImage, v2.Normalize, v2.ConvertImageDtype, v2.Grayscale,
        v2.ColorJitter, v2.GaussianBlur, v2.RandomGrayscale, v2.RandomErasing,
        v2.RandomAutocontrast, v2.RandomEqualize, v2.RandomInvert,
        v2.RandomPosterize, v2.RandomSolarize, v2.RandomAdjustSharpness,
        HistogramEqualization, RandomHistogramEqualization,
    )
    for transform_class in preserving:
        register_geometry_adapter(transform_class, _apply_preserving)
    # The public weights API exposes these preset types without downloading weights.
    register_geometry_adapter(type(FasterRCNN_ResNet50_FPN_Weights.DEFAULT.transforms()), _apply_preserving)
    register_geometry_adapter(type(DeepLabV3_ResNet50_Weights.DEFAULT.transforms()), _apply_resize)


_register_builtins()
