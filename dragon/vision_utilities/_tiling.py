from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any, Literal, NoReturn, Optional, Union
from uuid import uuid4

import numpy as np
from PIL import Image

from .._core import get_logger


_LOGGER = get_logger("Vision Tiling")


__all__ = [
    "DragonTiler"
]


_PathLike = Union[str, Path]
_PixelValue = Union[int, tuple[int, ...]]
_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
_PNG_MODES = {"1", "L", "LA", "P", "RGB", "RGBA", "I", "I;16"}


def _fail(message: str) -> NoReturn:
    _LOGGER.error(message)
    raise ValueError()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value: Any) -> str:
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_image(path: Path, image: Image.Image) -> str:
    stream = BytesIO()
    image.save(stream, format="PNG")
    data = stream.getvalue()
    digest = sha256(data).hexdigest()
    if path.exists():
        if not path.is_file() or _hash_file(path) != digest:
            _fail(f"Conflicting image already exists: '{path}'. Use a new output group/project.")
    else:
        _atomic_bytes(path, data)
    return digest


def _read_json(path: Path) -> dict[str, Any]:
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                _fail(f"Duplicate JSON key '{key}' in '{path}'.")
            result[key] = value
        return result

    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream, object_pairs_hook=unique_pairs)
        if not isinstance(data, dict):
            _fail("The tiling manifest must contain a JSON object.")
        return data
    except (OSError, ValueError) as e:
        _LOGGER.error(f"Could not read tiling manifest '{path}': {e}")
        raise ValueError() from e


def _axis_positions(length: int, window: int, step: int, strategy: str) -> list[int]:
    if length <= window:
        return [0]
    if strategy == "shift":
        return sorted(set([*range(0, length - window + 1, step), length - window]))
    positions = [0]
    while positions[-1] + window < length:
        positions.append(positions[-1] + step)
    return positions


def _covered_area(boxes: list[list[int]]) -> int:
    """Computes rectangle-union area without allocating a full image array."""
    events = {}
    for i, (left, top, right, bottom) in enumerate(boxes):
        events.setdefault(left, []).append((i, top, bottom, True))
        events.setdefault(right, []).append((i, top, bottom, False))
    active = {}
    area, previous = 0, 0
    for x in sorted(events):
        height, end = 0, -1
        for top, bottom in sorted(active.values()):
            height += max(0, bottom - max(top, end))
            end = max(end, bottom)
        area += (x - previous) * height
        for i, top, bottom, add in events[x]:
            if add:
                active[i] = (top, bottom)
            else:
                active.pop(i)
        previous = x
    return area


class DragonTiler:
    """
    Manages image tiles, paired masks, JSON metadata and geometric reconstruction.

    Configure a new project once, then use load() to reopen it. Original sources
    are needed only to create missing tiles. Completed projects can be relocated.
    Inference handlers remain independent and consume this project's geometry.
    """

    MANIFEST_FILENAME = "tiling_manifest.json"
    SCHEMA_VERSION = 1

    def __init__(self, 
                 input_dir: _PathLike, 
                 output_dir: _PathLike, 
                 *,
                 mask_dir: Optional[_PathLike] = None, 
                 window_size: int = 512,
                 overlap: float = 0.0,
                 ratio_strategy: Literal["pad-white", "pad-black", "shift"] = "shift",
                 mask_padding_value: _PixelValue = 0,
                 drop_empty_masks_by_value: Optional[_PixelValue] = None,
                 verbose: int = 2):
        """
        Configures a new project without writing files.

        Args:
            input_dir (str | Path): Directory of original images, scanned non-recursively.
            output_dir (str | Path): New or empty, dedicated project directory.
            mask_dir (str | Path | None): Paired masks, matched by unique filename stem.
            window_size (int): Side length of each square tile in pixels.
            overlap (float): Fraction in [0, 1). Step is max(1, int(window * (1-overlap))).
                The 'shift' policy can add edge overlap even when overlap is zero.
            ratio_strategy (str): 'shift', 'pad-black' or 'pad-white'. Small images
                are padded; 'shift' uses black padding on undersized axes.
            mask_padding_value (int | tuple): Mask padding label/color; choose a value
                consistent with the training loss's background or ignore label.
            drop_empty_masks_by_value (int | tuple | None): Drop tiles whose original
                mask content equals this value, before padding. Requires mask_dir.
                Filtering may prevent complete reconstruction or tiled inference.
            verbose (int): Verbosity level for logging.

        Existing projects must be opened with load(). Configuration is immutable after planning.
        """
        self._input_dir = Path(input_dir).expanduser().resolve()
        self._mask_dir = Path(mask_dir).expanduser().resolve() if mask_dir is not None else None
        self._root = Path(output_dir).expanduser().resolve()
        self._verbose = verbose
        self._metadata: dict[str, Any] = {}
        self._disk_digest = None
        self._config = {
            "window_size": window_size, "overlap": overlap,
            "ratio_strategy": ratio_strategy,
            "mask_padding_value": list(mask_padding_value) if isinstance(mask_padding_value, tuple) else mask_padding_value,
            "drop_empty_masks_by_value": list(drop_empty_masks_by_value) if isinstance(drop_empty_masks_by_value, tuple) else drop_empty_masks_by_value,
        }
        self._check_config(self._config)
        self._config["step_size"] = max(1, int(window_size * (1 - overlap)))
        if not self._input_dir.is_dir() or (self._mask_dir is not None and not self._mask_dir.is_dir()):
            _fail("Input and mask directories must exist.")
        if drop_empty_masks_by_value is not None and self._mask_dir is None:
            _fail("drop_empty_masks_by_value requires mask_dir.")
        if self._root.exists() and (not self._root.is_dir() or any(self._root.iterdir())):
            _fail("output_dir must be new or empty. Use DragonTiler.load() for an existing project.")

    @staticmethod
    def _check_config(config: dict[str, Any]) -> None:
        window, overlap = config["window_size"], config["overlap"]
        if type(window) is not int or window <= 0:
            _fail("window_size must be a positive integer.")
        if type(overlap) not in (int, float) or not math.isfinite(overlap) or not 0 <= overlap < 1:
            _fail("overlap must be a finite number in [0, 1).")
        if config["ratio_strategy"] not in ("shift", "pad-white", "pad-black"):
            _fail("ratio_strategy must be 'shift', 'pad-white' or 'pad-black'.")
        for key in ("mask_padding_value", "drop_empty_masks_by_value"):
            value = config[key]
            if value is None and key == "drop_empty_masks_by_value":
                continue
            if type(value) is not int and not (isinstance(value, list) and value and all(type(v) is int for v in value)):
                _fail(f"{key} must be an integer or a tuple of integer channel values.")

    @classmethod
    def load(cls, project_or_manifest: _PathLike, verbose: int = 2) -> "DragonTiler":
        """
        Loads a project directory or manifest; validates schema and geometry.

        Does not require original images or read every tile. Call validate() to
        check saved artifacts; consumers do this before reconstruction/inference.
        """
        path = Path(project_or_manifest).expanduser().resolve()
        path = path / cls.MANIFEST_FILENAME if path.is_dir() else path
        if path.name != cls.MANIFEST_FILENAME:
            _fail(f"Expected '{cls.MANIFEST_FILENAME}'.")
        instance = cls.__new__(cls)
        instance._root, instance._verbose = path.parent, verbose
        instance._metadata = _read_json(path)
        instance._disk_digest = _hash_file(path)
        instance._input_dir = instance._mask_dir = None
        instance._config = instance._metadata.get("config", {}) if isinstance(instance._metadata, dict) else {}
        instance.validate("plan")
        return instance

    def _artifact(self, relative: str) -> Path:
        if not isinstance(relative, str) or not relative or "\\" in relative:
            _fail("Artifact paths must be nonempty relative POSIX paths.")
        part = PurePosixPath(relative)
        if part.is_absolute() or ".." in part.parts:
            _fail(f"Artifact path escapes the project: '{relative}'.")
        path = (self._root / part).resolve()
        if not path.is_relative_to(self._root) or path == self._root:
            _fail(f"Artifact path escapes the project: '{relative}'.")
        return path

    @staticmethod
    def _geometry_digest(metadata: dict[str, Any]) -> str:
        return _digest({"config": metadata["config"], "sources": metadata["sources"],
                        "tiles": {key: {k: v for k, v in record.items() if k not in ("state", "sha256")}
                                  for key, record in metadata["tiles"].items()}})

    @staticmethod
    def _open_source(path: Path) -> Image.Image:
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1 or image.mode not in _PNG_MODES:
                _fail(f"'{path}' must be a single-frame image in a losslessly supported PNG mode; got {image.mode}.")
            image.load()
            if image.mode == "I":
                values = np.asarray(image)
                if values.min() < 0 or values.max() > 65535:
                    _fail(f"'{path}' contains integer values that PNG cannot preserve.")
            return image.copy()

    @staticmethod
    def _canvas(image: Image.Image, size: tuple[int, int], fill: Any) -> Image.Image:
        if isinstance(fill, list):
            fill = tuple(fill)
        if fill == "white":
            if image.mode == "P":
                palette = image.getpalette() or []
                choices = [i // 3 for i in range(0, len(palette), 3) if palette[i:i + 3] == [255, 255, 255]]
                if not choices:
                    _fail("White padding for a palette image requires a white palette entry. Use pad-black or convert the source to RGB.")
                fill = choices[0]
            elif image.mode in ("I", "I;16"):
                fill = 65535
            else:
                fill = 255 if len(image.getbands()) == 1 else (255,) * len(image.getbands())
        elif fill == "black":
            if image.mode == "P":
                palette = image.getpalette() or []
                choices = [i // 3 for i in range(0, len(palette), 3) if palette[i:i + 3] == [0, 0, 0]]
                if not choices:
                    _fail("Black padding for a palette image requires a black palette entry. Convert the source to RGB.")
                fill = choices[0]
            else:
                fill = (0, 0, 0, 255) if image.mode == "RGBA" else ((0, 255) if image.mode == "LA" else 0)
        channels = len(image.getbands())
        if isinstance(fill, int) and channels > 1:
            fill = (fill,) * channels
        values = fill if isinstance(fill, tuple) else (fill,)
        maximum = 65535 if image.mode in ("I", "I;16") else 255
        if len(values) != channels or any(type(value) is not int or not 0 <= value <= maximum for value in values):
            _fail(f"Padding value {fill} cannot be represented in image mode '{image.mode}'.")
        if image.mode == "1" and values[0] not in (0, 1, 255):
            _fail("Binary-mask padding must be 0, 1 or 255.")
        canvas = Image.new(image.mode, size, fill)
        if image.mode == "P":
            _palette = image.getpalette()
            if _palette is not None:
                canvas.putpalette(_palette)
            else:
                _fail("Palette images must have a palette.")
        if "transparency" in image.info:
            canvas.info["transparency"] = image.info["transparency"]
        return canvas

    def plan(self) -> dict[str, Any]:
        """
        Validates pairs and computes a detached tile plan without writing files.
        
        Returns:
            dict[str, Any]: Metadata for current project.
        """
        if self._metadata:
            self.validate("plan")
            return self.metadata
        if self._input_dir is None:
            _fail("Source input directory is unavailable for a new plan.")
        images = sorted(p for p in self._input_dir.iterdir() if p.is_file() and p.suffix.lower() in _EXTENSIONS and not p.name.endswith("_overlapped.png"))
        if not images:
            _fail("No source images were found.")
        masks = {}
        if self._mask_dir is not None:
            stems = [p.stem for p in images]
            if len(set(stems)) != len(stems):
                _fail("Paired images must have unique filename stems.")
            for path in sorted(self._mask_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in _EXTENSIONS:
                    if path.stem in masks:
                        _fail(f"Ambiguous masks with stem '{path.stem}'.")
                    masks[path.stem] = path
        metadata = {"format": "dragon-tiling", "schema_version": self.SCHEMA_VERSION,
                    "project_id": uuid4().hex, "created_at": _now(), "updated_at": _now(),
                    "state": "planned", "config": deepcopy(self._config),
                    "sources": {}, "tiles": {}, "reconstructions": {}}
        window, step = self._config["window_size"], self._config["step_size"]
        for path in images:
            image = self._open_source(path)
            mask_path = masks.get(path.stem)
            if self._mask_dir is not None and mask_path is None:
                _fail(f"No paired mask for '{path.name}'.")
            mask = self._open_source(mask_path) if mask_path else None
            if mask is not None and mask.size != image.size:
                _fail(f"Image/mask sizes differ for '{path.name}'.")
            # Validate fill values before any files are written, including values
            # Pillow would otherwise silently clamp or interpret as packed colors.
            width, height = image.size
            xs = _axis_positions(width, window, step, self._config["ratio_strategy"])
            ys = _axis_positions(height, window, step, self._config["ratio_strategy"])
            if xs[-1] + window > width or ys[-1] + window > height:
                self._canvas(image, (1, 1), "white" if self._config["ratio_strategy"] == "pad-white" else "black").close()
            if mask is not None:
                self._canvas(mask, (1, 1), self._config["mask_padding_value"]).close()
            source_id = re.sub(r"[^A-Za-z0-9_-]", "_", path.stem)[:64] + "_" + sha256(path.name.encode()).hexdigest()[:12]
            if source_id in metadata["sources"]:
                _fail(f"Duplicate source identifier for '{path.name}'.")
            metadata["sources"][source_id] = {
                "image_path": str(path.resolve()), "mask_path": str(mask_path.resolve()) if mask_path else None,
                "size_wh": [width, height], "image_mode": image.mode,
                "mask_mode": mask.mode if mask is not None else None,
                "image_sha256": _hash_file(path), "mask_sha256": _hash_file(mask_path) if mask_path else None}
            for y in ys:
                for x in xs:
                    box = [x, y, min(x + window, width), min(y + window, height)]
                    skip = False
                    empty = self._config["drop_empty_masks_by_value"]
                    if mask is not None and empty is not None:
                        values = np.asarray(mask.crop(box)) # type: ignore
                        if isinstance(empty, list) and (values.ndim != 3 or len(empty) != values.shape[2]):
                            _fail("Empty-mask color must match the mask's number of channels.")
                        skip = bool(np.all(values == empty))
                    tile_id = f"{source_id}_y{y}_x{x}"
                    metadata["tiles"][tile_id] = {
                        "source_id": source_id, "source_box_xyxy": box,
                        "valid_box_xyxy": [0, 0, box[2] - x, box[3] - y],
                        "image_path": f"images/{tile_id}.png",
                        "mask_path": f"masks/{tile_id}.png" if mask is not None else None,
                        "state": "skipped" if skip else "planned",
                        "skip_reason": "empty_mask" if skip else None, "sha256": {}}
            image.close()
            if mask is not None:
                mask.close()
        metadata["geometry_sha256"] = self._geometry_digest(metadata)
        self._metadata = metadata
        self.validate("plan")
        return self.metadata

    def save(self) -> Path:
        """Validates and atomically saves the plan/progress; rejects concurrent edits."""
        if not self._metadata:
            self.plan()
        self.validate("plan")
        path = self.manifest_path
        if path.exists():
            if self._disk_digest is None or _hash_file(path) != self._disk_digest:
                _fail("The manifest changed outside this instance. Reload it before continuing.")
        elif self._disk_digest is not None:
            _fail("The saved manifest was removed. Reload or create a new project.")
        elif self._root.exists() and any(self._root.iterdir()):
            _fail("The new project directory is no longer empty.")
        self._metadata["updated_at"] = _now()
        data = json.dumps(self._metadata, indent=4, ensure_ascii=False, allow_nan=False).encode("utf-8")
        _atomic_bytes(path, data)
        self._disk_digest = sha256(data).hexdigest()
        return path

    def tile(self) -> Path:
        """
        Creates tiles and saves the manifest, automatically planning if needed.

        Completed files are verified and reused. Interrupted pending writes can be
        resumed.
        
        Changed sources are rejected when missing tiles still require their pixels.
        
        Progress is checkpointed every 64 tiles and at source boundaries. A crash
        between checkpoints re-encodes and verifies those files on resume.
        """
        if not self._metadata:
            self.plan()
        self.validate("plan")
        self._metadata["state"] = "tiling"
        self.save()
        window = self._config["window_size"]
        for source_id, source in self._metadata["sources"].items():
            records = self._records(source_id)
            for _, record in records:
                if record["state"] == "written":
                    self._verify_tile(record)
            pending = [(key, record) for key, record in records if record["state"] == "planned"]
            if not pending:
                continue
            originals = {}
            for kind in ("image", "mask"):
                if source[f"{kind}_path"] is not None:
                    path = Path(source[f"{kind}_path"])
                    if not path.is_file() or _hash_file(path) != source[f"{kind}_sha256"]:
                        _fail(f"Original {kind} is missing or changed: '{path}'.")
                    originals[kind] = self._open_source(path)
            try:
                for position, (_, record) in enumerate(pending, start=1):
                    for kind, original in originals.items():
                        fill = self._config["mask_padding_value"] if kind == "mask" else ("white" if self._config["ratio_strategy"] == "pad-white" else "black")
                        crop = original.crop(record["source_box_xyxy"])
                        if crop.size == (window, window):
                            canvas = crop
                        else:
                            canvas = self._canvas(original, (window, window), fill)
                            canvas.paste(crop, tuple(record["valid_box_xyxy"][:2]))
                            crop.close()
                        record["sha256"][kind] = _write_image(self._artifact(record[f"{kind}_path"]), canvas)
                        canvas.close()
                    record["state"] = "written"
                    if position % 64 == 0 or position == len(pending):
                        self.save()
            finally:
                for original in originals.values():
                    original.close()
        self._metadata["state"] = "ready"
        self.save()
        if self._verbose >= 2:
            _LOGGER.info(f"Tile project saved to '{self.manifest_path}'.")
        return self.manifest_path

    def _records(self, source_id: str) -> list[tuple[str, dict[str, Any]]]:
        if source_id not in self._metadata["sources"]:
            _fail(f"Unknown source_id: '{source_id}'.")
        return sorted(((key, record) for key, record in self._metadata["tiles"].items()
                       if record["source_id"] == source_id and record["state"] != "skipped"),
                      key=lambda item: (item[1]["source_box_xyxy"][1], item[1]["source_box_xyxy"][0], item[0]))

    def _verify_tile(self, record: dict[str, Any]) -> None:
        if record["state"] != "written":
            _fail("Tiles are not complete. Call tile() before consuming this project.")
        window = self._config["window_size"]
        for kind in ("image", "mask"):
            relative = record[f"{kind}_path"]
            if relative is None:
                continue
            path = self._artifact(relative)
            if not path.is_file() or _hash_file(path) != record["sha256"].get(kind):
                _fail(f"Missing or changed tile: '{path}'.")
            with Image.open(path) as image:
                if image.size != (window, window):
                    _fail(f"Invalid tile size: '{path}'.")

    def tile_paths(self, 
                   source_id: Optional[str] = None, 
                   *,
                   kind: Literal["images", "masks"] = "images") -> list[Path]:
        """
        Returns the saved image or mask tile paths for one source or the entire project.

        Validates all non-skipped project tiles before collecting paths. Tiles are grouped
        in manifest source order and sorted from top to bottom, then left to right within
        each source. Tiles excluded by background-mask filtering are omitted.

        Raises a ValueError if required tiles are unwritten, missing or modified, the
        source ID is unknown, or the requested tile kind is unavailable.

        Args:
            source_id (Optional[str]): Source identifier from the manifest. If None,
                includes tiles from all sources.
            kind (str): Type of tiles to return: 'images' or 'masks'. Selecting 'masks'
                requires a project created with paired masks.

        Returns:
            list[Path]: Absolute paths to the verified tiles in deterministic order.
                Returns an empty list if all selected tiles were intentionally skipped.
        """
        self.validate("tiles")
        if kind not in ("images", "masks") or (kind == "masks" and self.tile_mask_dir is None):
            _fail("kind must select an available 'images' or 'masks' directory.")
        sources = [source_id] if source_id is not None else self._metadata["sources"]
        return [self._artifact(record[f"{kind[:-1]}_path"])
                for source in sources for _, record in self._records(source)]

    def _require_coverage(self, source_id: str) -> None:
        width, height = self._metadata["sources"][source_id]["size_wh"]
        covered = _covered_area([record["source_box_xyxy"] for _, record in self._records(source_id)])
        if covered != width * height:
            _fail(f"Source '{source_id}' has {width * height - covered} uncovered pixels. Recreate the project without empty-mask filtering for full reconstruction/inference.")

    @staticmethod
    def _check_suffix(suffix: str) -> None:
        if not isinstance(suffix, str) or not suffix.endswith(".png") or "/" in suffix or "\\" in suffix or ".." in suffix:
            _fail("filename_suffix must be a PNG filename suffix without directories.")

    def _reconstruct_image(self, source_id: str, input_dir: Optional[_PathLike],
                           filename_suffix: str) -> Image.Image:
        self._require_coverage(source_id)
        canvas, palette = None, None
        directory = Path(input_dir).expanduser().resolve() if input_dir is not None else self.tile_image_dir
        for tile_id, record in self._records(source_id):
            path = directory / f"{tile_id}{filename_suffix}"
            with Image.open(path) as image:
                image.load()
                window = self._config["window_size"]
                if image.size != (window, window):
                    _fail(f"Reconstruction input must match the original tile grid: '{path}'.")
                if canvas is None:
                    canvas = self._canvas(image, tuple(self._metadata["sources"][source_id]["size_wh"]), 0)
                    palette = image.getpalette()
                if image.mode != canvas.mode or image.getpalette() != palette:
                    _fail(f"Inconsistent modes or palettes in reconstruction inputs: '{path}'.")
                canvas.paste(image.crop(record["valid_box_xyxy"]), tuple(record["source_box_xyxy"][:2]))
        if canvas is None:
            _fail(f"No tiles available for '{source_id}'.")
        return canvas

    def reconstruct_image(self, 
                          source_id: str, 
                          input_dir: Optional[_PathLike] = None, 
                          *,
                          filename_suffix: str = ".png") -> Image.Image:
        """
        Reconstructs one source image in memory without saving files or updating the manifest.

        Uses the saved source dimensions and tile coordinates to remove padding and
        restore the original canvas. Tiles are pasted from top to bottom, then left to
        right; later tiles overwrite earlier pixels in overlapping regions.

        Validates the project metadata and the selected source's saved tiles. Raises a
        ValueError if the source ID is unknown, required project tiles are unavailable
        or invalid, or the remaining tiles do not provide complete source coverage.
        Original source files are not required.

        Args:
            source_id (str): Identifier of the source to reconstruct, as recorded in
                the manifest.
            input_dir (Optional[Union[str, Path]]): Directory containing reconstruction
                inputs. If None, uses the project's image tiles. May instead reference
                paired masks or processed tiles. The selected source's original project
                tiles must remain available and valid. Defaults to None.
            filename_suffix (str): Suffix appended to each tile ID to locate its input.
                Must end with '.png' and contain no directory components.

        Returns:
            Image.Image: Reconstructed PIL image with the source's original dimensions.

        External inputs must retain the original tile dimensions and pixel coordinates,
        with consistent image modes and palettes. This method does not reverse resizing,
        cropping or other transformations applied by an external consumer.
        """
        self._check_suffix(filename_suffix)
        self.validate("plan")
        for _, record in self._records(source_id):
            self._verify_tile(record)
        return self._reconstruct_image(source_id, input_dir, filename_suffix)

    def reconstruct(self, 
                    input_dir: Optional[_PathLike] = None, 
                    *,
                    filename_suffix: str = ".png", 
                    name: str = "default") -> dict[str, Path]:
        """
        Reconstructs all source images from their tiles and saves the results.
        
        Uses the recorded coordinates and original dimensions to remove tile padding
        and restore each source canvas. Tiles are pasted in row-major order; later tiles
        overwrite earlier pixels in overlapping regions. Pixel values are not averaged.
        
        Saves outputs under 'reconstructions/<name>/' and automatically updates the
        manifest with input fingerprints, output paths and the reconstruction policy.
        Identical existing outputs are reused. Conflicting outputs or changed inputs
        within an existing reconstruction group raise a ValueError.
        
        Complete source coverage is required. Background-tile filtering is permitted
        only when the remaining tiles still cover every source pixel. The project's
        saved tiles must remain available and valid, including when external inputs
        are supplied. Original source files are not required.
        
        Args:
            input_dir (Optional[Union[str, Path]]): Directory containing reconstruction
                inputs. If None, uses the project's image tiles. May instead reference
                paired masks or processed tiles. External inputs must retain the original
                tile dimensions and pixel coordinates, with consistent modes and palettes
                within each source.
            filename_suffix (str): Suffix appended to each tile ID to locate its input.
                Must end with '.png' and contain no directory components. The suffix is
                preserved on reconstructed outputs. Use '_overlapped.png' for overlays.
            name (str): Reconstruction group name. Accepts letters, numbers, underscores
                and hyphens. Use a new name for different inputs. Defaults to 'default'.
        
        Returns:
            dict[str, Path]: Dictionary mapping source identifiers to the absolute paths
                of their reconstructed images.
        """
        self._check_suffix(filename_suffix)
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            _fail("Reconstruction name must contain only letters, numbers, '_' or '-'.")
        self.validate("tiles")
        directory = Path(input_dir).expanduser().resolve() if input_dir is not None else self.tile_image_dir
        hashes = {key: _hash_file(directory / f"{key}{filename_suffix}")
                  for key, record in self._metadata["tiles"].items() if record["state"] == "written"}
        signature = {"tile_set_digest": self._metadata["geometry_sha256"],
                     "filename_suffix": filename_suffix, "merge_policy": "ordered_paste", "input_sha256": hashes}
        previous = self._metadata["reconstructions"].get(name)
        if previous is not None and any(previous[key] != value for key, value in signature.items()):
            _fail(f"Reconstruction group '{name}' already uses different inputs.")
        outputs, output_hashes = {}, {}
        for source_id in self._metadata["sources"]:
            relative = f"reconstructions/{name}/{source_id}{filename_suffix}"
            with self._reconstruct_image(source_id, directory, filename_suffix) as image:
                output_hashes[source_id] = _write_image(self._artifact(relative), image)
            outputs[source_id] = relative
        self._metadata["reconstructions"][name] = dict(signature, input_dir=str(directory), outputs=outputs, output_sha256=output_hashes)
        self.save()
        return {key: self._artifact(value) for key, value in outputs.items()}

    def validate(self, 
                 stage: Literal["plan", "tiles", "reconstructions"] = "tiles", 
                 *,
                 raise_on_error: bool = True) -> dict[str, Any]:
        """
        Validates the current project metadata and optionally its saved artifacts.

        Checks the manifest format, schema version, configuration, identifiers, paths,
        geometry and recorded fingerprints. Requires an existing plan; this method
        does not automatically plan the project, generate tiles or modify files.

        Coverage gaps caused by skipped tiles are reported without making a training
        project invalid. Reconstruction and full-image inference separately require
        complete coverage. Original source files are not reopened or rehashed.

        Args:
            stage (str): Validation stage. Defaults to 'tiles'.
                - 'plan': Validates metadata and calculates coverage from non-skipped
                tile geometry without requiring tile files to exist.
                - 'tiles': Additionally requires every non-skipped tile to be written
                and verifies its files, dimensions and fingerprints.
                - 'reconstructions': Additionally verifies the existence and fingerprints
                of all reconstruction outputs recorded in the manifest.
            raise_on_error (bool): If True, raises a logged ValueError when validation
                fails. If False, returns the failure in the report. Defaults to True.

        Returns:
            dict[str, Any]: Dictionary containing:
                - 'valid' (bool): Whether the requested validation completed successfully.
                - 'errors' (list[str]): Descriptions of encountered validation errors.
                - 'uncovered_pixels' (dict[str, int]): Source identifiers mapped to the
                number of pixels outside all non-skipped tile regions.

        Validation stops at the first failure. Coverage information may be empty or
        incomplete if an error occurs before all source coverage checks finish.
        """
        errors, uncovered = [], {}
        try:
            if stage not in ("plan", "tiles", "reconstructions"):
                _fail("Unknown validation stage.")
            data = self._metadata
            if not isinstance(data, dict) or data.get("format") != "dragon-tiling" or type(data.get("schema_version")) is not int or data["schema_version"] != self.SCHEMA_VERSION:
                _fail("Unknown or unsupported tiling manifest format/version.")
            if not isinstance(data["project_id"], str) or not re.fullmatch(r"[a-f0-9]{32}", data["project_id"]):
                _fail("Invalid project identifier.")
            for key in ("created_at", "updated_at"):
                if datetime.fromisoformat(data[key]).tzinfo is None:
                    _fail("Manifest timestamps must include a timezone.")
            self._check_config(data["config"])
            config = data["config"]
            if config["step_size"] != max(1, int(config["window_size"] * (1 - config["overlap"]))):
                _fail("Recorded step_size is inconsistent with the configuration.")
            if data["state"] not in ("planned", "tiling", "ready") or not data["sources"] or not data["tiles"]:
                _fail("Manifest state, sources or tiles are invalid.")
            if data["geometry_sha256"] != self._geometry_digest(data):
                _fail("Manifest geometry/source fingerprints changed.")
            paths, coordinates = set(), set()
            for source_id, source in data["sources"].items():
                if not re.fullmatch(r"[A-Za-z0-9_-]+", source_id):
                    _fail("Invalid source identifier.")
                if len(source["size_wh"]) != 2 or any(type(v) is not int or v <= 0 for v in source["size_wh"]):
                    _fail("Invalid source dimensions.")
                if (source["mask_path"] is None) != (source["mask_mode"] is None):
                    _fail("Inconsistent paired-mask metadata.")
                for kind in ("image", "mask"):
                    if kind == "mask" and source["mask_path"] is None:
                        if source["mask_sha256"] is not None:
                            _fail("Unpaired sources cannot contain a mask fingerprint.")
                        continue
                    if (not Path(source[f"{kind}_path"]).is_absolute() or
                            source[f"{kind}_mode"] not in _PNG_MODES or
                            not re.fullmatch(r"[a-f0-9]{64}", source[f"{kind}_sha256"])):
                        _fail("Invalid source path, mode or fingerprint.")
            paired = {source["mask_path"] is not None for source in data["sources"].values()}
            if len(paired) != 1 or (config["drop_empty_masks_by_value"] is not None and False in paired):
                _fail("All sources must consistently use paired masks when filtering.")
            for tile_id, record in data["tiles"].items():
                if not re.fullmatch(r"[A-Za-z0-9_-]+", tile_id) or record["source_id"] not in data["sources"]:
                    _fail("Invalid tile identifier or source reference.")
                source = data["sources"][record["source_id"]]
                box, valid = record["source_box_xyxy"], record["valid_box_xyxy"]
                if len(box) != 4 or len(valid) != 4 or any(type(v) is not int for v in box + valid):
                    _fail("Tile coordinates must be four integers.")
                left, top, right, bottom = box
                x0, y0, x1, y1 = valid
                width, height = source["size_wh"]
                window = config["window_size"]
                if not (0 <= left < right <= width and 0 <= top < bottom <= height and
                        0 <= x0 < x1 <= window and 0 <= y0 < y1 <= window and
                        right - left == x1 - x0 and bottom - top == y1 - y0):
                    _fail("Tile/source bounds or valid-pixel dimensions are inconsistent.")
                coordinate = (record["source_id"], *box)
                if coordinate in coordinates:
                    _fail("Duplicate tile coordinates.")
                coordinates.add(coordinate)
                if record["state"] not in ("planned", "written", "skipped"):
                    _fail("Unknown tile state.")
                if (record["state"] == "skipped") != (record["skip_reason"] is not None):
                    _fail("Inconsistent skipped-tile metadata.")
                if (not isinstance(record["sha256"], dict) or
                        any(kind not in ("image", "mask") or not isinstance(value, str) or
                            not re.fullmatch(r"[a-f0-9]{64}", value)
                            for kind, value in record["sha256"].items())):
                    _fail("Invalid tile file fingerprints.")
                if data["state"] == "ready" and record["state"] == "planned":
                    _fail("A ready project still contains unwritten tiles.")
                for kind in ("image", "mask"):
                    relative = record[f"{kind}_path"]
                    expected = f"{kind}s/{tile_id}.png" if kind == "image" or source["mask_path"] is not None else None
                    if relative != expected:
                        _fail("Tile paths must match the flat paired-directory layout.")
                    if relative is not None:
                        self._artifact(relative)
                        if relative in paths:
                            _fail("Duplicate artifact path.")
                        paths.add(relative)
                        if record["state"] == "written" and kind not in record["sha256"]:
                            _fail("Written tiles must contain fingerprints for all their files.")
                if stage != "plan" and record["state"] != "skipped":
                    self._verify_tile(record)
            for source_id, source in data["sources"].items():
                boxes = [record["source_box_xyxy"] for _, record in self._records(source_id)]
                width, height = source["size_wh"]
                uncovered[source_id] = width * height - _covered_area(boxes)
            for record in data["reconstructions"].values():
                for source_id, relative in record["outputs"].items():
                    path = self._artifact(relative)
                    if stage == "reconstructions" and (not path.is_file() or _hash_file(path) != record["output_sha256"][source_id]):
                        _fail(f"Missing or changed reconstruction: '{path}'.")
        except (ValueError, KeyError, TypeError, OSError, AttributeError) as e:
            errors.append(str(e) or "Invalid manifest or artifacts; see the logged diagnostic.")
        result = {"valid": not errors, "errors": errors, "uncovered_pixels": uncovered}
        if errors and raise_on_error:
            _fail(f"Tiling validation failed: {errors}")
        return result

    def summary(self) -> dict[str, Any]:
        """
        Returns a summary of the project's configuration, progress and source coverage.

        Validates the existing plan before collecting the summary. Does not generate
        tiles, save metadata or verify the contents of tile and reconstruction files.
        Requires a project that has already been planned or loaded.

        Args:
            None.

        Returns:
            dict[str, Any]: Dictionary containing:
                - 'project_dir' (str): Absolute path to the project directory.
                - 'state' (str): Recorded project state: 'planned', 'tiling' or 'ready'.
                - 'config' (dict[str, Any]): Detached copy of the tiling configuration.
                - 'sources' (int): Number of original source images.
                - 'tiles' (dict[str, int]): Tile counts grouped by 'planned', 'written'
                and 'skipped' states.
                - 'uncovered_pixels' (dict[str, int]): Source identifiers mapped to the
                number of pixels outside all non-skipped tile regions.
                - 'reconstructions' (list[str]): Names of reconstruction groups recorded
                in the manifest.

        Raises a ValueError if the project has no plan or its metadata is invalid.
        """
        report = self.validate("plan")
        states = [record["state"] for record in self._metadata["tiles"].values()]
        return {"project_dir": str(self._root), "state": self._metadata["state"],
                "config": deepcopy(self._config), "sources": len(self._metadata["sources"]),
                "tiles": {state: states.count(state) for state in ("planned", "written", "skipped")},
                "uncovered_pixels": report["uncovered_pixels"],
                "reconstructions": list(self._metadata["reconstructions"])}

    @property
    def metadata(self) -> dict[str, Any]:
        """Returns a detached snapshot; call plan() or tile() for a new project first."""
        if not self._metadata:
            _fail("No plan is available. Call plan() or tile() first.")
        return deepcopy(self._metadata)

    @property
    def project_dir(self) -> Path:
        """Returns the project directory containing the manifest."""
        return self._root

    @property
    def manifest_path(self) -> Path:
        """Returns the standard JSON manifest path."""
        return self._artifact(self.MANIFEST_FILENAME)

    @property
    def tile_image_dir(self) -> Path:
        """Returns the flat image directory used by paired dataset loaders."""
        return self._artifact("images")

    @property
    def tile_mask_dir(self) -> Optional[Path]:
        """Returns the flat masks directory, or None for unpaired projects."""
        has_masks = (any(source["mask_path"] is not None for source in self._metadata["sources"].values())
                     if self._metadata else self._mask_dir is not None)
        return self._artifact("masks") if has_masks else None
