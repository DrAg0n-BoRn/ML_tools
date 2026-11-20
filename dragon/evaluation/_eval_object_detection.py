import csv
import json
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path

import torch
from torchmetrics.detection import MeanAveragePrecision

from .._core import get_logger
from .._helpers import atomic_output
from ..keys._keys import ObjectDetectionKeys as D, VisionKeys


_LOGGER = get_logger("Object Detection Metrics")


__all__ = ["object_detection_metrics"]


def _invalid(message: str) -> ValueError:
    _LOGGER.error(message)
    return ValueError(message)


def _class_names_by_id(class_names: list[str] | Mapping[str, int] | None) -> dict[int, str]:
    """Resolves the optional display names using the model's actual label IDs."""
    if not class_names:
        return {}
    if isinstance(class_names, (str, bytes)):
        raise _invalid("Pass a list of class names or a mapping from class names to IDs.")
    if isinstance(class_names, Mapping):
        entries = class_names.items()
    else:
        entries = ((name, index) for index, name in enumerate(class_names))
    names = {}
    for name, index in entries:
        if not isinstance(name, str) or not name.strip():
            raise _invalid("Detection class names must be nonempty strings.")
        if isinstance(index, bool) or not isinstance(index, Integral) or int(index) < 0:
            raise _invalid(f"Invalid class ID for {name!r}. Expected a nonnegative integer.")
        if int(index) in names:
            raise _invalid(f"Multiple names are assigned to detection class ID {index}.")
        names[int(index)] = name
    if len(set(names.values())) != len(names):
        raise _invalid("Detection class names must be unique to identify per-class metrics.")
    return names


def _metric_item(item: dict[str, torch.Tensor], index: int, *, prediction: bool) -> dict[str, torch.Tensor]:
    """Validates and transfers only the tensors used by the bounding-box metric."""
    role = "Prediction" if prediction else "Target"
    required = (D.BOXES, D.LABELS, D.SCORES) if prediction else (D.BOXES, D.LABELS)
    missing = [key for key in required if key not in item]
    if missing:
        raise _invalid(f"{role} {index} is missing required fields {missing}.")
    keys: list[str] = list(required)
    if not prediction:
        keys.extend(key for key in ("area", "iscrowd") if key in item)
    data = {}
    for key in keys:
        if not isinstance(item[key], torch.Tensor):
            raise _invalid(f"{role} {index} field {key!r} must be a tensor.")
        data[key] = item[key].detach().cpu()
    boxes, labels = data[D.BOXES], data[D.LABELS]
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise _invalid(f"{role} {index} boxes must have shape (N, 4), including (0, 4) for an empty image.")
    if boxes.is_complex() or boxes.dtype == torch.bool or not torch.isfinite(boxes).all():
        raise _invalid(f"{role} {index} boxes must contain finite coordinates.")
    if (boxes[:, 2:] <= boxes[:, :2]).any():
        raise _invalid(f"{role} {index} boxes must have positive width and height in xyxy format.")
    if labels.shape != (len(boxes),) or labels.is_floating_point() or labels.is_complex() or labels.dtype == torch.bool:
        raise _invalid(f"{role} {index} requires one integer class ID per box.")
    labels = data[D.LABELS] = labels.to(torch.int64)
    if (labels <= 0).any():
        raise _invalid(f"{role} {index} requires positive foreground IDs. Class 0 is reserved for background.")
    if prediction:
        scores = data[D.SCORES]
        if (scores.shape != labels.shape or not scores.is_floating_point() or not torch.isfinite(scores).all()
                or ((scores < 0) | (scores > 1)).any()):
            raise _invalid(f"{role} {index} requires one finite floating-point score in [0, 1] per box.")
    if "area" in data:
        area = data["area"]
        if (area.shape != labels.shape or area.is_complex() or area.dtype == torch.bool
                or not torch.isfinite(area).all() or (area < 0).any()):
            raise _invalid(f"Target {index} requires one finite nonnegative area per box.")
    if "iscrowd" in data:
        crowd = data["iscrowd"]
        if crowd.shape != labels.shape or crowd.is_complex() or not ((crowd == 0) | (crowd == 1)).all():
            raise _invalid(f"Target {index} requires one iscrowd flag (0 or 1) per box.")
        data["iscrowd"] = crowd.to(torch.int64)
    return data


def object_detection_metrics(
    preds: list[dict[str, torch.Tensor]],
    targets: list[dict[str, torch.Tensor]],
    save_dir: str | Path,
    class_names: list[str] | Mapping[str, int] | None = None,
    print_output: bool = False,
) -> None:
    """
    Calculates COCO bounding-box precision and recall and saves JSON and CSV reports.

    Args:
        preds (list[dict[str, Tensor]]): One dictionary per image containing absolute
            xyxy boxes shaped (N, 4), positive integer labels shaped (N,), and scores
            between 0 and 1 shaped (N,). Class 0 is reserved for background.
        targets (list[dict[str, Tensor]]): Matching per-image ground truths with boxes
            and labels. Optional area and iscrowd tensors are passed to COCO evaluation.
            Use empty tensors for images without boxes and include every evaluated image.
        save_dir (str | Path): Directory for object_detection_report.json and .csv.
        class_names (list[str] | Mapping[str, int] | None): Names indexed by class ID
            (including the background entry at index 0 for torchvision detectors), or
            a mapping from class name to ID. A mapping supports sparse and reordered IDs
            and must cover the ground-truth labels. Predictions from unmapped output
            slots are reported by numeric ID, wrapped in brackets if a name collides.
            Without names, per-class arrays follow the IDs in the report's classes field.
        print_output (bool): Print the JSON report in addition to saving it.

    Notes:
        Each observed class has its own precision and recall. COCO reports -1 for
        unavailable metrics, such as a class with no evaluable ground-truth boxes.
        The CSV stores its list and dictionary fields as JSON.
    """
    if not preds or len(preds) != len(targets):
        raise _invalid("Detection evaluation requires one prediction and target per image and at least one image.")
    names = _class_names_by_id(class_names)
    _LOGGER.info("Calculating object detection metrics (COCO mAP and mAR).")
    targets_cpu = [_metric_item(target, i, prediction=False) for i, target in enumerate(targets)]
    if names:
        target_ids = torch.cat([target[D.LABELS] for target in targets_cpu]).unique().tolist()
        missing = sorted(set(target_ids).difference(names))
        if missing:
            raise _invalid(f"Ground-truth class IDs are missing from the supplied class names: {missing}.")
    metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
    metric.update([_metric_item(pred, i, prediction=True) for i, pred in enumerate(preds)], targets_cpu)
    results = metric.compute()

    class_ids: list[int] = results["classes"].reshape(-1).tolist()
    if names:
        used_names = set(names.values())
        for class_id in class_ids:
            if class_id not in names:
                label = str(class_id)
                while label in used_names:
                    label = f"[{label}]"
                names[class_id] = label
                used_names.add(label)
    report = {}
    for key, value in results.items():
        if key == "classes":
            report[key] = class_ids
        elif key.endswith("_per_class"):
            scores = value.reshape(-1).tolist()
            report[key] = dict(zip((names[i] for i in class_ids), scores, strict=True)) if names else scores
        else:
            report[key] = value.item()

    directory = Path(save_dir).expanduser().resolve()
    json_path = directory / f"{VisionKeys.OBJECT_DETECTION_REPORT}.json"
    csv_path = directory / f"{VisionKeys.OBJECT_DETECTION_REPORT}.csv"
    report_json = json.dumps(report, indent=4, ensure_ascii=False, allow_nan=False)
    with atomic_output(json_path, overwrite=True) as json_temp, atomic_output(csv_path, overwrite=True) as csv_temp:
        json_temp.write_text(report_json + "\n", encoding="utf-8")
        with csv_temp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report))
            writer.writeheader()
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in report.items()})
    if print_output:
        print(report_json)
    _LOGGER.info(f"📊 Object detection reports saved as '{json_path.name}' and '{csv_path.name}'.")
