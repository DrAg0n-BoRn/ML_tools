"""Console summary for a successfully saved PyTorch FinalizedFile."""
from pathlib import Path
from textwrap import fill
from typing import Any

from ..keys._keys import MLTaskKeys as T, PyTorchCheckpointKeys as K
from ..path_manager import get_size


def _print_finalized_summary(path: Path, data: dict[str, Any]) -> None:
    """Show the validated bundle's inference settings and artifacts without reading its weights again."""
    task = data[K.TASK]
    architecture = data[K.MODEL_ARCHITECTURE]
    targets = data.get(K.TARGET_NAMES) or []
    divider = "─" * 64
    lines = [f"\n🐲 Dragon ML · FinalizedFile v{data[K.FORMAT_VERSION]}", divider]

    def row(label: str, value: object) -> None:
        indent = f"  {label:<25}"
        lines.append(fill(str(value), width=len(divider), initial_indent=indent,
                          subsequent_indent=" " * len(indent), max_lines=2, placeholder="…"))

    row("Model", architecture["model"].split(".")[-1])
    row("Task", task.capitalize())
    if targets:
        names = ", ".join(targets[:3])
        if len(targets) > 3:
            names += f" (+{len(targets) - 3} more)"
        row("Target" if len(targets) == 1 else "Targets", names)
    row("Epoch", data[K.EPOCH])
    row("File size", get_size(path, print_result=False))
    lines.append(divider)

    included = "✅ Included"
    row("Model weights", included if data[K.MODEL_STATE] else "Empty state dictionary")
    row("Model architecture", included if architecture["config"] is not None else "Supply model= when loading")
    if data[K.SCHEMA] is not None:
        count = len(data[K.FEATURE_NAMES])
        row("Feature schema", f"✅ {count} feature" if count == 1 else f"✅ {count} features")
        row("Feature scaler", included if data[K.FEATURE_SCALING_ENABLED] else "Disabled")
    if (data[K.TARGET_SCALING_ENABLED] or task in (T.REGRESSION, T.MULTITARGET_REGRESSION)
            or task in T.ALL_SEQUENCE_TASKS or (task == T.DIFFUSION and targets)):
        row("Target scaler", included if data[K.TARGET_SCALING_ENABLED] else "Disabled")
    class_map = data.get(K.CLASS_MAP)
    if isinstance(class_map, dict) and class_map:
        count = len(class_map)
        row("Class map", f"✅ {count} class" if count == 1 else f"✅ {count} classes")
    if data[K.TRANSFORM_RECIPE] is not None:
        row("Image transforms", included)
        row("Input channels", data[K.IN_CHANNELS])
    if task in T.ALL_BINARY_TASKS:
        row("Binary threshold", data[K.CLASSIFICATION_THRESHOLD])
    if data[K.DISTRIBUTION_MODE]:
        row("Distribution mode", "Enabled")
    if task in T.ALL_SEQUENCE_TASKS:
        row("Sequence length", data[K.SEQUENCE_LENGTH])
        row("Target types", ", ".join(dict.fromkeys(data[K.TARGET_TYPES].values())))
        row("Initial sequence", included if data.get(K.INITIAL_SEQUENCE) is not None else "Not supplied")
    if task == T.DIFFUSION:
        row("Guidance", "Enabled" if targets else "Disabled")
    if K.AUTOENCODER_FINGERPRINT in data:
        row("Autoencoder fingerprint", data[K.AUTOENCODER_FINGERPRINT][:16] + "…")
    if data[K.CUSTOM_METADATA]:
        row("Custom metadata", included)

    # Keep the complete path on one line so it can be copied directly.
    lines.extend([divider, "  Saved to", f"  {path}"])
    summary = "\n".join(lines)
    try:
        print(summary)
    except UnicodeEncodeError:
        # Redirected output on some terminals only supports ASCII.
        plain = summary.replace("─", "-").replace("✅", "[OK]").replace("🐲 ", "").replace(" · ", " - ")
        print(plain.replace("…", "...").encode("ascii", "backslashreplace").decode("ascii"))
