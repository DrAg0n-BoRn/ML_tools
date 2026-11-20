from importlib import import_module
from typing import TYPE_CHECKING, Any

from ._eval_regression import (
    regression_metrics,
    multi_target_regression_metrics
)

from ._eval_classification import (
    classification_metrics,
    multi_label_classification_metrics
)

from ._loss import (
    plot_losses,
)

from ._eval_sequence import (
    sequence_to_sequence_regression_metrics,
    sequence_to_sequence_classification_metrics
)

from ._eval_segmentation import (
    segmentation_metrics
)

from ._eval_distribution import (
    distribution_metrics,
    multi_target_distribution_metrics
)

from ._autoencoder_metrics import (
    autoencoder_metrics
)

from ._dit_metrics import (
    dit_generation_metrics
)

from ._shap_helper import (
    select_features_by_shap
)

from .._core import _imprimir_disponibles

if TYPE_CHECKING:
    from ._eval_object_detection import object_detection_metrics as object_detection_metrics
    from ._shap_importance import shap_summary_plot as shap_summary_plot


_TORCH_EXPORTS = {
    "object_detection_metrics": "._eval_object_detection",
    "shap_summary_plot": "._shap_importance",
}


def __getattr__(name: str) -> Any:
    """Loads a Torch-dependent evaluator when its public name is requested."""
    if name not in _TORCH_EXPORTS:
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
    function = getattr(import_module(_TORCH_EXPORTS[name], __name__), name)
    globals()[name] = function
    return function


def __dir__() -> list[str]:
    """Includes the on-demand evaluators when inspecting the module."""
    return sorted(set(globals()).union(_TORCH_EXPORTS))


__all__ = [
    # regression
    "regression_metrics",
    "multi_target_regression_metrics",
    # classification
    "classification_metrics",
    "multi_label_classification_metrics",
    # loss
    "plot_losses",
    # feature importance
    "shap_summary_plot",
    # sequence
    "sequence_to_sequence_regression_metrics",
    "sequence_to_sequence_classification_metrics",
    # vision
    "segmentation_metrics",
    "object_detection_metrics",
    # distribution
    "distribution_metrics",
    "multi_target_distribution_metrics",
    # autoencoder
    "autoencoder_metrics",
    # dit
    "dit_generation_metrics",
    # others
    "select_features_by_shap"
]


def info():
    _imprimir_disponibles(__all__)
