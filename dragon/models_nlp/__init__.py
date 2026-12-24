"""PyTorch classifiers for precomputed text features."""

from ._prototype_classifier import (
    DragonPrototypeClassifier
)

from ._fusion_classifier import (
    DragonFusionClassifier
)

from .._core import _imprimir_disponibles


__all__ = [
    "DragonPrototypeClassifier",
    "DragonFusionClassifier"
]


def info():
    _imprimir_disponibles(__all__)
