"""Interactive predictions from finalized Torch tabular models."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from .._core import get_logger
from ..keys._keys import MLTaskKeys as T, PyTorchInferenceKeys as K
from ..GUI_schema import DragonGUISchema

if TYPE_CHECKING:
    from torch import nn
    from ..inference import DragonInferenceHandler


_LOGGER = get_logger("Tabular GUI")


def _invalid(message: str) -> ValueError:
    _LOGGER.error(message)
    return ValueError(message)


class DragonTabularGUI:
    """
    Builds a prediction form from a Torch tabular FinalizedFile. Supports regression,
    distribution regression, binary/multiclass classification and multiple outputs.
    Read fields for the form controls, call predict() from a custom interface, or
    call run() to open the desktop window.
    """

    def __init__(self, handler: DragonInferenceHandler, *, presentation: DragonGUISchema | str | Path | None = None):
        from ..inference import DragonInferenceHandler

        if not isinstance(handler, DragonInferenceHandler) or handler.schema is None or not handler.target_ids:
            raise _invalid("The tabular GUI requires a DragonInferenceHandler with its saved FeatureSchema and targets.")
        self._handler = handler
        self.schema = handler.schema
        self.targets = tuple(handler.target_ids)
        self._form = DragonGUISchema.from_source(presentation).bind(self.schema, self.targets)
        self.fields = self._form.fields
        self.target_labels = self._form.target_labels
        categories = set(self.schema.categorical_feature_names)
        self._category_positions = [(index, name) for index, name in enumerate(self.schema.feature_names)
                                    if name in categories]

    @classmethod
    def from_finalizedfile(
        cls, filepath: str | Path, *, presentation: DragonGUISchema | str | Path | None = None,
        device: str = "cpu", model: nn.Module | None = None,
    ) -> Self:
        """
        Restores a tabular inference handler and builds its form.

        Args:
            filepath (str | Path): Trusted Torch tabular FinalizedFile.
                Alternatively, pass a trusted directory containing exactly one file
                whose name starts with "DragonFinalizedFile".
            presentation (DragonGUISchema | str | Path | None): Optional display settings or JSON path.
            device (str): Torch inference device.
            model (nn.Module | None): Custom architecture if the loader needs an explicit model.

        Returns:
            DragonTabularGUI: Form ready for a single-row prediction.
        """
        from ..inference import DragonInferenceHandler

        return cls(DragonInferenceHandler.from_finalizedfile(filepath, device=device, model=model),
                   presentation=presentation)

    @classmethod
    def from_inference(cls, handler: DragonInferenceHandler, *,
                       presentation: DragonGUISchema | str | Path | None = None) -> Self:
        """Uses an already loaded tabular inference handler and optional presentation settings."""
        return cls(handler, presentation=presentation)

    def process_features(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """Validates field values and returns the named, unscaled model inputs with original category labels."""
        return self._form.process_features(values)

    def predict(self, values: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """
        Predicts one row using the fitted encodings and scalers.

        Args:
            values (Mapping[str, Any]): Values keyed by field.key. Use displayed labels for
                selectors and model-ready numeric values for continuous features and embeddings.

        Returns:
            dict[str, dict[str, Any]]: One result per saved target. Classification returns
                'label' and the probability of the displayed class. Regression returns
                'value' and, for distribution models, 'variance'.
        """
        row = self.process_features(values)
        for name, mapping in (self.schema.categorical_mappings or {}).items():
            row[name] = mapping[row[name]]
        try:
            with np.errstate(over="ignore"):
                features = np.asarray(list(row.values()), dtype=np.float32)
        except OverflowError as error:
            raise _invalid("A feature value exceeds the float32 range of the model.") from error
        if not np.isfinite(features).all():
            raise _invalid("The model requires finite feature values representable as float32.")
        for index, name in self._category_positions:
            if int(features[index]) != int(row[name]):
                raise _invalid(f"Category code {row[name]!r} for {name!r} cannot be represented exactly as float32.")

        result = self._handler.predict_numpy(features)
        if self._handler.task in (T.REGRESSION, T.MULTITARGET_REGRESSION):
            means = np.asarray(result[K.PREDICTIONS]).reshape(-1)
            outputs = {name: {"value": float(value)} for name, value in zip(self.targets, means, strict=True)}
            if K.VARIANCE in result:
                variances = np.asarray(result[K.VARIANCE]).reshape(-1)
                for name, variance in zip(self.targets, variances, strict=True):
                    outputs[name]["variance"] = float(variance)
            return outputs

        labels = np.asarray(result[K.LABELS]).reshape(-1)
        probabilities = np.asarray(result[K.PROBABILITIES]).reshape(-1)
        if self._handler.task == T.MULTICLASS_CLASSIFICATION:
            label = int(labels.item())
            return {self.targets[0]: {"label": result[K.LABEL_NAMES], "probability": float(probabilities[label])}}

        predictions = {}
        for name, label, positive in zip(self.targets, labels, probabilities, strict=True):
            confidence = float(positive) if label == 1 else 1 - float(positive)
            predictions[name] = {"label": result.get(K.LABEL_NAMES, int(label)), "probability": confidence}
        return predictions

    def run(self, *, title: str = "Tabular prediction", theme: str | None = None,
            font: tuple[str, int] | None = None) -> None:
        """Opens the desktop form with an optional title, FreeSimpleGUI theme and font."""
        from ._window import run_window

        run_window(self, title=title, theme=theme, font=font)
