from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import pandas as pd

from .._core import get_logger
from ..ensemble_inference import DragonEnsembleInference
from ..GUI_schema import DragonGUISchema


_LOGGER = get_logger("Ensemble GUI")
_Presentation = DragonGUISchema | str | Path | None


class DragonEnsembleGUI:
    """
    Builds a prediction form from an ensemble model and its saved feature schema.

    Args:
        handler (DragonEnsembleInference): Inference handler for one saved estimator.
        presentation (DragonGUISchema | str | Path | None): Optional display settings
            or a saved presentation JSON file.
    """

    def __init__(self, handler: DragonEnsembleInference, *, presentation: _Presentation = None):
        if not isinstance(handler, DragonEnsembleInference):
            message = "DragonEnsembleGUI requires a DragonEnsembleInference handler."
            _LOGGER.error(message)
            raise TypeError(message)
        self._handler = handler
        settings = DragonGUISchema.from_source(presentation)
        self._form = settings.bind(handler.schema, (handler.target,), allow_empty_categories=True)
        self.schema = self._form.schema
        self.targets = self._form.targets
        self.target_labels = self._form.target_labels
        self.fields = self._form.fields

    @classmethod
    def from_finalizedfile(cls, filepath: str | Path, *, presentation: _Presentation = None) -> Self:
        """
        Loads a trusted ensemble FinalizedFile and creates its single-row form.

        Args:
            filepath (str | Path): Joblib artifact written by DragonEnsembleTrainer.finalize().
                Alternatively, pass a trusted directory containing exactly one file
                whose name starts with "DragonFinalizedFile".
            presentation (DragonGUISchema | str | Path | None): Optional display settings or JSON path.

        Returns:
            DragonEnsembleGUI: Form bound to the saved estimator.
        """
        return cls(DragonEnsembleInference.from_finalizedfile(filepath), presentation=presentation)

    @classmethod
    def from_inference(cls, handler: DragonEnsembleInference, *, presentation: _Presentation = None) -> Self:
        """
        Builds a form using an already loaded ensemble inference handler.

        Args:
            handler (DragonEnsembleInference): The loaded inference handler.
            presentation (DragonGUISchema | str | Path | None): Optional display settings or JSON path.

        Returns:
            DragonEnsembleGUI: Form using the supplied estimator.
        """
        return cls(handler, presentation=presentation)

    def process_features(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """
        Validates a form submission and resolves its display labels to original feature values.

        Args:
            values (Mapping[str, Any]): Form values keyed by field.key.

        Returns:
            dict[str, Any]: One named row in model feature order. Mapped categorical fields
                retain their original category labels until predict() prepares the estimator input.
        """
        return self._form.process_features(values)

    def predict(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """
        Predicts one sample using the saved categorical input representation.

        Args:
            values (Mapping[str, Any]): Values for the controls listed in fields.

        Returns:
            dict[str, Any]: A dictionary keyed by the saved target name. Regression returns
                'value'. Classification returns 'label' and the probability of the displayed label.
        """
        row = self.process_features(values)
        if self._handler.categorical_input == "encoded":
            for name, mapping in (self.schema.categorical_mappings or {}).items():
                if row[name] is not None:
                    row[name] = mapping[row[name]]
        if self._handler.classes is None:
            return {self._handler.target: {"value": float(self._handler.predict(row))}}
        decisions, probabilities = self._handler.predict_batch_with_proba(pd.DataFrame([row]))
        label = decisions.iloc[0]
        probability = probabilities[label].to_numpy(dtype=float).item()
        return {self._handler.target: {"label": label, "probability": probability}}

    def run(self, *, title: str = "Ensemble prediction", theme: str | None = None,
            font: tuple[str, int] | None = None) -> None:
        """
        Opens the desktop prediction form and runs it until the window closes.

        Args:
            title (str): Window title.
            theme (str | None): Optional FreeSimpleGUI theme name.
            font (tuple[str, int] | None): Optional window font family and point size.
        """
        from ._gui_window import run_window

        run_window(self, title=title, theme=theme, font=font)
