from __future__ import annotations

from typing import Any, TYPE_CHECKING

from ..GUI_schema._prediction_form import _show_prediction_form

from .._core import get_logger


if TYPE_CHECKING:
    from ._tabular_gui import DragonTabularGUI


_LOGGER = get_logger("Tabular GUI")


def _format_result(result: dict[str, Any]) -> str:
    """Formats one target using the probability of the displayed class or the regression variance."""
    if "label" in result:
        return f"{result['label']} ({result['probability']:.2%})"
    value = f"{result['value']:.8g}"
    if "variance" in result:
        value += f" (variance {result['variance']:.8g})"
    return value


def run_window(
    handler: DragonTabularGUI,
    *,
    title: str,
    theme: str | None = None,
    font: tuple[str, int] | None = None,
) -> None:
    """
    Opens the tabular prediction form and handles submissions until the window closes.

    Args:
        handler (DragonTabularGUI): Configured form and prediction handler.
        title (str): Window title.
        theme (str | None): Optional name from FreeSimpleGUI's theme list.
        font (tuple[str, int] | None): Optional window font family and point size.

    Returns:
        None: Predictions and field validation messages appear in the window.
    """
    import FreeSimpleGUI as sg

    if theme is None:
        _show_form(handler, title, font)
        return
    if theme not in sg.theme_list():
        message = f"Unknown FreeSimpleGUI theme {theme!r}."
        _LOGGER.error(message)
        raise ValueError(message)
    previous_theme = sg.theme()
    try:
        sg.theme(theme)
        _show_form(handler, title, font)
    finally:
        sg.theme(previous_theme)


def _show_form(handler: DragonTabularGUI, title: str, font: tuple[str, int] | None) -> None:
    _show_prediction_form(handler.fields, handler.targets, handler.target_labels,
                          handler.predict, _format_result, title, font)
