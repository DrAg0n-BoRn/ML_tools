from __future__ import annotations

from typing import Any, TYPE_CHECKING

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
    """Builds the form using the active theme and dispatches predict and edit events."""
    import FreeSimpleGUI as sg

    rows: list[list[Any]] = []
    for field in handler.fields:
        key = ("input", field.key)
        label = f"{field.label} ({field.unit})" if field.unit else field.label
        rows.append([sg.Text(label)])
        if field.kind == "multi_binary":
            widget = sg.Listbox(
                field.choices, key=key, enable_events=True,
                select_mode=sg.LISTBOX_SELECT_MODE_MULTIPLE,
                size=(35, min(6, len(field.choices))),
            )
        elif field.kind in ("category", "one_hot") or (field.kind == "code" and field.choices):
            widget = sg.Combo(
                field.choices, key=key, readonly=field.kind != "code",
                enable_events=True, enable_per_char_events=field.kind == "code", size=(35, 8),
            )
        else:
            widget = sg.Input(key=key, enable_events=True, size=(35, 1))
        entry_row: list[Any] = [widget]
        if field.limits is not None:
            lower, upper = field.limits
            entry_row.append(sg.Text(f"{lower:g} to {upper:g}"))
        rows.append(entry_row)

    # Limit the viewport for models with many predictors while allowing small forms to fit.
    scroll = len(handler.fields) > 4 or any(field.kind == "multi_binary" for field in handler.fields)
    form = sg.Column(rows, scrollable=scroll, vertical_scroll_only=True,
                     size=(None, 340) if scroll else (None, None), expand_x=True, expand_y=scroll)
    output = sg.Multiline(
        key="result", disabled=True, write_only=True, expand_x=True,
        size=(52, min(6, max(2, len(handler.targets)))),
    )
    layout = [[form], [sg.Button("Predict", key="predict")], [sg.Text("Prediction")], [output]]
    window = sg.Window(title, layout, font=font, resizable=True)
    displayed = False
    try:
        while True:
            window_result = window.read()
            if window_result is None:
                output.update("The window returned None. See the application log for details.")
                break
            event, values = window_result
            if event == sg.WIN_CLOSED:
                break
            if event != "predict":
                if displayed and isinstance(event, tuple) and event[0] == "input":
                    output.update("")
                    displayed = False
                continue

            selection = {field.key: values[("input", field.key)] for field in handler.fields}
            try:
                predictions = handler.predict(selection)
                lines = [f"{handler.target_labels[name]}: {_format_result(predictions[name])}"
                         for name in handler.targets]
                output.update("\n".join(lines))
            except (ValueError, TypeError) as error:
                output.update(str(error) or "Check the submitted values. See the application log for details.")
            except Exception as error:
                _LOGGER.exception("Unable to predict from the submitted form.")
                output.update(str(error) or "Prediction failed. See the application log for details.")
            displayed = True
    finally:
        window.close()
