from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .._core import get_logger

from ._gui_fields import DragonGUIField


_LOGGER = get_logger("Prediction Form")


def _show_prediction_form(fields: Sequence[DragonGUIField],
                          targets: Sequence[str],
                          target_labels: Mapping[str, str],
                          predict: Callable,
                          format_result: Callable,
                          title: str,
                          font: tuple[str, int] | None) -> None:
    """Builds the form using the active theme and dispatches predict and edit events."""
    import FreeSimpleGUI as sg

    rows: list[list[Any]] = []
    for field in fields:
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
    scroll = len(fields) > 4 or any(field.kind == "multi_binary" for field in fields)
    form = sg.Column(rows, scrollable=scroll, vertical_scroll_only=True,
                     size=(None, 340) if scroll else (None, None), expand_x=True, expand_y=scroll)
    output = sg.Multiline(
        key="result", disabled=True, write_only=True, expand_x=True,
        size=(52, min(6, max(2, len(targets)))),
    )
    layout = [[form], [sg.Button("Predict", key="predict")], [sg.Text("Prediction")], [output]]
    window = sg.Window(title, layout, font=font, resizable=True)
    displayed = False
    try:
        while True:
            window_read = window.read()
            if window_read is None:
                output.update("The window returned None. See the application log for details.")
                break
            event, values = window_read
            if event == sg.WIN_CLOSED:
                break
            if event != "predict":
                if displayed and isinstance(event, tuple) and event[0] == "input":
                    output.update("")
                    displayed = False
                continue

            selection = {field.key: values[("input", field.key)] for field in fields}
            try:
                predictions = predict(selection)
                lines = [f"{target_labels[name]}: {format_result(predictions[name])}"
                         for name in targets]
                output.update("\n".join(lines))
            except (ValueError, TypeError) as error:
                output.update(str(error) or "Check the submitted values. See the application log for details.")
            except Exception as error:
                _LOGGER.exception("Unable to predict from the submitted form.")
                output.update(str(error) or "Prediction failed. See the application log for details.")
            displayed = True
    finally:
        window.close()
