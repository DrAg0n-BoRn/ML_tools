from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING

from .._core import get_logger

if TYPE_CHECKING:
    from ._sequence_gui import DragonSequenceGUI


_LOGGER = get_logger("Sequence GUI")


def run_window(gui: DragonSequenceGUI, *, title: str, n_steps: int, theme: str | None,
               font: tuple[str, int] | None) -> None:
    """Displays the sequence controls and results for an already loaded model."""
    import FreeSimpleGUI as sg

    if isinstance(n_steps, bool) or not isinstance(n_steps, Integral) or int(n_steps) < 1:
        _LOGGER.error("n_steps must be a positive integer.")
        raise ValueError("n_steps must be a positive integer.")
    if theme is None:
        _show_form(gui, title, n_steps, font)
        return
    if theme not in sg.theme_list():
        message = f"Unknown FreeSimpleGUI theme {theme!r}."
        _LOGGER.error(message)
        raise ValueError(message)
    previous_theme = sg.theme()
    try:
        sg.theme(theme)
        _show_form(gui, title, n_steps, font)
    finally:
        sg.theme(previous_theme)


def _show_form(gui: DragonSequenceGUI, title: str, n_steps: int, font: tuple[str, int] | None) -> None:
    """Builds the sequence controls using the selected theme."""
    import FreeSimpleGUI as sg

    file_types = (("CSV files", "*.csv"), ("All files", "*.*"))
    has_history = gui.handler.initial_sequence is not None
    history_hint = "Leave blank to use the saved window." if has_history else "Select a history file to begin."
    status = sg.Text("", key="status", expand_x=True)
    results = sg.Table(values=[], headings=["Position", *gui.targets], key="results",
                       num_rows=10, expand_x=True, expand_y=True, auto_size_columns=True, justification="left")
    layout = [
        [sg.Text(f"{gui.handler.task}  |  Window length: {gui.sequence_length}")],
        [sg.Text(f"History CSV (oldest first). {history_hint}")],
        [sg.Input(key="history", expand_x=True, enable_events=True),
         sg.FileBrowse(target="history", file_types=file_types)],
        [sg.Text("Input categories"),
         sg.Combo(("raw", "encoded"), default_value="raw", readonly=True, key="mode", enable_events=True),
         sg.Checkbox("Show category labels", default=True, key="decode", enable_events=True)],
    ]
    if gui.exogenous_names:
        layout += [
            [sg.Text("Future exogenous CSV for forecasting")],
            [sg.Input(key="future", expand_x=True, enable_events=True),
             sg.FileBrowse(target="future", file_types=file_types)],
        ]
    layout += [
        [sg.Button("Predict window", key="predict"), sg.Text("Forecast steps"),
         sg.Input(str(n_steps), key="steps", size=(7, 1), enable_events=True),
         sg.Button("Forecast", key="forecast"), sg.Button("Input columns", key="columns")],
        [status],
        [results],
    ]
    window = sg.Window(title, layout, resizable=True, font=font)
    try:
        while True:
            window_result = window.read()
            if window_result is None:
                _LOGGER.error("The sequence window returned no event.")
                break
            event, values = window_result
            if event == sg.WIN_CLOSED:
                break
            if event == "columns":
                lines = [f"History columns ({gui.sequence_length} rows required):", *gui.history_names]
                if gui.exogenous_names:
                    lines.extend(["", "Future exogenous columns:", *gui.exogenous_names])
                sg.popup_scrolled("\n".join(lines), title="Model inputs")
                continue
            results.update(values=[])
            status.update("")
            if event not in ("predict", "forecast"):
                continue
            try:
                if not isinstance(values, dict):
                    raise ValueError("The sequence window returned no input values.")
                history = values["history"].strip() or None
                if event == "predict":
                    result = gui.predict(history, categorical_input=values["mode"], decode=values["decode"])
                else:
                    future = values.get("future", "").strip() or None
                    try:
                        steps = int(values["steps"])
                    except (TypeError, ValueError) as error:
                        raise ValueError("Forecast steps must be a positive integer.") from error
                    result = gui.forecast(steps, history=history, future_exogenous=future,
                                          categorical_input=values["mode"], decode=values["decode"])
                results.update(values=list(result.itertuples(index=True, name=None)))
                label = "Window prediction" if event == "predict" else "Forecast"
                status.update(f"{label} ({len(result)} rows)")
            except (ValueError, TypeError, OSError) as error:
                status.update(str(error) or "Check the selected files and inputs.")
            except Exception as error:
                _LOGGER.exception("Sequence prediction failed.")
                status.update(str(error) or "Prediction failed. See the application log for details.")
    finally:
        window.close()
