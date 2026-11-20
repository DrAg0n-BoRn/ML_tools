from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING, Any

from PIL import Image

from .._core import get_logger
from ..keys._keys import ObjectDetectionKeys as D, PyTorchInferenceKeys as K

if TYPE_CHECKING:
    from ._vision_gui import DragonVisionGUI


_LOGGER = get_logger("Vision GUI")


def _summary(result: dict[str, Any]) -> str:
    if "confidence" in result:
        return f"{result[K.LABEL_NAMES]} ({result['confidence']:.2%})"
    if "pixel_counts" in result:
        return "\n".join(f"{name}: {count:,} pixels" for name, count in result["pixel_counts"].items())
    lines = [f"{name} ({score:.2%})" for name, score in zip(result[K.LABEL_NAMES], result[D.SCORES])]
    return "\n".join(lines) if lines else "No detections."


def run_window(gui: DragonVisionGUI, *, title: str, theme: str | None, font: tuple[str, int] | None) -> None:
    """Displays the model's full-image predictions using an in-memory thumbnail for viewing."""
    import FreeSimpleGUI as sg

    if theme is None:
        _show(gui, title, font)
        return
    if theme not in sg.theme_list():
        message = f"Unknown FreeSimpleGUI theme {theme!r}."
        _LOGGER.error(message)
        raise ValueError(message)
    previous = sg.theme()
    try:
        sg.theme(theme)
        _show(gui, title, font)
    finally:
        sg.theme(previous)


def _show(gui: DragonVisionGUI, title: str, font: tuple[str, int] | None) -> None:
    """Builds the window in the active theme and processes image submissions."""
    import FreeSimpleGUI as sg

    preview = sg.Image(visible=False)
    details = sg.Multiline(disabled=True, write_only=True, size=(64, 4), expand_x=True)
    layout = [
        [sg.Text("Image"), sg.Input(key="path", enable_events=True, expand_x=True),
         sg.FileBrowse(target="path", file_types=(("Images", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp"),
                                                  ("All files", "*")))],
        [sg.Button("Predict")], [preview], [details],
    ]
    window = sg.Window(title, layout, font=font, resizable=True)
    try:
        while True:
            window_result = window.read()
            if window_result is None:
                _LOGGER.error("The window returned None. See the application log for details.")
                details.update("The window returned None. See the application log for details.")
                break
            event, values = window_result
            if event == sg.WIN_CLOSED:
                break
            if event == "path":
                preview.update(visible=False)
                details.update("")
            if event != "Predict":
                continue
            if not values["path"]:
                details.update("Choose an image file.")
                continue
            try:
                overlay, result = gui.predict(values["path"])
                overlay.thumbnail((720, 440), Image.Resampling.LANCZOS)
                with BytesIO() as buffer:
                    overlay.save(buffer, format="PNG")
                    preview.update(data=buffer.getvalue(), visible=True)
                details.update(_summary(result))
            except Exception as error:
                _LOGGER.exception("Unable to predict or display the selected image.")
                preview.update(visible=False)
                details.update(str(error) or "Prediction failed. See the application log for details.")
    finally:
        window.close()
