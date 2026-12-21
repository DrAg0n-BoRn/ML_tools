"""Desktop and programmatic predictions for finalized sequence models."""

from __future__ import annotations

from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

import numpy as np
import pandas as pd

from .._core import get_logger
from .._helpers import _validate_csv
from ..keys._keys import MLTaskKeys as T, PyTorchCheckpointKeys as K
from ..schema import FeatureSchema

if TYPE_CHECKING:
    from torch import nn
    from ..inference_sequence import DragonSequenceAutoregressiveHandler, DragonSequenceExogenousHandler


_LOGGER = get_logger("Sequence GUI")
_Table = pd.DataFrame | np.ndarray | str | Path
_CategoryMode = Literal["raw", "encoded"]


def _invalid(message: str) -> ValueError:
    _LOGGER.error(message)
    return ValueError(message)


class DragonSequenceGUI:
    """
    Predicts a single historical window or forecasts multiple future steps.

    History and future data can be named DataFrames, CSV paths, or two-dimensional
    NumPy arrays in schema order. Rows are chronological, oldest first. Omitted
    history uses the unscaled, encoded window saved during finalization.

    Supply uncompressed UTF-8 CSV files with unique, nonblank column names.
    Every record must match the header's field count, including empty fields
    and columns the model ignores. This check covers the entire file.
    """

    def __init__(self, handler: DragonSequenceAutoregressiveHandler | DragonSequenceExogenousHandler):
        from ..inference_sequence import DragonSequenceAutoregressiveHandler, DragonSequenceExogenousHandler

        if not isinstance(handler, (DragonSequenceAutoregressiveHandler, DragonSequenceExogenousHandler)):
            raise _invalid("A Dragon autoregressive or exogenous sequence inference handler is required.")
        length = handler.sequence_length
        if not isinstance(length, int) or isinstance(length, bool) or length < 1:
            raise _invalid("The sequence handler must specify a positive sequence_length.")
        self.handler = handler
        self.schema = handler.schema
        self.sequence_length = length
        self.targets = tuple(handler.target_names)
        self.feature_names = self.schema.feature_names
        self.exogenous_names = tuple(name for name in self.feature_names if name not in self.targets)
        self._exogenous = isinstance(handler, DragonSequenceExogenousHandler)
        self.history_names = self.exogenous_names if self._exogenous else self.feature_names

    @classmethod
    def from_finalizedfile(cls, filepath: str | Path, *, device: str = "cpu",
                           model: nn.Module | None = None) -> Self:
        """
        Opens a finalized sequence model and selects its saved prediction mode.

        Args:
            filepath (str | Path): Trusted Torch v2 FinalizedFile.
                Alternatively, pass a trusted directory containing exactly one file
                whose name starts with "DragonFinalizedFile".
            device (str): Device accepted by the inference handler.
            model (nn.Module | None): Optional architecture for a custom model.

        Returns:
            DragonSequenceGUI: Sequence prediction interface.
        """
        from ..ML_finalize_handler import FinalizedFileHandler
        from ..inference_sequence import DragonSequenceAutoregressiveHandler, DragonSequenceExogenousHandler

        saved = FinalizedFileHandler(filepath, require_bundle=True)
        if saved.task in (T.AUTOREGRESSIVE_SEQUENCE_VALUE, T.AUTOREGRESSIVE_SEQUENCE_SEQUENCE):
            handler_type = DragonSequenceAutoregressiveHandler
        elif saved.task in (T.EXOGENOUS_SEQUENCE_VALUE, T.EXOGENOUS_SEQUENCE_SEQUENCE):
            handler_type = DragonSequenceExogenousHandler
        else:
            raise _invalid(f"Expected a sequence FinalizedFile. Received task {saved.task!r}.")
        handler = handler_type(model=saved.build_model(model), state_dict=saved,
                               schema=FeatureSchema.from_dict(saved.bundle[K.SCHEMA]),
                               scaler=None, device=device)
        return cls(handler)

    @classmethod
    def from_inference(cls, handler: DragonSequenceAutoregressiveHandler | DragonSequenceExogenousHandler) -> Self:
        """Uses an existing sequence inference handler and its fitted preprocessing."""
        return cls(handler)

    def _table(self, source: _Table, *, history: bool, rows: int, mode: _CategoryMode) -> pd.DataFrame:
        """
        Return the last history rows or first future rows in model input order.

        Validate the entire CSV before selecting columns. Read history in chunks
        and load only the requested future rows. A blank record in a single-column
        CSV occupies a time step. Convert values in the selected window.
        """
        if mode not in ("raw", "encoded"):
            raise _invalid("categorical_input must be 'raw' or 'encoded'.")
        required = self.history_names if history else self.exogenous_names
        role = "history" if history else "future_exogenous"
        if isinstance(source, (str, Path)):
            path = Path(source).expanduser().resolve(strict=True)
            validation = _validate_csv(path)
            if validation.error is not None:
                raise _invalid(f"Failed to load {role}. {validation.error}")
            if not set(required).issubset(validation.header):
                raise _invalid(f"{role} requires columns {list(required)}.")
            if history:
                frame = pd.DataFrame(columns=list(required))
                with pd.read_csv(path, usecols=list(required), dtype=str, keep_default_na=False,
                                 skiprows=validation.leading_blank_lines, skip_blank_lines=validation.skip_blank_lines,
                                 chunksize=max(rows, 8192)) as chunks:
                    for chunk in chunks:
                        if len(chunk) >= rows:
                            frame = chunk.tail(rows)
                        elif len(chunk):
                            frame = pd.concat([frame.tail(rows - len(chunk)), chunk], ignore_index=True)
            else:
                frame = pd.read_csv(path, usecols=list(required), dtype=str, keep_default_na=False,
                                    skiprows=validation.leading_blank_lines, skip_blank_lines=validation.skip_blank_lines,
                                    nrows=rows)
        elif isinstance(source, pd.DataFrame):
            frame = source
        elif isinstance(source, np.ndarray):
            columns = required
            if history and source.ndim == 2 and source.shape[1] == len(self.feature_names):
                columns = self.feature_names
            if source.ndim != 2 or source.shape[1] != len(columns):
                raise _invalid(f"{role} must be a two-dimensional array with columns in this order: {list(required)}.")
            frame = pd.DataFrame(source, columns=list(columns))
        else:
            raise _invalid(f"{role} must be a DataFrame, CSV path or two-dimensional NumPy array.")
        if not frame.columns.is_unique:
            raise _invalid(f"Column names in {role} must be unique.")
        missing = [name for name in required if name not in frame.columns]
        if missing:
            raise _invalid(f"{role} is missing required columns: {missing}.")
        if len(frame) < rows:
            raise _invalid(f"{role} needs at least {rows} chronological rows. Received {len(frame)}.")
        frame = frame.iloc[-rows:] if history else frame.iloc[:rows]
        encoded = {}
        mappings = self.schema.categorical_mappings or {}
        cardinalities = self.schema.categorical_index_map or {}
        categories = set(self.schema.categorical_feature_names)
        positions = {name: pos for pos, name in enumerate(self.feature_names)}
        for name in required:
            values = frame[name]
            if (pd.api.types.is_datetime64_any_dtype(values.dtype) or pd.api.types.is_timedelta64_dtype(values.dtype)
                    or pd.api.types.is_complex_dtype(values.dtype)):
                raise _invalid(f"{role} requires real numeric values or declared categories for {name!r}.")
            if name in categories:
                mapping = mappings.get(name)
                if mode == "raw" and mapping is not None:
                    values = values.astype("string").map(mapping)
                    if values.isna().any():
                        raise _invalid(f"{role} contains a missing or unknown category for {name!r}.")
                else:
                    codes = pd.to_numeric(values, errors="coerce")
                    if pd.api.types.is_complex_dtype(codes.dtype):
                        raise _invalid(f"{role} requires integer category codes for {name!r}.")
                    valid = (codes.isin(mapping.values()) if mapping is not None else
                             codes.between(0, cardinalities.get(positions[name], 0) - 1) & codes.mod(1).eq(0))
                    if not valid.all() or codes.isna().any():
                        raise _invalid(f"{role} contains an invalid category code for {name!r}.")
                    values = codes
            try:
                with np.errstate(over="ignore", invalid="ignore"):
                    numeric = pd.to_numeric(values, errors="raise")
                    if pd.api.types.is_complex_dtype(numeric.dtype):
                        raise ValueError("Complex inputs are unsupported.")
                    column = numeric.to_numpy(dtype=np.float32, na_value=np.nan)
            except (TypeError, ValueError, OverflowError) as error:
                raise _invalid(f"{role} requires numeric values for {name!r}.") from error
            if not np.isfinite(column).all():
                raise _invalid(f"{role} contains nonfinite or out-of-range values in {name!r}.")
            if name in categories:
                # Every integer below this magnitude is exactly representable in float32.
                large = np.abs(column) >= 2**24
                if large.any() and any(int(value) != int(converted)
                                       for value, converted in zip(values[large], column[large])):
                    raise _invalid(f"{role} contains a category code in {name!r} that float32 cannot represent exactly.")
            encoded[name] = column

        result = pd.DataFrame(encoded)
        if history and self._exogenous:
            # The native handler scales the full schema width, then discards all target slots.
            return result.reindex(columns=self.feature_names, fill_value=0.0)
        return result

    def _history(self, history: _Table | None, mode: _CategoryMode) -> np.ndarray:
        if mode not in ("raw", "encoded"):
            raise _invalid("categorical_input must be 'raw' or 'encoded'.")
        if history is not None:
            return self._table(history, history=True, rows=self.sequence_length, mode=mode).to_numpy(dtype=np.float32)
        saved = self.handler.initial_sequence
        if saved is None:
            raise _invalid("Supply historical rows. This FinalizedFile has no saved initial sequence.")
        if saved.shape != (self.sequence_length, len(self.feature_names)):
            raise _invalid("The saved initial sequence shape differs from the model's schema or sequence length.")
        return saved

    def predict(self, history: _Table | None = None, *, categorical_input: _CategoryMode = "raw",
                decode: bool = True) -> pd.DataFrame:
        """
        Predicts the latest window, returning one row per output position and one column per target.

        Args:
            history (DataFrame | ndarray | str | Path | None): Chronological history. At least
                sequence_length rows are required. Exogenous models only require the non-target
                columns. CSV structure is checked across the entire file before the last
                sequence_length rows are used. None uses the saved window.
            categorical_input (str): 'raw' for original labels or 'encoded' for saved integer
                codes. A feature with only a cardinality always takes zero-based codes.
            decode (bool): Restore original labels for mapped categorical targets.

        Returns:
            DataFrame: One row for sequence-to-value, or sequence_length rows for sequence-to-sequence.
                A sequence-to-sequence output follows the model's shifted training window.
        """
        window = self._history(history, categorical_input)
        predictions = self.handler.predict_numpy(window)
        rows = 1 if self.handler.task in (T.AUTOREGRESSIVE_SEQUENCE_VALUE, T.EXOGENOUS_SEQUENCE_VALUE) else self.sequence_length
        columns = {target: np.asarray(predictions[target]).reshape(-1) for target in self.targets}
        if any(len(values) != rows for values in columns.values()):
            raise _invalid(f"The sequence model must return {rows} prediction(s) per target for this window.")
        result = pd.DataFrame(columns, index=pd.RangeIndex(1, rows + 1, name="position"))
        return self.handler.decode_predictions(result) if decode else result

    def forecast(self, n_steps: int = 1, *, history: _Table | None = None, future_exogenous: _Table | None = None,
                 categorical_input: _CategoryMode = "raw", decode: bool = True) -> pd.DataFrame:
        """
        Advances the saved sequence model through a forecasting horizon.

        Both CSV files are checked for valid headers and consistent field counts,
        including records before the history window and beyond the forecast horizon.
        Malformed records raise ValueError before forecasting.

        Args:
            n_steps (int): Number of future steps.
            history (DataFrame | ndarray | str | Path | None): Historical window, as in predict().
            future_exogenous (DataFrame | ndarray | str | Path | None): Known future values for
                each non-target feature. The first n_steps rows are used in chronological order.
            categorical_input (str): Raw labels or encoded category codes in user-supplied tables.
            decode (bool): Restore saved category labels in the result.

        Returns:
            DataFrame: One row per forecast step and one column per target, in saved target order.
        """
        if isinstance(n_steps, bool) or not isinstance(n_steps, Integral) or int(n_steps) < 1:
            raise _invalid("n_steps must be a positive integer.")
        steps = int(n_steps)
        window = self._history(history, categorical_input)
        if self.exogenous_names:
            if future_exogenous is None:
                raise _invalid(f"Supply {steps} rows of future data for: {list(self.exogenous_names)}.")
            future = self._table(future_exogenous, history=False, rows=steps, mode=categorical_input)
            result = self.handler.forecast(n_steps=steps, future_exogenous=future, initial_sequence=window)
        else:
            from ..inference_sequence import DragonSequenceAutoregressiveHandler

            if future_exogenous is not None:
                raise _invalid("This sequence model has no exogenous features.")
            if not isinstance(self.handler, DragonSequenceAutoregressiveHandler):
                raise _invalid("An exogenous model requires at least one non-target feature.")
            result = self.handler.forecast(n_steps=steps, future_exogenous=None, initial_sequence=window)
        result = result.loc[:, list(self.targets)]
        result.index = pd.RangeIndex(1, steps + 1, name="step")
        return self.handler.decode_predictions(result) if decode else result

    def run(self, *, title: str = "Sequence prediction", n_steps: int = 1,
            theme: str | None = None, font: tuple[str, int] | None = None) -> None:
        """
        Opens the desktop form for selecting history, future exogenous data and a forecasting horizon.

        Args:
            title (str): Window title.
            n_steps (int): Initial forecast horizon that the user can edit.
            theme (str | None): Optional FreeSimpleGUI theme.
            font (tuple[str, int] | None): Optional font family and size.
        """
        from ._window import run_window

        run_window(self, title=title, n_steps=n_steps, theme=theme, font=font)
