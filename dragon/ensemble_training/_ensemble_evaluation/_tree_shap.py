from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..._core import get_logger
from ...keys._keys import SHAPKeys
from ._metrics import _class_ids


_LOGGER = get_logger("Ensemble SHAP")


def _contributions(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Returns Tree SHAP values with dimensions (samples, features, outputs)."""
    backend = type(model).__module__.split(".", 1)[0]
    if backend == "catboost":
        from catboost import Pool

        pool = Pool(X, cat_features=model.get_cat_feature_indices())
        # Native contributions have one trailing bias column per output.
        values = np.asarray(model.get_feature_importance(pool, type="ShapValues"))[..., :-1]
        if values.ndim == 3:
            values = np.swapaxes(values, 1, 2)
    elif backend == "xgboost":
        from xgboost import DMatrix

        matrix = DMatrix(X, enable_categorical=True, missing=model.missing, nthread=model.n_jobs)
        values = model.get_booster().predict(matrix, pred_contribs=True, strict_shape=True)
        values = np.swapaxes(values[..., :-1], 1, 2)
    else:
        from shap import TreeExplainer

        raw = TreeExplainer(model, feature_perturbation="tree_path_dependent").shap_values(X)
        values = np.stack(raw, axis=-1) if isinstance(raw, list) else np.asarray(raw)

    values = np.asarray(values)
    if values.ndim == 2:
        values = values[:, :, np.newaxis]
    if values.ndim != 3 or values.shape[:2] != X.shape:
        message = f"Unexpected SHAP shape {values.shape} for feature matrix {X.shape}."
        _LOGGER.error(message)
        raise ValueError(message)
    return values


def tree_shap(
    model: Any,
    X: pd.DataFrame,
    *,
    class_names: Sequence[Any] | None = None,
    save_dir: str | Path | None = None,
) -> pd.DataFrame:
    """
    Returns mean absolute Tree SHAP contributions for each named feature and output.

    Contributions use the model's raw prediction scale. A binary classifier with a
    single margin explains its second fitted class. When a directory is supplied,
    writes the table and separate bar and beeswarm plots for each explained output.
    """
    if X.empty:
        message = "Tree SHAP requires at least one row and one feature to explain."
        _LOGGER.error(message)
        raise ValueError(message)
    values = _contributions(model, X)
    if class_names is None:
        outputs = ["prediction"]
    else:
        ids = _class_ids(model, len(class_names))
        if len(ids) == 2 and values.shape[2] == 1:
            ids = ids[1:]
        outputs = [str(class_names[class_id]) for class_id in ids]
    if values.shape[2] != len(outputs):
        message = "The SHAP output count differs from the model's fitted outputs."
        _LOGGER.error(message)
        raise ValueError(message)

    directory = Path(save_dir) if save_dir is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)

    tables = []
    for index, name in enumerate(outputs):
        contributions = values[:, :, index]
        table = pd.DataFrame({
            "output": name,
            SHAPKeys.FEATURE_COLUMN: X.columns,
            SHAPKeys.SHAP_VALUE_COLUMN: np.abs(contributions).mean(axis=0),
        })
        tables.append(table.sort_values(SHAPKeys.SHAP_VALUE_COLUMN, ascending=False, kind="stable"))
        if directory is not None:
            _save_plots(X, contributions, name, index, directory)

    summary = pd.concat(tables, ignore_index=True)
    if directory is not None:
        summary.to_csv(directory / f"{SHAPKeys.SAVENAME}.csv", index=False)
    return summary


def _save_plots(X: pd.DataFrame, values: np.ndarray, name: str, index: int, directory: Path) -> None:
    import matplotlib.pyplot as plt
    from shap import summary_plot

    for kind in ("bar", "dot"):
        with plt.rc_context():
            figure = plt.figure()
            try:
                summary_plot(values, X, plot_type=kind, show=False, max_display=20)
                figure.axes[0].set_title(f"Tree SHAP — {name}")
                figure.savefig(directory / f"shap_{index}_{kind}.svg", bbox_inches="tight")
            finally:
                plt.close(figure)
