from importlib import import_module
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from .._core import get_logger


_LOGGER = get_logger("Ensemble Sampling")

ClassBalance = Literal["by_model", "RAND_OVERSAMPLE", "RAND_UNDERSAMPLE", "SMOTE", "ADASYN"] | None


def training_sample(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    class_balance: ClassBalance,
    random_state: int,
    has_categoricals: bool,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Balances the current training rows and returns estimator fit arguments."""
    if class_balance is None:
        return X, y, {}
    if class_balance == "by_model":
        return X, y, {"sample_weight": compute_sample_weight(class_weight="balanced", y=y)}

    if class_balance in ("RAND_OVERSAMPLE", "RAND_UNDERSAMPLE"):
        if class_balance == "RAND_OVERSAMPLE":
            sampler_type = import_module("imblearn.over_sampling").RandomOverSampler
        else:
            sampler_type = import_module("imblearn.under_sampling").RandomUnderSampler
        sampler = sampler_type(random_state=random_state)
        # Sampling row positions preserves native categorical columns, their levels and nulls.
        positions = np.arange(len(X)).reshape(-1, 1)
        sampled, labels = sampler.fit_resample(positions, y)
        return X.iloc[np.asarray(sampled).ravel()], np.asarray(labels), {}

    if class_balance not in ("SMOTE", "ADASYN"):
        message = f"Unknown class balancing strategy: {class_balance!r}."
        _LOGGER.error(message)
        raise ValueError(message)
    if has_categoricals:
        message = f"{class_balance} interpolates numeric features. Use random sampling or by_model for categorical features."
        _LOGGER.error(message)
        raise ValueError(message)
    _, counts = np.unique(y, return_counts=True)
    if counts.min() == counts.max():
        return X, y, {}
    neighbors = min(3, int(counts.min()) - 1)
    if neighbors < 1:
        message = f"{class_balance} requires at least two training examples in each class to interpolate."
        _LOGGER.error(message)
        raise ValueError(message)

    # Integer inputs must allow fractional interpolated values in the synthetic rows.
    numeric = X.astype(np.float64)
    if not np.isfinite(numeric.to_numpy()).all():
        message = f"{class_balance} requires finite numeric features. Impute missing values or use random sampling."
        _LOGGER.error(message)
        raise ValueError(message)
    over_sampling = import_module("imblearn.over_sampling")
    if class_balance == "SMOTE":
        sampler = over_sampling.SMOTE(random_state=random_state, k_neighbors=neighbors)
    else:
        sampler = over_sampling.ADASYN(random_state=random_state, n_neighbors=neighbors)
    try:
        features, labels = sampler.fit_resample(numeric, y)
    except (ValueError, RuntimeError) as exc:
        message = f"{class_balance} could not generate synthetic rows for this training subset: {exc}"
        _LOGGER.error(message)
        raise ValueError(message) from exc
    return features, np.asarray(labels), {}
