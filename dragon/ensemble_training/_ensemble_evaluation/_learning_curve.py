from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold

from ..._core import get_logger
from .._sampling import ClassBalance, training_sample


_LOGGER = get_logger("Ensemble Learning Curve")


def model_learning_curve(
    model: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    task: Literal["classification", "regression"],
    cv: int = 5,
    random_state: int = 42,
    class_balance: ClassBalance = None,
    has_categoricals: bool = False,
    save_dir: str | Path | None = None,
) -> pd.DataFrame:
    """
    Refits estimator clones on progressively larger subsets of each training fold.

    Returns train_size and mean and standard deviation of train and validation
    scores. Classification uses accuracy and regression uses RMSE. Classification
    subsets include all fitted classes. Weighting and resampling are fitted
    separately on each subset. Scores use the original rows. The input must
    be the original training partition.
    """
    if isinstance(cv, bool) or not isinstance(cv, int) or not 2 <= cv <= len(X):
        message = "cv must be an integer between 2 and the number of training rows."
        _LOGGER.error(message)
        raise ValueError(message)
    classification = task == "classification"
    required_per_class = 2 if class_balance in ("SMOTE", "ADASYN") else 1
    if classification:
        classes, counts = np.unique(y, return_counts=True)
        if len(classes) < 2 or min(counts) < cv:
            message = "A stratified learning curve needs at least cv training rows per class and two classes."
            _LOGGER.error(message)
            raise ValueError(message)
        splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
        minimum = len(classes) * required_per_class
    else:
        splitter = KFold(n_splits=cv, shuffle=True, random_state=random_state)
        minimum = 2

    folds = list(splitter.split(X, y))
    maximum = min(len(train) for train, _ in folds)
    if minimum > maximum:
        message = "The training folds are too small to fit a learning curve. Provide more training rows."
        _LOGGER.error(message)
        raise ValueError(message)
    sizes = np.unique(np.linspace(max(minimum, int(np.ceil(0.2 * maximum))), maximum, num=5, dtype=int))
    train_scores = np.empty((len(sizes), cv))
    validation_scores = np.empty_like(train_scores)
    rng = np.random.default_rng(random_state)
    score = accuracy_score if classification else root_mean_squared_error
    init_params = model.get_params(deep=False)

    for fold, (train, validation) in enumerate(folds):
        order = rng.permutation(train)
        if classification:
            # Random prefixes alone can omit a rare class, changing the learning task.
            groups = [np.flatnonzero(y[order] == label) for label in np.unique(y[order])]
            if any(len(group) < required_per_class for group in groups):
                message = f"{class_balance} learning curves need at least two examples per class in each training fold."
                _LOGGER.error(message)
                raise ValueError(message)
            first = np.concatenate([group[:required_per_class] for group in groups])
            rest = np.delete(order, first)
            order = np.concatenate((order[first], rest))
        for row, size in enumerate(sizes):
            take = order[:size]
            X_subset, y_subset = X.iloc[take], y[take]
            X_fit, y_fit, fit_params = training_sample(
                X_subset, y_subset, class_balance=class_balance, random_state=random_state,
                has_categoricals=has_categoricals,
            )
            # CatBoost copies cat_features in its constructor, which sklearn.clone rejects.
            estimator = type(model)(**deepcopy(init_params))
            estimator.fit(X_fit, y_fit, **fit_params)
            train_scores[row, fold] = score(y_subset, np.asarray(estimator.predict(X_subset)).reshape(-1))
            predicted = np.asarray(estimator.predict(X.iloc[validation])).reshape(-1)
            validation_scores[row, fold] = score(y[validation], predicted)

    curve = pd.DataFrame({
        "train_size": sizes,
        "train_mean": train_scores.mean(axis=1),
        "train_std": train_scores.std(axis=1),
        "validation_mean": validation_scores.mean(axis=1),
        "validation_std": validation_scores.std(axis=1),
    })
    if save_dir is not None:
        import matplotlib.pyplot as plt

        directory = Path(save_dir)
        directory.mkdir(parents=True, exist_ok=True)
        curve.to_csv(directory / "learning_curve.csv", index=False)
        fig, ax = plt.subplots()
        try:
            for label in ("train", "validation"):
                mean = curve[f"{label}_mean"].to_numpy()
                std = curve[f"{label}_std"].to_numpy()
                line, = ax.plot(sizes, mean, marker="o", label=label.capitalize())
                ax.fill_between(sizes, mean - std, mean + std, color=line.get_color(), alpha=0.15)
            ax.set(xlabel="Training examples", ylabel="Accuracy" if classification else "RMSE")
            ax.legend()
            fig.savefig(directory / "learning_curve.svg", bbox_inches="tight")
        finally:
            plt.close(fig)
    return curve
