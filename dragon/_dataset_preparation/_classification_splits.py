from decimal import Decimal
from math import ceil

import numpy as np

from .._core import get_logger


_LOGGER = get_logger("Dataset Preparation")


__all__ = [
    "_split_classification_indices"
]


def _split_classification_indices(labels: np.ndarray,
                                  validation_size: float | None,
                                  test_size: float | None,
                                  random_state: int,
                                  stratify: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reserve test rows first, calculating both counts from the original frame."""
    if type(random_state) is not int or not 0 <= random_state < 2**32:
        message = "random_state must be an integer between 0 and 4294967295."
        _LOGGER.error(message)
        raise ValueError(message)
    if not isinstance(stratify, bool):
        message = "stratify must be a boolean."
        _LOGGER.error(message)
        raise TypeError(message)

    def split_count(name: str, size: float | None) -> int:
        if size is None:
            return 0
        if isinstance(size, bool) or not isinstance(size, (int, float, np.floating)) or not 0 <= size < 1:
            message = f"{name} must be None or a fraction in [0, 1), got {size!r}."
            _LOGGER.error(message)
            raise ValueError(message)
        # Avoid rounding an exact count up by one due to floating-point arithmetic.
        return ceil(Decimal(str(size)) * len(labels))

    n_validation = split_count("validation_size", validation_size)
    n_test = split_count("test_size", test_size)
    if n_validation + n_test >= len(labels):
        message = (f"Reserving {n_validation} validation and {n_test} test rows out of {len(labels)} "
                   "leaves no training rows. Reduce validation_size or test_size.")
        _LOGGER.error(message)
        raise ValueError(message)

    positions = np.arange(len(labels))
    if not n_test and not n_validation:
        return positions, positions[:0], positions[:0]

    try:
        from sklearn.model_selection import train_test_split
    except ImportError as exc:
        message = "Splitting a classification dataset requires scikit-learn from Dragon's [ML] extra."
        _LOGGER.error(message)
        raise ImportError(message) from exc

    def reserve(rows: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        if not count:
            return rows, rows[:0]
        train, held_out = train_test_split(rows, test_size=count, random_state=random_state,
                                           stratify=labels[rows] if stratify else None)
        return train, held_out

    try:
        remaining, test = reserve(positions, n_test)
        train, validation = reserve(remaining, n_validation)
    except ValueError as exc:
        message = (f"Cannot split the dataset with stratify={stratify}. "
                   f"Check split sizes and class counts. {exc}")
        _LOGGER.error(message)
        raise ValueError(message) from exc

    if stratify:
        # A proportional split can still round the count of a rare class to zero.
        observed = np.unique(labels)
        for name, rows in (("training", train), ("validation", validation), ("test", test)):
            if len(rows) and len(np.unique(labels[rows])) != len(observed):
                message = f"Stratification left a class out of the {name} split. Adjust the split sizes or class counts."
                _LOGGER.error(message)
                raise ValueError(message)
    return train, validation, test
