import pandas as pd
import numpy as np
from collections.abc import Iterable
from math import ceil
from typing import Optional, Literal

from ..inference import DragonInferenceHandler
from ..schema._schema_validation import _resolve_schema_columns

from ..keys._keys import MLTaskKeys, PyTorchInferenceKeys, ChainKeys
from .._core import get_logger


_LOGGER = get_logger("Chain Tools")


__all__ = [
    "augment_dataset_with_predictions",
    "augment_dataset_with_predictions_multi",
    "prepare_chaining_dataset",
]


def _validate_prediction_names(existing_names: Iterable[str], names: Iterable[str]) -> None:
    """Reject prediction names that repeat or conflict with a dataset or schema column."""
    seen = set(existing_names)
    for name in names:
        if name in seen:
            message = f"Prediction column '{name}' already exists. Use unique prefixes and target IDs."
            _LOGGER.error(message)
            raise ValueError(message)
        seen.add(name)


def _validate_unique_columns(columns: pd.Index, source: str) -> None:
    """Reject repeated names in a dataset or target declaration."""
    if not columns.is_unique:
        duplicates = columns[columns.duplicated()].unique().tolist()
        message = f"Duplicate column names in {source}: {duplicates}"
        _LOGGER.error(message)
        raise ValueError(message)


def _prepare_augmentation_inputs(
    dataset: pd.DataFrame,
    ground_truth_targets: list[str],
    handlers: list[DragonInferenceHandler]
) -> tuple[pd.DataFrame, pd.DataFrame, list[slice | np.ndarray]]:
    """
    Separate ground truth and resolve each handler's input positions before inference.
    Keep the original feature order for the output and for handlers without saved names.
    """
    _validate_unique_columns(dataset.columns, "dataset")
    _validate_unique_columns(pd.Index(ground_truth_targets), "ground_truth_targets")

    missing = [name for name in ground_truth_targets if name not in dataset.columns]
    if missing:
        message = f"Missing ground truth target columns: {missing}"
        _LOGGER.error(message)
        raise ValueError(message)

    features = dataset.drop(columns=ground_truth_targets).copy()
    targets = dataset[ground_truth_targets].copy()
    feature_names = features.columns.to_list()
    selectors: list[slice | np.ndarray] = []

    for i, handler in enumerate(handlers):
        required = getattr(handler, "feature_names", None)
        if required is None:
            selectors.append(slice(None))
            continue

        result = _resolve_schema_columns(feature_names, required, order="any")
        if not result.ordered_cols:
            message = f"Handler at index {i} must declare at least one feature with a nonempty string name."
            _LOGGER.error(message)
            raise ValueError(message)

        if result.duplicate_cols:
            message = f"Duplicate feature names for handler at index {i}: {result.duplicate_cols}"
            _LOGGER.error(message)
            raise ValueError(message)

        if result.missing_cols:
            message = (f"Missing required features for handler at index {i} after excluding "
                       f"ground truth targets: {result.missing_cols}")
            _LOGGER.error(message)
            raise ValueError(message)

        # Select columns per batch without copying the entire dataset for every model.
        if result.needs_reordering or result.unexpected_cols:
            selectors.append(features.columns.get_indexer(pd.Index(result.ordered_cols)))
        else:
            selectors.append(slice(None))

    return features, targets, selectors


def augment_dataset_with_predictions(
    handler: DragonInferenceHandler,
    dataset: pd.DataFrame,
    ground_truth_targets: list[str],
    batch_size: int = 4096
) -> pd.DataFrame:
    """
    Runs batched inference and appends the predictions as new features.

    The handler receives only its saved feature_names in training order.
    Handlers without saved feature names receive all non-target columns in
    input order. Extra features remain in the returned DataFrame.
    Before inference, each `pred_<target_id>` name must be unique and absent
    from the dataset, including its ground truth columns.

    Args:
        handler (DragonInferenceHandler): The loaded inference handler. Must have `target_ids` set.
        dataset (pd.DataFrame): Features and ground truth targets with unique column names.
        ground_truth_targets (list[str]): Unique target column names in the desired output order.
            These are removed from the input features during inference and appended to the end of the result.
        batch_size (int, optional): The number of samples to process in a single inference step. 
            Prevents OOM errors on large datasets. Defaults to 4096.

    Returns:
        pd.DataFrame: Original features in input order, followed by predictions
            and then ground truth targets.

    Raises:
        ValueError: If target IDs are unset, required features or targets are missing,
            names are duplicated, or prediction names conflict with existing columns.
    """
    # --- 1. Validation ---
    if handler.target_ids is None:
        _LOGGER.error("The provided Inference Handler does not have 'target_ids' set.")
        raise ValueError()

    new_col_names = [f"{ChainKeys.CHAIN_PREDICTION_PREFIX}{tid}" for tid in handler.target_ids]
    _validate_prediction_names(dataset.columns, new_col_names)

    # --- 2. Preparation ---
    X, y, selectors = _prepare_augmentation_inputs(dataset, ground_truth_targets, [handler])
    
    total_samples = len(X)
    num_batches = ceil(total_samples / batch_size)
    
    _LOGGER.info(f"Starting inference augmentation. Processing {total_samples} samples in {num_batches} batches.")

    # Container for collected predictions
    # collect numpy arrays here and vstack them at the end
    all_predictions: list[np.ndarray] = []

    # --- 3. Batched Inference ---
    # iterate using index slicing to keep memory footprint low
    for i in range(0, total_samples, batch_size):
        # Slice the current batch of features
        batch_df = X.iloc[i : i + batch_size, selectors[0]]
        
        # Convert to numpy for the handler
        batch_features = batch_df.to_numpy()
        
        # Run inference (returns dict of numpy arrays)
        # predict_batch_numpy handles device transfer and formatting
        outputs = handler.predict_batch_numpy(batch_features)
        
        # Extract the specific tensor based on task
        if handler.task in [MLTaskKeys.BINARY_CLASSIFICATION, MLTaskKeys.MULTICLASS_CLASSIFICATION, MLTaskKeys.MULTILABEL_BINARY_CLASSIFICATION]:
            # For classification, we use the Labels (integers)
            batch_preds = outputs[PyTorchInferenceKeys.LABELS]
        else:
            # For regression (single or multi-target), we use Predictions (floats)
            batch_preds = outputs[PyTorchInferenceKeys.PREDICTIONS]

        # Ensure shape consistency: (Batch, Targets)
        # If the model output is 1D (e.g. single target regression or binary class), reshape to (N, 1)
        if batch_preds.ndim == 1:
            batch_preds = batch_preds.reshape(-1, 1)

        all_predictions.append(batch_preds)

    # --- 4. Assembly ---
    # Concatenate all batches into one large array
    full_prediction_array = np.vstack(all_predictions)
    
    # Verify dimensions match
    if full_prediction_array.shape[1] != len(new_col_names):
        _LOGGER.error(f"Model output shape {full_prediction_array.shape} does not match the number of target_ids {len(new_col_names)}.")
        raise ValueError()

    # Assign predictions to X as new columns
    # This modifies X in-place (on the copy created earlier)
    for idx, col_name in enumerate(new_col_names):
        X[col_name] = full_prediction_array[:, idx]

    # Join with original ground truth targets
    # Structure: [Original Features] + [Predictions] + [Ground Truth]
    unified_dataset = pd.concat([X, y], axis=1)

    _LOGGER.info(f"Dataset augmentation complete. New shape: {unified_dataset.shape}")
    
    return unified_dataset


def augment_dataset_with_predictions_multi(
    handlers: list[DragonInferenceHandler],
    dataset: pd.DataFrame,
    ground_truth_targets: list[str],
    model_prefixes: Optional[list[str]] = None,
    batch_size: int = 4096
) -> pd.DataFrame:
    """
    Runs multiple independent inference handlers on the same dataset and appends all predictions 
    as new feature columns (Stacking/Ensemble generation).

    Each handler receives its own saved feature_names in training order.
    Handlers without saved feature names receive all original non-target
    columns in input order. All handlers are checked before inference starts.
    Predictions from one handler are never passed to another in this call.
    After applying model prefixes, prediction names must be unique across
    all handlers and absent from the dataset, including its ground truth columns.

    Args:
        handlers (List[DragonInferenceHandler]): A list of loaded inference handlers. 
            All must have `target_ids` set.
        dataset (pd.DataFrame): Features and ground truth targets with unique column names.
        ground_truth_targets (list[str]): Unique target column names in the desired output order.
            These are removed from the input features during inference and appended to the very end of the result.
        model_prefixes (List[str], optional): A list of string prefixes, one for each handler. 
            These are prepended to the column names to distinguish predictions from different models 
            (e.g., ["rf_", "nn_"] -> "rf_pred_price", "nn_pred_price"). 
            If None, defaults to ["m0_", "m1_", "m2_", ...].
        batch_size (int, optional): The number of samples to process in a single inference step. 
            Defaults to 4096.

    Returns:
        pd.DataFrame: All original features in input order, including unused features,
            followed by all model predictions and then ground truth targets.

    Raises:
        ValueError: If the prefix count differs from the handler count, target IDs are
            unset, required features or targets are missing, names are duplicated,
            or prediction names conflict with existing columns.
    """
    # --- 1. Validation ---
    if not handlers:
        _LOGGER.warning("No handlers provided to augment_dataset_with_predictions_multi. Returning original dataset.")
        return dataset.copy()

    for i, h in enumerate(handlers):
        if h.target_ids is None:
            _LOGGER.error(f"Handler at index {i} does not have 'target_ids' set.")
            raise ValueError()

    # Handle Prefixes
    if model_prefixes is None:
        model_prefixes = [f"m{i}_" for i in range(len(handlers))]
    
    if len(model_prefixes) != len(handlers):
        _LOGGER.error(f"Length of model_prefixes ({len(model_prefixes)}) must match length of handlers ({len(handlers)}).")
        raise ValueError()

    # --- 2. Preparation ---
    prediction_names = [
        [f"{prefix}pred_{tid}" for tid in handler.target_ids]  # type: ignore
        for handler, prefix in zip(handlers, model_prefixes)
    ]
    _validate_prediction_names(dataset.columns, (name for names in prediction_names for name in names))
    predictions: dict[str, np.ndarray] = {}
    X, y, selectors = _prepare_augmentation_inputs(dataset, ground_truth_targets, handlers)
    
    total_samples = len(X)
    num_batches = ceil(total_samples / batch_size)
    
    _LOGGER.info(f"Starting multi-model augmentation. Processing {total_samples} samples in {num_batches} batches per model with {len(handlers)} models.")

    # --- 3. Inference Loop (Model by Model) ---
    # We iterate models, then batches. This is safer for VRAM than loading all models and iterating batches once.
    
    for handler, col_names, selector in zip(handlers, prediction_names, selectors):
        
        # Container for this specific model's predictions
        model_predictions: list[np.ndarray] = []
        
        # Batched inference for this handler
        for i in range(0, total_samples, batch_size):
            batch_df = X.iloc[i : i + batch_size, selector]
            batch_features = batch_df.to_numpy()
            
            # Run inference
            outputs = handler.predict_batch_numpy(batch_features)
            
            # Extract result based on task
            if handler.task in [MLTaskKeys.BINARY_CLASSIFICATION, MLTaskKeys.MULTICLASS_CLASSIFICATION, MLTaskKeys.MULTILABEL_BINARY_CLASSIFICATION]:
                batch_preds = outputs[PyTorchInferenceKeys.LABELS]
            else:
                batch_preds = outputs[PyTorchInferenceKeys.PREDICTIONS]

            # Reshape 1D -> 2D (N, 1)
            if batch_preds.ndim == 1:
                batch_preds = batch_preds.reshape(-1, 1)
                
            model_predictions.append(batch_preds)
        
        # Stack batches for this model
        full_model_output = np.vstack(model_predictions)
        
        # Check dimensions
        if full_model_output.shape[1] != len(col_names):
             # This error usually happens if target_ids is length 1 but model outputs 2 cols (unlikely with this logic)
             _LOGGER.error(f"Model output shape {full_model_output.shape} mismatch with generated columns {col_names}.")
             raise ValueError()

        for idx, col_name in enumerate(col_names):
            predictions[col_name] = full_model_output[:, idx]

    # --- 4. Assembly ---
    # Join with original ground truth targets
    unified_dataset = pd.concat([X, pd.DataFrame(predictions, index=X.index), y], axis=1)

    _LOGGER.info(f"Multi-model augmentation complete. New shape: {unified_dataset.shape}")
    
    return unified_dataset


def prepare_chaining_dataset(
    dataset: pd.DataFrame,
    all_targets: list[str],
    target_subset: list[str],
    dropna_how: Literal["any", "all"] = "all",
    verbose: int = 2
) -> pd.DataFrame:
    """
    Prepares training data for one step in a model chain.

    Removes unselected targets, then filters rows using only the selected targets.
    The remaining columns keep their original order, regardless of target_subset order.

    Args:
        dataset (pd.DataFrame): Features and ground truth targets with unique column names.
        all_targets (list[str]): Unique names of all ground truth targets in the dataset.
        target_subset (list[str]): One or more unique names from all_targets to retain.
        dropna_how ("any" | "all"): "any" drops rows missing any selected target.
            "all" drops rows only when every selected target is missing.
        verbose (int): Verbosity level for logging.

    Returns:
        pd.DataFrame: A filtered copy with the original row indices.

    Raises:
        ValueError: If the dataset or either target list contains duplicate names,
            target_subset is empty, a declared target is missing from the dataset,
            or a selected target is absent from all_targets.
    """
    # --- 1. Validation ---
    if not target_subset:
        message = "target_subset must contain at least one target column."
        _LOGGER.error(message)
        raise ValueError(message)

    _validate_unique_columns(dataset.columns, "dataset")
    _validate_unique_columns(pd.Index(all_targets), "all_targets")
    _validate_unique_columns(pd.Index(target_subset), "target_subset")

    missing_all = [t for t in all_targets if t not in dataset.columns]
    if missing_all:
        message = f"The following 'all_targets' were not found in the dataset: {missing_all}"
        _LOGGER.error(message)
        raise ValueError(message)

    declared = set(all_targets)
    invalid_subset = [t for t in target_subset if t not in declared]
    if invalid_subset:
        message = f"The provided 'target_subset' contains columns not listed in 'all_targets': {invalid_subset}"
        _LOGGER.error(message)
        raise ValueError(message)

    if verbose >= 2:
        _LOGGER.info(f"Preparing dataset for targets: {target_subset}")

    # --- 2. Preparation ---
    df = dataset.copy()
    initial_shape = df.shape

    # Identify targets to drop (targets in the global list but not in the specific request)
    targets_to_drop = [t for t in all_targets if t not in target_subset]
    
    if targets_to_drop:
        df.drop(columns=targets_to_drop, inplace=True)

    # --- 3. Cleaning ---
    # Apply dropna strategy
    # how='any' -> drop if any NaN in subset
    # how='all' -> drop if all NaNs in subset
    df.dropna(subset=target_subset, how=dropna_how, inplace=True)
    
    rows_dropped = initial_shape[0] - df.shape[0]
    if verbose >= 3:
        _LOGGER.info(f"Dropped {len(targets_to_drop)} irrelevant target columns.")
    if verbose >= 2:
        _LOGGER.info(f"Dropped {rows_dropped} rows due to missing target values. Final shape: {df.shape}")

    return df

