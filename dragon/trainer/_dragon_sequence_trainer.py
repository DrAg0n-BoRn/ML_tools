from typing import Literal, Union, Optional
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
import torch
from torch import nn
import numpy as np

from ..callbacks._early_stop import _DragonEarlyStopping
from ..callbacks._scheduler import _DragonLRScheduler
from ..evaluation._eval_sequence import (
    sequence_to_sequence_regression_metrics, 
    sequence_to_sequence_classification_metrics
)
from ..evaluation._eval_classification import classification_metrics
from ..evaluation._eval_regression import regression_metrics
from ..evaluation_captum import captum_sequence_feature_importance
from ..scaler import DragonScaler
from ..configuration import (FormatAutoregressiveSequenceValueMetrics,
                            FormatAutoregressiveSequenceSequenceMetrics,
                            FormatExogenousSequenceValueMetrics,
                            FormatExogenousSequenceSequenceMetrics,
                            
                            FinalizeAutoregressiveSequenceSequence,
                            FinalizeAutoregressiveSequenceValue,
                            FinalizeExogenousSequenceSequence,
                            FinalizeExogenousSequenceValue,
                            
                            DragonCheckpointConfig)
from .._torch_helpers import _validate_sequence_targets

from ..keys._keys import PyTorchLogKeys, DatasetKeys, MLTaskKeys, DragonTrainerKeys, ScalerKeys
from .._core import get_logger
from ..path_manager import sanitize_filename

from ._base_trainer import _BaseDragonTrainer


_LOGGER = get_logger("Sequence Trainer")


__all__ = [
    "DragonSequenceTrainer"
]


# --- DragonSequenceTrainer ----
class DragonSequenceTrainer(_BaseDragonTrainer):
    """
    Trainer for sequence-based tasks (sequence-to-sequence and sequence-to-value) using PyTorch models.
    
    Supports models returning single Tensors or dictionaries of output heads (dict[str, Tensor]).
    
    Targets are automatically cast to `float` for continuous regression and `long` for categorical classification.
    
    Built-in Callbacks: `History`, `TqdmProgressBar`
    """
    def __init__(self, 
                 model: nn.Module, 
                 train_dataset: Dataset, 
                 validation_dataset: Dataset, 
                 save_dir: Union[str, Path],
                 kind: Union[Literal["autoregressive-sequence-to-sequence", 
                                     "autoregressive-sequence-to-value", 
                                     "exogenous-sequence-to-sequence", 
                                     "exogenous-sequence-to-value"], str],
                 optimizer: torch.optim.Optimizer, 
                 device: Union[Literal['cuda', 'mps', 'cpu'], str],
                 early_stopping_callback: Optional[_DragonEarlyStopping],
                 lr_scheduler_callback: Optional[_DragonLRScheduler],
                 target_types: Optional[dict[str, str]] = None,
                 criterion: Union[nn.Module, dict[str, nn.Module], Literal["auto"]] = "auto", 
                 checkpoint_config: Union[DragonCheckpointConfig, Literal["default", "No-Checkpoints"]] = "default",
                 dataloader_workers: int = 2):
        """
        Automates the training process of a PyTorch Sequence Model.

        Args:
            model (nn.Module): The PyTorch model to train.
            train_dataset (Dataset): The training dataset.
            validation_dataset (Dataset): The validation dataset.
            save_dir (str | Path): Root directory where all training artifacts will be saved.
            kind (str): Task type. 
            optimizer (torch.optim.Optimizer): PyTorch optimizer.
            device (str): Computing device ('cpu', 'cuda', 'mps').
            early_stopping_callback: Callback for early stopping.
            lr_scheduler_callback: Callback for learning rate scheduling.
            target_types (dict[str, str] | None): Optional mapping of target names to their types ('continuous' or 'categorical').
            criterion (nn.Module | dict[str, nn.Module] | "auto"): Loss function.
                - If "auto", infers MSE or CrossEntropy per target.
                - If `nn.Module`, applies the same loss to all targets.
                - If `dict[str, nn.Module]`, applies specified loss per target name.
            checkpoint_config (Union[DragonCheckpointConfig, Literal["default", "No-Checkpoints"]]): Configuration for model checkpointing.
                - "default": Tracks minimization of validation loss and keeps track of the best 3 checkpoints.
                - "No-Checkpoints": No checkpoints will be saved.
                - `DragonCheckpointConfig`: Custom configuration.
            dataloader_workers (int): Subprocesses for data loading.
            
        ### Note:
            - When using custom Loss modules, ensure that they are compatible with the target data types. Targets are automatically cast to `float` for continuous regression and `long` for categorical classification.
        """
        super().__init__(
            model=model,
            optimizer=optimizer,
            device=device,
            save_dir=save_dir,
            dataloader_workers=dataloader_workers,
            checkpoint_config=checkpoint_config,
            early_stopping_callback=early_stopping_callback,
            lr_scheduler_callback=lr_scheduler_callback
        )
        
        if kind not in MLTaskKeys.ALL_SEQUENCE_TASKS:
            raise ValueError(f"'{kind}' is not a valid task type for DragonSequenceTrainer.")

        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.kind = kind        
        
        # Validate against Dragon Sequence model architecture mode if present
        if hasattr(self.model, "prediction_mode"):
            key_to_check: str = getattr(self.model, "prediction_mode")
            if key_to_check != self.kind:
                _LOGGER.error(f"Trainer set for '{self.kind}', but model architecture is built for '{key_to_check}'.")
                raise RuntimeError()
        
        # Extract or assign target types
        self.target_types = target_types
        if self.target_types is None:
            self.target_types = self._get_dataset_attr(self.train_dataset, DatasetKeys.TARGET_TYPES)
            if not self.target_types:
                _LOGGER.warning(f"No '{DatasetKeys.TARGET_TYPES}' provided or found in the dataset")
        
        # Validate target types
        if self.target_types:
            for t_name, t_type in self.target_types.items():
                if t_type not in [DatasetKeys.TARGET_CONTINUOUS, DatasetKeys.TARGET_CATEGORICAL]:
                    _LOGGER.error(f"Invalid target type '{t_type}' for target '{t_name}'. Must be '{DatasetKeys.TARGET_CONTINUOUS}' or '{DatasetKeys.TARGET_CATEGORICAL}'.")
                    raise ValueError()
        
        # Set target names for internal use
        self.target_names = self._get_target_names()
        
        # Transform "auto" into explicit module(s) before moving to device
        if criterion == "auto":
            if len(self.target_names) > 1:
                auto_criterion: dict[str, nn.Module] = {}
                for t_name in self.target_names:
                    is_cat = self.target_types and self.target_types.get(t_name) == DatasetKeys.TARGET_CATEGORICAL
                    auto_criterion[t_name] = nn.CrossEntropyLoss() if is_cat else nn.MSELoss()
                self.criterion = auto_criterion
            else:
                t_name = self.target_names[0]
                is_cat = self.target_types and self.target_types.get(t_name) == DatasetKeys.TARGET_CATEGORICAL
                self.criterion = nn.CrossEntropyLoss() if is_cat else nn.MSELoss()
        else:
            self.criterion = criterion
            
        # Validate that criterion is either nn.Module or dict[str, nn.Module]
        if not isinstance(self.criterion, (nn.Module, dict)):
            _LOGGER.error(f"The provided criterion is not a valid PyTorch loss module or dictionary: {type(self.criterion)}")
            raise TypeError()
        elif isinstance(self.criterion, dict):
            for t_name, loss_fn in self.criterion.items():
                if not isinstance(loss_fn, nn.Module):
                    _LOGGER.error(f"Loss function for target '{t_name}' is not a valid PyTorch loss module: {type(loss_fn)}")
                    raise TypeError()
        
        self.criterion: Union[nn.Module, dict[str, nn.Module]]
        self._move_criterion_to_device()

    @property
    def _is_seq_to_val(self) -> bool:
        """Helper property to abstract shape checks for sequence-to-value tasks."""
        return self.kind in [MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_VALUE, MLTaskKeys.EXOGENOUS_SEQUENCE_VALUE]

    @property
    def _is_seq_to_seq(self) -> bool:
        """Helper property to abstract shape checks for sequence-to-sequence tasks."""
        return self.kind in [MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_SEQUENCE, MLTaskKeys.EXOGENOUS_SEQUENCE_SEQUENCE]

    def _get_target_names(self) -> list[str]:
        """Helper to extract target variable names from the dataset or model."""
        target_names = self._get_dataset_attr(self.train_dataset, DatasetKeys.TARGET_NAMES)
        if target_names is not None:
            return target_names
        elif hasattr(self.model, "targets"):
            return getattr(self.model, "targets")
        elif self.target_types is not None:
            return list(self.target_types.keys())
        
        _LOGGER.error("Target names could not be determined from the dataset, model, or provided target types.")
        raise ValueError()

    def _compute_loss(self, outputs: Union[dict[str, torch.Tensor], torch.Tensor], targets: Union[dict[str, torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """
        Computes total loss across single-head or multi-head sequence outputs.
        Handles dictionary outputs seamlessly.
        """
        target_names = self._get_target_names()
        if not target_names and isinstance(outputs, dict):
            target_names = list(outputs)
        _validate_sequence_targets(outputs, targets, target_names, self._is_seq_to_seq)

        # --- Case A: Multi-Head Output (Dictionary) ---
        if isinstance(outputs, dict):
            total_loss = torch.tensor(0.0, device=self.device)
            
            for i, target_name in enumerate(target_names):
                pred_t = outputs[target_name]
                
                # Extract ground truth target for this head
                if isinstance(targets, dict):
                    target_t = targets[target_name]
                    if pred_t.ndim < target_t.ndim and target_t.shape[-1] == 1:
                        target_t = target_t.squeeze(-1)
                elif isinstance(targets, torch.Tensor):
                    if targets.ndim == 1:
                        target_t = targets
                    elif self._is_seq_to_val:
                        target_t = targets[:, i]
                    else:
                        # The remaining validated task is sequence-to-sequence.
                        target_t = targets[:, :, i] if targets.ndim == 3 else targets
                else:
                    _LOGGER.error(f"Unsupported target type: {type(targets)}")
                    raise TypeError()

                # Determine if target is categorical based on target_types
                is_categorical = False
                if self.target_types and target_name in self.target_types:
                    is_categorical = (self.target_types[target_name] == DatasetKeys.TARGET_CATEGORICAL)
                else:
                    # Fallback heuristic: If prediction tensor has more dimensions than target or target is integer type, treat as categorical
                    is_categorical = (pred_t.ndim > target_t.ndim or target_t.dtype in [torch.int64, torch.long, torch.int32])

                # Determine criterion for target head
                if isinstance(self.criterion, dict):
                    loss_fn = self.criterion.get(target_name, None)
                    if loss_fn is None:
                        _LOGGER.error(f"No loss function specified for target '{target_name}' in criterion dictionary.")
                        raise ValueError()
                elif isinstance(self.criterion, nn.Module):
                    loss_fn = self.criterion
                else:
                    _LOGGER.error(f"Invalid criterion type: {type(self.criterion)}")
                    raise TypeError()

                # Compute loss with shape alignment based on data type
                if is_categorical:
                    pred_flat = pred_t.reshape(-1, pred_t.shape[-1])
                    target_flat = target_t.reshape(-1).long()
                    loss_t = loss_fn(pred_flat, target_flat)
                else:
                    target_t = target_t.float()
                    if pred_t.shape != target_t.shape:
                        if pred_t.ndim == target_t.ndim + 1 and pred_t.shape[-1] == 1:
                            pred_t = pred_t.squeeze(-1)
                    loss_t = loss_fn(pred_t, target_t)

                total_loss = total_loss + loss_t

            return total_loss

        # --- Case B: Single Tensor Output ---
        else:
            if isinstance(targets, dict):
                _LOGGER.error("Model returned a single tensor output, but targets are provided as a dictionary. Cannot determine mapping.")
                raise TypeError()
            
            target_name = self.target_names[0] if self.target_names else None
            is_categorical = False
            
            if self.target_types and (target_name is not None) and (target_name in self.target_types):
                is_categorical = (self.target_types[target_name] == DatasetKeys.TARGET_CATEGORICAL)
            else:
                is_categorical = (outputs.ndim > targets.ndim or targets.dtype in [torch.int64, torch.long, torch.int32])

            if is_categorical:
                target = targets.long()
            else:
                target = targets.float()
                
            loss_fn = self.criterion

            # Shape corrections
            if self._is_seq_to_val:
                if outputs.ndim == 2 and outputs.shape[1] == 1 and target.ndim == 1:
                    outputs = outputs.squeeze(1)
            elif self._is_seq_to_seq:
                if outputs.ndim == 3 and outputs.shape[2] == 1 and target.ndim == 2:
                    outputs = outputs.squeeze(-1)

            if not isinstance(loss_fn, nn.Module):
                _LOGGER.error(f"Invalid criterion type: {type(self.criterion)} for single-head output. Must be nn.Module or 'auto'.")
                raise TypeError()
            
            if is_categorical:
                pred_flat = outputs.reshape(-1, outputs.shape[-1])
                target_flat = target.reshape(-1)
                return loss_fn(pred_flat, target_flat)
            else:
                return loss_fn(outputs, target)

    def _create_dataloaders(self, batch_size: int, shuffle: bool):
        """Initializes the DataLoaders."""
        self._make_dataloaders(
            train_dataset=self.train_dataset,
            validation_dataset=self.validation_dataset,
            batch_size=batch_size,
            shuffle=shuffle
        )

    def _train_step(self) -> dict[str, float]:
        self.model.train()
        running_loss = 0.0
        total_samples = 0
        
        for batch_idx, (features, target) in enumerate(self.train_loader):  # type: ignore
            batch_logs = {
                PyTorchLogKeys.BATCH_INDEX: batch_idx, 
                PyTorchLogKeys.BATCH_SIZE: features.size(0)
            }
            self._callbacks_hook('on_batch_begin', batch_idx, logs=batch_logs)

            features = features.to(self.device)
            if isinstance(target, torch.Tensor):
                target = target.to(self.device)
            elif isinstance(target, dict):
                target = {k: v.to(self.device) for k, v in target.items()}

            self.optimizer.zero_grad()
            outputs = self.model(features)
            loss = self._compute_loss(outputs, target)
            
            loss.backward()
            self.optimizer.step()

            batch_loss = loss.item()
            batch_size = features.size(0)
            running_loss += batch_loss * batch_size
            total_samples += batch_size
            
            batch_logs[PyTorchLogKeys.BATCH_LOSS] = batch_loss
            self._callbacks_hook('on_batch_end', batch_idx, logs=batch_logs)
        
        if total_samples == 0:
            loader = self.train_loader
            self._raise_empty_loader_error("Training", loader.dataset if loader is not None else None,
                                          loader.batch_size if loader is not None else None,
                                          loader.drop_last if loader is not None else False)

        return {PyTorchLogKeys.TRAIN_LOSS: running_loss / total_samples}

    def _validation_step(self) -> dict[str, float]:
        self.model.eval()
        running_loss = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for features, target in self.validation_loader:  # type: ignore
                features = features.to(self.device)
                if isinstance(target, torch.Tensor):
                    target = target.to(self.device)
                elif isinstance(target, dict):
                    target = {k: v.to(self.device) for k, v in target.items()}

                outputs = self.model(features)
                loss = self._compute_loss(outputs, target)
                
                batch_size = features.size(0)
                running_loss += loss.item() * batch_size
                total_samples += batch_size
                
        if total_samples == 0:
            loader = self.validation_loader
            self._raise_empty_loader_error("Validation", loader.dataset if loader is not None else None,
                                          loader.batch_size if loader is not None else None,
                                          loader.drop_last if loader is not None else False)
        
        return {PyTorchLogKeys.VAL_LOSS: running_loss / total_samples}

    def _evaluation_target_dict(self, values: Union[dict[str, torch.Tensor], torch.Tensor],
                                target_names: list[str]) -> dict[str, torch.Tensor]:
        """Map tensor columns to target names while preserving single-head class logits."""
        if isinstance(values, dict):
            missing = [name for name in target_names if name not in values]
            if missing:
                _LOGGER.error(f"Sequence evaluation is missing targets: {missing}.")
                raise ValueError()
            if not all(isinstance(values[name], torch.Tensor) for name in target_names):
                _LOGGER.error("Sequence evaluation requires a tensor for each target.")
                raise TypeError()
            return {name: values[name] for name in target_names}
        if not isinstance(values, torch.Tensor):
            _LOGGER.error("Sequence evaluation requires tensors or dictionaries of tensors.")
            raise TypeError()
        if len(target_names) == 1:
            return {target_names[0]: values}
        expected_ndim = 3 if self._is_seq_to_seq else 2
        if values.ndim != expected_ndim or values.shape[-1] != len(target_names):
            _LOGGER.error(f"Sequence evaluation expects {len(target_names)} ordered target columns "
                          f"on the last axis of a {expected_ndim}D tensor. Received {tuple(values.shape)}. "
                          "Use a dictionary for separate classification logits or regression heads.")
            raise ValueError()
        return {name: values[..., index] for index, name in enumerate(target_names)}

    def _predict_for_eval(self, dataloader: DataLoader):
        """
        Yields predictions and labels in target-name order for each evaluation batch.
        Continuous values are inverse-scaled in the full target layout, preserving
        the target scaler's column indices and leaving categorical labels unchanged.
        """
        self.model.eval()
        self.model.to(self.device)

        scaler: Optional[DragonScaler] = self._get_dataset_attr(self.train_dataset, ScalerKeys.TARGET_SCALER)
        if scaler is None:
            scaler = self._get_dataset_attr(self.train_dataset, "scaler")
        target_names = self.target_names if self.target_names else self._get_target_names()
        expected_ndim = 2 if self._is_seq_to_seq else 1

        with torch.no_grad():
            for features, target in dataloader:
                outputs = self._evaluation_target_dict(self.model(features.to(self.device)), target_names)
                targets = self._evaluation_target_dict(target, target_names)
                predictions: dict[str, torch.Tensor] = {}
                labels: dict[str, torch.Tensor] = {}
                continuous_names = []

                for name in target_names:
                    prediction = outputs[name]
                    truth = targets[name].to(self.device)
                    if truth.ndim == expected_ndim + 1 and truth.shape[-1] == 1:
                        truth = truth.squeeze(-1)
                    categorical = self.target_types and self.target_types.get(name) == DatasetKeys.TARGET_CATEGORICAL
                    if categorical:
                        if prediction.ndim == expected_ndim + 1:
                            prediction = prediction.argmax(dim=-1)
                    else:
                        if prediction.ndim == expected_ndim + 1 and prediction.shape[-1] == 1:
                            prediction = prediction.squeeze(-1)
                        continuous_names.append(name)
                    if truth.ndim != expected_ndim or prediction.shape != truth.shape:
                        _LOGGER.error(f"Sequence evaluation shapes differ for '{name}': "
                                      f"prediction={tuple(prediction.shape)}, target={tuple(truth.shape)}. "
                                      "Each target must contain one value per sample or sequence step.")
                        raise ValueError()
                    predictions[name] = prediction
                    labels[name] = truth

                if scaler is not None and continuous_names:
                    # Include every target column so sparse scaler indices retain their meaning.
                    prediction_columns = torch.stack([predictions[name].float() for name in target_names], dim=-1)
                    label_columns = torch.stack([labels[name].float() for name in target_names], dim=-1)
                    original_shape = prediction_columns.shape
                    prediction_columns = scaler.inverse_transform(
                        prediction_columns.reshape(-1, len(target_names))).reshape(original_shape)
                    label_columns = scaler.inverse_transform(
                        label_columns.reshape(-1, len(target_names))).reshape(original_shape)
                    for index, name in enumerate(target_names):
                        if name in continuous_names:
                            predictions[name] = prediction_columns[..., index]
                            labels[name] = label_columns[..., index]

                yield ({name: predictions[name].cpu().numpy() for name in target_names}, None,
                       {name: labels[name].cpu().numpy() for name in target_names})

    def evaluate(self, 
                 model_checkpoint: Union[Path, str, Literal["best", "current"]],
                 test_data: Optional[Union[DataLoader, Dataset]] = None,
                 val_format_configuration: Optional[Union[FormatAutoregressiveSequenceValueMetrics, 
                                                          FormatAutoregressiveSequenceSequenceMetrics,
                                                          FormatExogenousSequenceValueMetrics,
                                                          FormatExogenousSequenceSequenceMetrics]] = None,
                 test_format_configuration: Optional[Union[FormatAutoregressiveSequenceValueMetrics, 
                                                           FormatAutoregressiveSequenceSequenceMetrics,
                                                           FormatExogenousSequenceValueMetrics,
                                                           FormatExogenousSequenceSequenceMetrics]] = None):
        """
        Evaluates the model and logs metrics.
        
        Args:
            model_checkpoint (Path | str | "best" | "current"): Checkpoint to evaluate. Can be a path to a .pth file, or "best"/"current" for the best or most recent checkpoint.
            test_data (DataLoader | Dataset | None): Optional test dataset. If None, only validation metrics are computed.
            val_format_configuration (Object | None): Optional configuration for formatting validation metrics.
            test_format_configuration (Object | None): Optional configuration for formatting test metrics. If None, validation configuration is reused.
        """
        checkpoint_validated = self._validate_checkpoint_arg(model_checkpoint)
        save_path = self._validate_save_dir(self.training_directory_root)
        validation_metrics_path = save_path / DragonTrainerKeys.VALIDATION_METRICS_DIR
        
        if val_format_configuration is not None:
            if not isinstance(val_format_configuration, (FormatAutoregressiveSequenceValueMetrics, 
                                                         FormatAutoregressiveSequenceSequenceMetrics,
                                                         FormatExogenousSequenceValueMetrics,
                                                         FormatExogenousSequenceSequenceMetrics)):
                _LOGGER.error(f"Invalid 'val_format_configuration': '{type(val_format_configuration)}'.")
                raise ValueError()
        
        if test_data is not None:
            if not isinstance(test_data, (DataLoader, Dataset)):
                _LOGGER.error(f"Invalid type for 'test_data': '{type(test_data)}'.")
                raise ValueError()
    
            test_metrics_path = save_path / DragonTrainerKeys.TEST_METRICS_DIR
            
            _LOGGER.info(f"🔎 Evaluating on validation dataset. Metrics saved to '{DragonTrainerKeys.VALIDATION_METRICS_DIR}'")
            self._evaluate(save_dir=validation_metrics_path,
                           model_checkpoint=checkpoint_validated, # type: ignore
                           data=None,
                           format_configuration=val_format_configuration)
            
            test_configuration_validated = test_format_configuration or val_format_configuration
            _LOGGER.info(f"🔎 Evaluating on test dataset. Metrics saved to '{DragonTrainerKeys.TEST_METRICS_DIR}'")
            self._evaluate(save_dir=test_metrics_path,
                           model_checkpoint="current",
                           data=test_data,
                           format_configuration=test_configuration_validated)
        else:
            _LOGGER.info(f"🔎 Evaluating on validation dataset. Metrics saved to '{validation_metrics_path.name}'")
            self._evaluate(save_dir=validation_metrics_path,
                           model_checkpoint=checkpoint_validated, # type: ignore
                           data=None,
                           format_configuration=val_format_configuration)

    def _evaluate(self, 
                  save_dir: Union[str, Path], 
                  model_checkpoint: Union[Path, Literal["best", "current"]],
                  data: Optional[Union[DataLoader, Dataset]],
                  format_configuration: Optional[Union[FormatAutoregressiveSequenceValueMetrics, FormatAutoregressiveSequenceSequenceMetrics, FormatExogenousSequenceValueMetrics, FormatExogenousSequenceSequenceMetrics]] = None):
        """Private evaluation helper. Routes to task-specific evaluation modules per target."""
        self._load_model_state_wrapper(model_checkpoint)
        eval_loader, _ = self._prepare_eval_data(data, self.validation_dataset)
        save_dir_path = self._validate_save_dir(save_dir)

        target_names = self.target_names if self.target_names else self._get_target_names()
        all_preds = {t: [] for t in target_names}
        all_true = {t: [] for t in target_names}

        processed_any = False
        for y_pred_dict, _, y_true_dict in self._predict_for_eval(eval_loader):
            processed_any = True
            for t in target_names:
                if t in y_pred_dict:
                    all_preds[t].append(y_pred_dict[t])
                    all_true[t].append(y_true_dict[t])

        if not processed_any:
            _LOGGER.error("Evaluation failed: No data was processed.")
            return

        # Iterate per-target to apply specific classification or regression metrics
        for t in target_names:
            if not all_preds[t]:
                continue
                
            y_pred = np.concatenate(all_preds[t], axis=0)
            y_true = np.concatenate(all_true[t], axis=0)
            
            # Align shapes to prevent broadcasting issues during residual calculation
            if y_pred.shape != y_true.shape:
                if y_pred.ndim == y_true.ndim + 1 and y_pred.shape[-1] == 1:
                    y_pred = y_pred.squeeze(-1)
                elif y_true.ndim == y_pred.ndim + 1 and y_true.shape[-1] == 1:
                    y_true = y_true.squeeze(-1)
            
            is_categorical = (self.target_types and self.target_types.get(t) == DatasetKeys.TARGET_CATEGORICAL)
            target_save_dir = save_dir_path / sanitize_filename(t)

            # Route evaluation using the formalized composite configuration classes
            if self._is_seq_to_val:
                if is_categorical:
                    classification_metrics(
                        y_true=y_true, y_pred=y_pred, save_dir=target_save_dir, 
                        config=format_configuration.classification_config if format_configuration else None
                    )
                else:
                    regression_metrics(
                        y_true=y_true, y_pred=y_pred, save_dir=target_save_dir, 
                        config=format_configuration.regression_config if format_configuration else None
                    )

            elif self._is_seq_to_seq:
                # Pass the full configuration to seq-to-seq metrics to retain per-step plot styling.
                # The seq-to-seq functions will then route the sub-configs to the overall metric reports.
                if format_configuration is None:
                    format_configuration = FormatAutoregressiveSequenceSequenceMetrics() if self.kind == MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_SEQUENCE else FormatExogenousSequenceSequenceMetrics()
                
                if is_categorical:
                    sequence_to_sequence_classification_metrics(
                        y_true=y_true, y_pred=y_pred, save_dir=target_save_dir, 
                        config=format_configuration # type: ignore
                    )
                else:
                    sequence_to_sequence_regression_metrics(
                        y_true=y_true, y_pred=y_pred, save_dir=target_save_dir, 
                        config=format_configuration # type: ignore
                    )

    def explain_captum(self,
                       explain_dataset: Optional[Dataset] = None,
                       n_samples: int = 300,
                       feature_names: Optional[list[str]] = None,
                       target_names: Optional[list[str]] = None,
                       n_steps: int = 50,
                       max_sequence_bins: int = 40,
                       wrap_text_width: int = 15,
                       verbose: int = 0,
                       plot_n_best: Optional[int] = 20):
        """
        Explains sequence model predictions using Captum's Integrated Gradients.
        Automatically wraps multi-head dictionary models into continuous PyTorch modules.
        
        Args:
            explain_dataset (Dataset | None): Dataset to use for explanation. Defaults to validation dataset.
            n_samples (int): Number of random samples to use for explanation.
            feature_names (list[str] | None): Optional feature names for plotting. If None, attempts to extract from dataset.
            target_names (list[str] | None): Optional target names for plotting. If None, attempts to extract from training dataset or model.
            n_steps (int): Number of steps for Integrated Gradients approximation.
            max_sequence_bins (int): Maximum number of bins for plot visualization if using long sequence length. (0 < max_sequence_bins <= 50)
            wrap_text_width (int): Maximum character width for feature names in plots. Longer names will be wrapped.
            verbose (int): Verbosity level for Captum output.
            plot_n_best (int | None): Maximum number of top features in the bar
                chart and heatmap. Defaults to 20; None plots all features. Must
                be a positive integer or None. CSV reports, percentages, and the
                temporal lag plot always use all features.
        """
        dataset_to_use = explain_dataset if explain_dataset is not None else self.validation_dataset
        if dataset_to_use is None:
            _LOGGER.error("No dataset available for explanation.")
            return
        
        captum_save_dir = self._validate_save_dir(self.training_directory_root / DragonTrainerKeys.CAPTUM_DIR)

        def _get_samples(ds, n):
            loader = DataLoader(ds, batch_size=n, shuffle=True, num_workers=0)
            data_iter = iter(loader)
            features, targets = next(data_iter)
            return features, targets

        input_data, _ = _get_samples(dataset_to_use, n_samples)
        
        if feature_names is None:
            feature_names = self._get_dataset_attr(dataset_to_use, DatasetKeys.FEATURE_NAMES)
            if feature_names is None:
                _LOGGER.warning("'feature_names' not provided or found. Generic names will be used.")

        if target_names is None:
            target_names = self.target_names if self.target_names else self._get_target_names()

        # Internal Wrapper to turn multi-head dict models into single-tensor modules for Captum
        class _CaptumDictWrapper(nn.Module):
            def __init__(self, inner_model):
                super().__init__()
                self.inner_model = inner_model

            def forward(self, x):
                out = self.inner_model(x)
                if isinstance(out, dict):
                    # Concatenate outputs across target heads
                    tensors = []
                    for v in out.values():
                        if v.ndim > 2 and v.shape[-1] == 1:
                            v = v.squeeze(-1)
                        tensors.append(v)
                    stacked = torch.stack(tensors, dim=-1) if tensors else list(out.values())[0]
                else:
                    stacked = out
                    
                # If the output is Sequence-to-Sequence (Batch, Seq_Len, Targets), 
                # average across the sequence dimension so Captum only deals with a 2D (Batch, Targets) space.
                if stacked.ndim == 3:
                    stacked = stacked.mean(dim=1)
                    
                return stacked

        wrapped_model = _CaptumDictWrapper(self.model)

        captum_sequence_feature_importance(
            model=wrapped_model,
            input_data=input_data,
            feature_names=feature_names,
            save_dir=captum_save_dir,
            target_names=target_names,
            n_steps=n_steps,
            device=self.device,
            max_sequence_bins=max_sequence_bins,
            wrap_text_width=wrap_text_width,
            verbose=verbose,
            plot_n_best=plot_n_best
        )
    
    def finalize_model_training(self, 
                                finalize_config: Union[FinalizeAutoregressiveSequenceSequence, 
                                                       FinalizeAutoregressiveSequenceValue,
                                                       FinalizeExogenousSequenceSequence,
                                                       FinalizeExogenousSequenceValue]):
        """
        Saves a finalized, "inference-ready" model state to a .pth file.

        Uses the current model state and training metadata to create a standardized finalized artifact.
        Feature and target scaling flags are inferred from the training dataset, including Subset wrappers.
        For custom datasets without scaler attributes, the finalization configuration can declare
        feature_scaling_enabled and target_scaling_enabled as boolean keyword arguments.
        Custom scaled datasets must also provide their fitted feature_scaler and target_scaler states.

        Args:
            finalize_config (FinalizeSequenceSequencePrediction | FinalizeSequenceValuePrediction): A data class instance specific to the ML task containing task-specific metadata required for inference.
        """
        error_message = f"Invalid 'finalize_config' type: '{type(finalize_config).__name__}' for task '{self.kind}'."
        
        if self._is_seq_to_seq:
            if self.kind == MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_SEQUENCE and not isinstance(finalize_config, FinalizeAutoregressiveSequenceSequence):
                _LOGGER.error(error_message)
                raise TypeError()
            elif self.kind == MLTaskKeys.EXOGENOUS_SEQUENCE_SEQUENCE and not isinstance(finalize_config, FinalizeExogenousSequenceSequence):
                _LOGGER.error(error_message)
                raise TypeError()
        elif self._is_seq_to_val:
            if self.kind == MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_VALUE and not isinstance(finalize_config, FinalizeAutoregressiveSequenceValue):
                _LOGGER.error(error_message)
                raise TypeError()
            elif self.kind == MLTaskKeys.EXOGENOUS_SEQUENCE_VALUE and not isinstance(finalize_config, FinalizeExogenousSequenceValue):
                _LOGGER.error(error_message)
                raise TypeError()
        
        self._save_finalized_artifact(finalize_config=finalize_config)
