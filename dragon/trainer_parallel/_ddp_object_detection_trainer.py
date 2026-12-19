from typing import Optional, Union
from collections.abc import Callable
from pathlib import Path
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import Dataset, Subset

from .._detection_common._detection_helpers import (
    _check_detection_class_count, _detection_validation_mode, _merge_detection_class_maps, _sum_detection_losses,
)
from ..configuration import DragonDDPConfig

from ..keys._keys import PyTorchLogKeys, DDPKeys
from .._core import get_logger

from ._base_parallel_trainer import _BaseParallelTrainer, _cleanup_on_init_error


_LOGGER = get_logger("Parallel Detection Trainer")


__all__ = ["DragonDetectionTrainerDDP"]


class DragonDetectionTrainerDDP(_BaseParallelTrainer):
    """
    Distributed Data Parallel (DDP) Trainer for object detection tasks.
    
    Designed exclusively for distributed training; evaluation and finalization 
    should be performed using the standard DragonDetectionTrainer by loading 
    the saved checkpoints.
    """
    @_cleanup_on_init_error
    def __init__(self,
                 model: nn.Module,
                 train_dataset: Dataset,
                 validation_dataset: Dataset,
                 collate_fn: Callable,
                 optimizer: torch.optim.Optimizer,
                 save_dir: Union[str, Path],
                 ddp_config: Optional[DragonDDPConfig] = None):
        """
        Initializes the DDP trainer for object detection tasks.
        
        Args:
            model (nn.Module): The object detection model to be trained.
            train_dataset (Dataset): The training dataset.
            validation_dataset (Dataset): The validation dataset.
            collate_fn (Callable): Custom collate function for batching.
            optimizer (torch.optim.Optimizer): The optimizer for training.
            save_dir (Union[str, Path]): Directory to save checkpoints and logs.
            ddp_config (Optional[DragonDDPConfig]): Configuration for DDP training.
        """
        
        class_maps = []
        for dataset in (train_dataset, validation_dataset):
            while isinstance(dataset, Subset) and getattr(dataset, "class_map", None) is None:
                dataset = dataset.dataset
            class_maps.append(getattr(dataset, "class_map", None))
        _check_detection_class_count(model, _merge_detection_class_maps(*class_maps))

        super().__init__(
            model=model, 
            optimizer=optimizer, 
            save_dir=save_dir, 
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            collate_fn=collate_fn,
            ddp_config=ddp_config
        )

    def _check_rank_errors(self, error: Exception | None, stage: str) -> None:
        """Stops all ranks together if any rank could not complete the detection step."""
        failed = torch.tensor(int(error is not None), dtype=torch.int32, device=self.device)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item():
            message = f"Object detection {stage} failed on one or more ranks."
            if error is not None:
                message += f" Rank {self.global_rank}: {error}"
            _LOGGER.error(message)
            raise ValueError(message) from error

    def _train_step(self) -> dict[str, float]:
        """Runs one training epoch and checks losses across ranks before backward."""
        if self.train_loader is None:
            _LOGGER.error("Training loader is not initialized.")
            raise RuntimeError("Training loader is not initialized.")
        self.model.train()
        running_loss = 0.0
        total_samples = 0
        batches = iter(self.train_loader)
        # The base trainer verifies that each rank has the same number of training batches.
        for batch_idx in range(len(self.train_loader)):
            batch = None
            error = None
            try:
                images, targets = next(batches)
                batch = ([image.to(self.device) for image in images],
                         [{k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in target.items()}
                          for target in targets])
            except Exception as exc:
                error = exc
            self._check_rank_errors(error, "batch loading")
            assert batch is not None
            images, targets = batch
            batch_size = len(images)
            batch_logs: dict[str, float] = {
                PyTorchLogKeys.BATCH_INDEX: batch_idx,
                PyTorchLogKeys.BATCH_SIZE: batch_size,
            }
            self._callbacks_hook("on_batch_begin", batch_idx, logs=batch_logs)
            self.optimizer.zero_grad()

            error = None
            loss = None
            try:
                loss = _sum_detection_losses(self.model(images, targets))
                if not loss.requires_grad:
                    raise ValueError("The training loss must be connected to the model parameters.")
            except Exception as exc:
                error = exc
            self._check_rank_errors(error, "training")
            assert loss is not None
            loss.backward()
            self.optimizer.step()

            batch_loss = loss.item()
            total_samples += batch_size
            running_loss += batch_loss * batch_size
            batch_logs[PyTorchLogKeys.BATCH_LOSS] = batch_loss
            self._callbacks_hook("on_batch_end", batch_idx, logs=batch_logs)
        if not total_samples:
            self._raise_empty_loader_error("Training")
        return {PyTorchLogKeys.TRAIN_LOSS: running_loss / total_samples}

    def _validation_step(self) -> dict[str, float]:
        """Returns loss totals for real validation samples, excluding sampler padding."""
        if self.validation_loader is None:
            _LOGGER.error("Validation loader is not initialized.")
            raise RuntimeError("Validation loader is not initialized.")
        total_samples = 0
        running_loss = 0.0
        limit = self._val_samples_limit()
        error = None
        try:
            with _detection_validation_mode(self.model):
                batches = iter(self.validation_loader)
                while total_samples < limit:
                    try:
                        images, targets = next(batches)
                    except StopIteration:
                        raise ValueError(f"Validation loader provided {total_samples} of {limit} expected images.") from None
                    count = min(len(images), limit - total_samples)
                    if count == 0:
                        raise ValueError("The detection validation loader returned an empty batch.")
                    images = [image.to(self.device) for image in images[:count]]
                    targets = [{k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in target.items()}
                               for target in targets[:count]]
                    loss = _sum_detection_losses(self.model(images, targets))
                    running_loss += loss.item() * count
                    total_samples += count
        except Exception as exc:
            error = exc
        # Validation partitions may have different lengths, including zero usable samples.
        self._check_rank_errors(error, "validation")
        return {PyTorchLogKeys.VAL_LOSS: running_loss, DDPKeys.VALIDATION_SAMPLES: float(total_samples)}
