import torch
from torch import nn
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Union, Optional, Literal

from ..schema import FeatureSchema
from ..ML_finalize_handler import FinalizedFileHandler
from ..inference._base_inference import _numpy_to_float_tensor

from .._core import get_logger
from ..keys._keys import MLTaskKeys, DatasetKeys

from ._base_sequence_inference import _BaseSequenceInferenceHandler



_LOGGER = get_logger("Autoregressive Inference")


__all__ = [
    "DragonSequenceAutoregressiveHandler"
]


class DragonSequenceAutoregressiveHandler(_BaseSequenceInferenceHandler):
    """
    Handles inference and autoregressive forecasting for sequence models.
    Targets are actively predicted and fed back into the rolling window for the next time step.
    
    This handler automatically scales inputs and de-scales outputs.
    """
    _finalized_tasks = (MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_VALUE, MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_SEQUENCE)

    def __init__(self,
                 model: nn.Module,
                 state_dict: Union[str, Path, FinalizedFileHandler],
                 schema: Union[str, Path, FeatureSchema],
                 scaler: Optional[Union[str, Path]],
                 target_types: Optional[dict[str, str]] = None,
                 task: Optional[Literal["autoregressive-sequence-to-sequence", "autoregressive-sequence-to-value"]]=None,
                 device: str = 'cpu'):
        """
        Initializes the handler for autoregressive sequence tasks.
    
        Args:
            model (nn.Module): A trained model architecture that must output a dictionary mapping target names to their respective prediction tensors.
            state_dict (str | Path): Path to the saved .pth model state_dict file or a FinalizedFile format.
            schema (str | Path | FeatureSchema): The feature schema or a path to a directory containing the schema.
            scaler (str | Path | None): External scaler file for legacy loading. Pass None for a self-contained FinalizedFile.
            target_types (dict[str, str], optional): A dictionary mapping target names to their types ('categorical', 'continuous').
            task (str, optional): The type of sequence task. If None, detected from file if a FinalizedFile is provided.
            device (str): The device to run inference on ('cpu', 'cuda', 'mps'). 
        """
        super().__init__(model=model,
                         state_dict=state_dict,
                         schema=schema,
                         scaler=scaler,
                         target_types=target_types,
                         task=task,
                         device=device)
        
        if self.task not in [MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_SEQUENCE, MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_VALUE]:
            _LOGGER.error(f"Invalid task '{self.task}' for autoregressive forecasting.")
            raise ValueError()
    
    def forecast(self, 
                 n_steps: int,
                 future_exogenous: Optional[pd.DataFrame],
                 initial_sequence: Optional[Union[np.ndarray, torch.Tensor]] = None) -> pd.DataFrame:
        """
        Forecasts n_steps by feeding each prediction back into the input window.

        The first n_steps rows are used in chronological order. All non-target
        schema columns are required and may appear in any order. Column names
        must be unique, including those of ignored extra columns.
        
        Args:
            n_steps (int): The number of future time steps to predict.
            future_exogenous (pd.DataFrame | None): Unscaled future inputs with at least
                n_steps rows. Pass None when the model has no exogenous features.
            initial_sequence (np.ndarray | torch.Tensor, optional): Unscaled history in
                full schema order. Defaults to the saved sequence.
        
        Returns:
            pd.DataFrame: One row per forecast step and one column per target.

        Raises:
            TypeError: If the model requires exogenous features and the supplied
                future_exogenous value is neither a pandas DataFrame nor None.
            ValueError: If n_steps is not positive, the initial sequence is missing
                or has the wrong shape, or required future data is missing, too short
                or contains duplicate column names.
        """
        if n_steps <= 0:
            _LOGGER.error(f"'n_steps' must be a positive integer greater than 0. Received: {n_steps}")
            raise ValueError()
        
        # --- 1. Prepare Future Exogenous Data ---
        scaled_exog_tensor = None
        if self._num_exog > 0:
            if future_exogenous is None:
                message = f"Model requires {self._num_exog} exogenous features, but 'future_exogenous' was not provided."
                _LOGGER.error(message)
                raise ValueError(message)
            scaled_exog_tensor = self._prepare_future_exogenous(future_exogenous, n_steps)

        # --- 2. Resolve Initial Sequence ---
        if initial_sequence is None:
            if self.initial_sequence is None:
                _LOGGER.error("No 'initial_sequence' provided/loaded. Cannot forecast.")
                raise ValueError()
            initial_sequence_tensor = _numpy_to_float_tensor(self.initial_sequence)
        elif isinstance(initial_sequence, np.ndarray):
            initial_sequence_tensor = _numpy_to_float_tensor(initial_sequence)
        else:
            initial_sequence_tensor = initial_sequence.float()

        if initial_sequence_tensor.ndim != 2:
             _LOGGER.error(f"initial_sequence must be 2D (seq_len, num_features). Got {initial_sequence_tensor.ndim}D.")
             raise ValueError()
             
        seq_len, num_features = initial_sequence_tensor.shape
        
        if num_features != self._num_features:
             _LOGGER.error(f"initial_sequence feature mismatch. Expected {self._num_features}, got {num_features}.")
             raise ValueError()

        # --- 3. Scale Initial Sequence ---
        if self.feature_scaler is None:
            current_scaled_sequence = initial_sequence_tensor.to(self.device)
        else:
            scaled_sequence_flat = self.feature_scaler.transform(initial_sequence_tensor)
            current_scaled_sequence = scaled_sequence_flat.reshape(seq_len, num_features).to(self.device)

        # --- 4. Autoregressive Loop ---
        descaled_predictions = []
        with torch.no_grad():
            for t in range(n_steps):
                input_tensor = current_scaled_sequence.unsqueeze(0)
                model_output_dict = self.model(input_tensor) 
                
                next_step_preds = []
                for target in self.target_names:
                    pred = model_output_dict[target].squeeze(0)
                    
                    if self._is_seq_to_val:
                        target_pred = pred
                    else: # sequence-to-sequence
                        target_pred = pred[-1] 
                        
                    if self.target_types.get(target) == DatasetKeys.TARGET_CATEGORICAL:
                        target_pred = torch.argmax(target_pred, dim=-1).float()
                        
                    next_step_preds.append(target_pred)
                
                scaled_prediction = torch.stack(next_step_preds)
                
                if self.target_scaler:
                    descaled_val = self.target_scaler.inverse_transform(scaled_prediction.unsqueeze(0)).squeeze(0).cpu().numpy()
                else:
                    descaled_val = scaled_prediction.cpu().numpy()
                    
                descaled_predictions.append(descaled_val)
                
                # Reconstruct the complete feature vector and feedback prediction
                next_step = torch.zeros(num_features, device=self.device)
                next_step[self.target_indices] = scaled_prediction
                
                if self._num_exog > 0 and scaled_exog_tensor is not None:
                    next_step[self._exog_indices] = scaled_exog_tensor[t]
                    
                current_scaled_sequence = torch.cat((current_scaled_sequence[1:], next_step.unsqueeze(0)))
                
        # --- 5. Return Results ---
        forecast_df = pd.DataFrame(descaled_predictions, columns=[self.schema.feature_names[i] for i in self.target_indices])
        
        return forecast_df
