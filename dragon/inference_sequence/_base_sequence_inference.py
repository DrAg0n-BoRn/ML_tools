import torch
from torch import nn
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Union, Optional, Any
from abc import ABC, abstractmethod
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import cycle

from ..schema import FeatureSchema
from ..schema._schema_validation import _resolve_schema_columns
from ..ML_finalize_handler import FinalizedFileHandler
from ..inference._base_inference import _CoreInferenceHandler, _ScalerMixin, _numpy_to_float_tensor
from ..inference._batching import _predict_batches

from .._core import get_logger
from ..path_manager import make_fullpath, sanitize_filename
from ..keys._keys import MLTaskKeys, PyTorchCheckpointKeys, DatasetKeys


_LOGGER = get_logger("Sequence Inference")


__all__ = [
    "_BaseSequenceInferenceHandler"
]


class _BaseSequenceInferenceHandler(_CoreInferenceHandler, _ScalerMixin, ABC):
    """
    Abstract base class for PyTorch sequence inference handlers.
    
    Handles loading the model state, schema validation, automatic scaling, 
    and standard prediction methods. Subclasses must implement the specific 
    forecasting logic (e.g., autoregressive vs. exogenous). When saved scaling
    flags are absent, schema.scalable_feature_names determines which input
    features and targets require scalers.
    """
    def __init__(self,
                 model: nn.Module,
                 state_dict: Union[str, Path, FinalizedFileHandler],
                 schema: Union[str, Path, FeatureSchema],
                 scaler: Optional[Union[str, Path]],
                 target_types: Optional[dict[str, str]] = None,
                 task: Optional[str] = None,
                 device: str = 'cpu'):
        
        # 1. Initialize Universal Core
        _CoreInferenceHandler.__init__(self, model=model, state_dict=state_dict, device=device, task=task)
        
        # 2. Initialize Scaler Mixin and load scalers
        _ScalerMixin.__init__(self)

        # this safely returns None if no scaler is provided, or loads the scaler if a path is given
        self._load_scalers(scaler, finalized_file=self._file_handler)
        
        # --- Load Schema ---
        if isinstance(schema, (str, Path)):
            self.schema = FeatureSchema.from_json(schema, verbose=False)
            _LOGGER.info("FeatureSchema loaded from file.")
        elif isinstance(schema, FeatureSchema):
            self.schema = schema
            _LOGGER.info("FeatureSchema object successfully bound to inference handler.")
        else:
            _LOGGER.error("The 'schema' argument must be a FeatureSchema object or a valid path.")
            raise TypeError()

        if self._file_handler.is_bundle:
            saved_schema = FeatureSchema.from_dict(self._file_handler.bundle[PyTorchCheckpointKeys.SCHEMA])
            if self.schema != saved_schema:
                _LOGGER.error("The supplied schema differs from the finalized model schema.")
                raise ValueError()
            if target_types is not None and target_types != self._file_handler.bundle[PyTorchCheckpointKeys.TARGET_TYPES]:
                _LOGGER.error("target_types differs from the finalized model metadata.")
                raise ValueError()

        # --- Load Sequence Metadata ---
        seq_meta = self._file_handler.parse_sequence_metadata()

        # --- Load Target Types and Resolve Indices ---
        if target_types is not None and isinstance(target_types, dict):
            if not all(isinstance(k, str) and isinstance(v, str) for k, v in target_types.items()):
                _LOGGER.error("All keys and values in 'target_types' must be strings.")
                raise TypeError()
            elif not all(_val in [DatasetKeys.TARGET_CATEGORICAL, DatasetKeys.TARGET_CONTINUOUS] for _val in target_types.values()):
                _LOGGER.error(f"All values in 'target_types' must be either '{DatasetKeys.TARGET_CATEGORICAL}' or '{DatasetKeys.TARGET_CONTINUOUS}'.")
                raise TypeError()
            self.target_types = target_types

            _LOGGER.info(f"Target types provided directly: {self.target_types}")
        else:
            if seq_meta.target_types is not None:
                self.target_types = seq_meta.target_types
                _LOGGER.info(f"Target types loaded from model file: {self.target_types}")
            else:
                _LOGGER.error("Target types not found in the FinalizedFile bundle. This is required for sequence reconstruction.")
                raise ValueError()
            
        # all targets must be present in the schema
        missing_targets = [t for t in self.target_types.keys() if t not in self.schema.feature_names]
        if missing_targets:
            _LOGGER.error(f"The following target(s) are not present in the provided FeatureSchema: {missing_targets}")
            raise ValueError()
        
        self.target_names = list(self.target_types.keys())
        
        # Dynamically resolve indices using the definitive FeatureSchema
        self.target_indices = [self.schema.feature_names.index(t) for t in self.target_names]
        
        ### Validate scalers against the training metadata
        # Saved flags take precedence over the schema fallback for older files.
        scalable = set(self.schema.scalable_feature_names)
        feature_required = bool(scalable.difference(self.target_names))
        target_required = bool(scalable.intersection(self.target_names))

        for name, enabled, loaded_scaler, legacy_required in [
            ("feature", seq_meta.feature_scaling_enabled, self.feature_scaler, feature_required),
            ("target", seq_meta.target_scaling_enabled, self.target_scaler, target_required)
        ]:
            if enabled is False:
                if loaded_scaler is not None:
                    _LOGGER.error(f"The finalized model declares {name} scaling disabled, but a {name} scaler was provided. Use the scalers from this model's training dataset.")
                    raise ValueError()
            elif loaded_scaler is None and (enabled is True or legacy_required):
                if enabled is True:
                    message = f"The finalized model was trained with {name} scaling enabled, but no {name} scaler was provided or loaded."
                else:
                    message = (f"A {name} scaler is required by the schema because this model has no explicit "
                               "scaling metadata. Re-finalize an intentionally unscaled model using its original training dataset.")
                _LOGGER.error(message)
                raise ValueError(message)

        ### Precompute exogenous features for efficiency
        self._num_features = self.schema.number_of_features
        self._exog_indices = [i for i in range(self._num_features) if i not in self.target_indices]
        self._exog_names = [self.schema.feature_names[i] for i in self._exog_indices]
        self._num_exog = len(self._exog_indices)
        
        # --- Load Sequence Dimensions ---
        self.sequence_length = seq_meta.sequence_length
        self.initial_sequence = seq_meta.initial_sequence
        
        if self.sequence_length is not None:
            _LOGGER.info(f"'{PyTorchCheckpointKeys.SEQUENCE_LENGTH}' found and set to {self.sequence_length}")
            
        if self.initial_sequence is not None:
            _LOGGER.info(f"'{PyTorchCheckpointKeys.INITIAL_SEQUENCE}' for forecasting loaded from model file.")

    @classmethod
    def _finalized_kwargs(cls, file_handler: FinalizedFileHandler) -> dict[str, Any]:
        """Restores the full sequence schema; scaler states are loaded by the mixin."""
        return {"schema": FeatureSchema.from_dict(file_handler.bundle[PyTorchCheckpointKeys.SCHEMA]),
                "scaler": None}

    @property
    def _is_seq_to_val(self) -> bool:
        """Helper property to abstract shape checks for sequence-to-value tasks."""
        return self.task in [MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_VALUE, MLTaskKeys.EXOGENOUS_SEQUENCE_VALUE]

    @property
    def _is_seq_to_seq(self) -> bool:
        """Helper property to abstract shape checks for sequence-to-sequence tasks."""
        return self.task in [MLTaskKeys.AUTOREGRESSIVE_SEQUENCE_SEQUENCE, MLTaskKeys.EXOGENOUS_SEQUENCE_SEQUENCE]

    def _preprocess_input(self, features: torch.Tensor) -> torch.Tensor:
        """
        Converts input sequence to a torch.Tensor, applies FEATURE scaling, 
        and moves it to the correct device.
        """
        features_tensor = features.float()
        
        if self.feature_scaler:
            batch_size, seq_len, num_features = features_tensor.shape
            features_flat = features_tensor.reshape(-1, num_features)
            
            scaled_flat = self.feature_scaler.transform(features_flat)
            
            scaled_features = scaled_flat.reshape(batch_size, seq_len, num_features)
        else:
            scaled_features = features_tensor

        return scaled_features.to(self.device)

    def predict_batch(self, features: Union[np.ndarray, torch.Tensor],
                      batch_size: int = 24,
                      output_device: str | None = None) -> dict[str, torch.Tensor]:
        """Predict complete sequences in input order, splitting only the sample axis.

        Args:
            features (np.ndarray | torch.Tensor): Shape (N, L, F) for N sequences
                of length L with all F features in schema order. Exogenous models
                select the exogenous columns after scaling.
            batch_size (int): Positive maximum sequences per forward pass. Defaults to 24.
            output_device (str | None): None keeps results on the model device.
                Use "cpu" to offload each completed batch to host memory.

        Returns:
            dict[str, torch.Tensor]: One tensor per target name, with shape (N,)
                for sequence-to-value tasks or (N, H) for H output steps in
                sequence-to-sequence tasks. Continuous values use the original scale
                and categorical values are class IDs.
        """
        if features.ndim != 3:
            _LOGGER.error("Input for batch prediction must be a 3D array/tensor (batch_size, sequence_length, num_features).")
            raise ValueError()
        
        return _predict_batches(features, self._predict_chunk, batch_size, output_device)

    def _predict_chunk(self, features: Union[np.ndarray, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Scale, predict and decode one batch of full sequences."""
        if isinstance(features, np.ndarray):
            features_tensor = _numpy_to_float_tensor(features)
        else:
            features_tensor = features.float()

        input_tensor = self._preprocess_input(features_tensor) 

        with torch.no_grad():
            output_dict = self.model(input_tensor)

        combined_preds = []
        for target in self.target_names:
            pred = output_dict[target]
            
            if self.target_types.get(target) == DatasetKeys.TARGET_CATEGORICAL:
                pred = torch.argmax(pred, dim=-1).float()
                
            combined_preds.append(pred)
            
        combined_tensor = torch.stack(combined_preds, dim=-1)

        scaler_to_use = self.target_scaler if self.target_scaler else None
        
        if scaler_to_use:
            if self._is_seq_to_val:
                descaled_output = scaler_to_use.inverse_transform(combined_tensor)
                
            elif self._is_seq_to_seq:
                batch_size, seq_len, num_targets = combined_tensor.shape
                output_flat = combined_tensor.reshape(-1, num_targets)
                descaled_flat = scaler_to_use.inverse_transform(output_flat)
                descaled_output = descaled_flat.reshape(batch_size, seq_len, num_targets)
            else:
                 _LOGGER.error(f"Invalid prediction mode: {self.task}")
                 raise RuntimeError()
        else:
            descaled_output = combined_tensor

        final_predictions = {}
        for i, target in enumerate(self.target_names):
            final_predictions[target] = descaled_output[..., i]

        return final_predictions

    def predict(self, features: Union[np.ndarray, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Core single-sample prediction method for sequences.
        
        Args:
            features (np.ndarray | torch.Tensor): A 2D array/tensor of input features, shape (sequence_length, num_features); or a 3D array/tensor of shape (1, sequence_length, num_features).
        
        Returns:
            A dictionary containing the de-scaled prediction as a torch.Tensor.
        """
        if features.ndim == 2:
            if isinstance(features, torch.Tensor):
                features = features.unsqueeze(0)
            else:
                features = np.expand_dims(features, axis=0)
        
        if features.shape[0] != 1 or features.ndim != 3:
            _LOGGER.error("predict() is for a single sequence (2D). Use predict_batch() for multiple (3D).")
            raise ValueError()

        batch_results = self.predict_batch(features)
        single_results = {key: value[0] for key, value in batch_results.items()}
        return single_results
    
    def predict_batch_numpy(self, features: Union[np.ndarray, torch.Tensor],
                            batch_size: int = 24) -> dict[str, np.ndarray]:
        """
        Collect complete sequence predictions on the CPU in input order.
        
        Args:
            features (np.ndarray | torch.Tensor): Shape (N, L, F) for N sequences
                of length L with all F features in schema order.
            batch_size (int): Positive maximum sequences per forward pass. Defaults to 24.
        
        Returns:
            dict[str, np.ndarray]: One array per target name, with shape (N,) for
                sequence-to-value tasks or (N, H) for H output steps. Values are
                continuous predictions on the original scale or categorical class IDs.
        """
        tensor_results = self.predict_batch(features, batch_size=batch_size, output_device="cpu")
        numpy_results = {key: value.numpy() for key, value in tensor_results.items()}
        return numpy_results

    def predict_numpy(self, features: Union[np.ndarray, torch.Tensor]) -> dict[str, np.ndarray]:
        """
        Convenience wrapper for predict that returns NumPy arrays.
        
        Args:
            features (np.ndarray | torch.Tensor): A 2D array/tensor of 
                input features, shape (sequence_length, num_features); or a 3D array/tensor of shape (1, sequence_length, num_features).
        
        Returns:
            A dictionary containing the de-scaled prediction as a NumPy array
        """
        tensor_results = self.predict(features)
        return {key: value.cpu().numpy() for key, value in tensor_results.items()}

    def decode_predictions(self, predictions: Union[dict[str, torch.Tensor], dict[str, np.ndarray], pd.DataFrame]) -> pd.DataFrame:
        """
        Converts numerical predictions into a pandas DataFrame and remaps categorical 
        integer indices back to their original string labels.

        Every model target must appear exactly once. Input columns may appear
        in any order. Extra columns are dropped with a warning.

        Args:
            predictions: The output from predict(), predict_numpy(), predict_batch(),
                predict_batch_numpy() or forecast().

        Returns:
            pd.DataFrame: Scalar predictions produce one row. Batched sequences
                retain one sequence per target per row. DataFrame inputs retain
                their original index.

        Raises:
            TypeError: If predictions is neither a dictionary nor a pandas DataFrame.
            ValueError: If a target is missing or column names are duplicated.
        """
        if not isinstance(predictions, (dict, pd.DataFrame)):
            message = "Input must be a dictionary of Tensors/NumPy arrays or a pandas DataFrame."
            _LOGGER.error(message)
            raise TypeError(message)

        columns = predictions.columns.to_list() if isinstance(predictions, pd.DataFrame) else list(predictions)
        result = _resolve_schema_columns(columns, self.target_names, order="any")
        if not result.ordered_cols:
            message = "The model must define at least one target and all target names must be nonempty strings."
            _LOGGER.error(message)
            raise ValueError(message)

        if result.missing_cols:
            message = f"Missing required prediction targets: {result.missing_cols}"
            _LOGGER.error(message)
            raise ValueError(message)

        if result.duplicate_cols:
            message = f"Duplicate prediction column names: {result.duplicate_cols}"
            _LOGGER.error(message)
            raise ValueError(message)

        if result.unexpected_cols:
            _LOGGER.warning(f"Dropping unexpected prediction columns: {result.unexpected_cols}")

        if isinstance(predictions, pd.DataFrame):
            df = predictions[result.ordered_cols].copy()
        else:
            df_dict = {}
            for target in result.ordered_cols:
                values = predictions[target]
                if isinstance(values, torch.Tensor):
                    values = values.detach().cpu().numpy()

                # A single sequence-to-value prediction is a scalar for each target.
                values = np.atleast_1d(values)
                df_dict[target] = list(values) if values.ndim > 1 else values
            df = pd.DataFrame(df_dict)

        # remap categorical targets
        if self.schema.categorical_mappings:
            for target in self.schema.categorical_feature_names:
                if target in df.columns and target in self.schema.categorical_mappings:
                    
                    forward_map = self.schema.categorical_mappings[target]
                    reverse_map = {v: k for k, v in forward_map.items()}
                    
                    def remap_value(x, labels=reverse_map):
                        if isinstance(x, (list, np.ndarray)):
                            return [labels.get(int(i), int(i)) for i in x]
                        if pd.notna(x):
                            return labels.get(int(x), int(x))
                        return x
                        
                    df[target] = df[target].apply(remap_value)
                    
        return df

    def _prepare_future_exogenous(self, future_exogenous: pd.DataFrame, n_steps: int) -> torch.Tensor:
        """
        Validates and scales the first n_steps rows of known future inputs.

        All exogenous features are required in any order. Column names must be
        unique, including those of ignored columns. The returned tensor follows
        schema order and has its own storage on the model device.
        """
        if not isinstance(future_exogenous, pd.DataFrame):
            message = "'future_exogenous' must be a pandas DataFrame to ensure safe column alignment."
            _LOGGER.error(message)
            raise TypeError(message)

        if len(future_exogenous) < n_steps:
            message = f"'future_exogenous' must have at least {n_steps} rows for a {n_steps}-step forecast."
            _LOGGER.error(message)
            raise ValueError(message)

        result = _resolve_schema_columns(future_exogenous.columns.to_list(), self._exog_names, order="any")
        if not result.ordered_cols:
            message = "The schema must define at least one exogenous feature and all exogenous names must be nonempty strings."
            _LOGGER.error(message)
            raise ValueError(message)

        if result.missing_cols:
            message = f"'future_exogenous' is missing required exogenous columns: {result.missing_cols}"
            _LOGGER.error(message)
            raise ValueError(message)

        if result.duplicate_cols:
            message = f"Duplicate column names in 'future_exogenous' or the exogenous schema: {result.duplicate_cols}"
            _LOGGER.error(message)
            raise ValueError(message)

        exog_np = future_exogenous.iloc[:n_steps][result.ordered_cols].to_numpy()
        # Scaling writes in place, so keep the caller's DataFrame independent.
        scaled_exog_tensor = _numpy_to_float_tensor(exog_np, copy=True).to(self.device)

        # The scaler stores statistics by position in the full training schema.
        scaler = self.feature_scaler
        if scaler and scaler.continuous_feature_indices and scaler.mean_ is not None and scaler.std_ is not None:
            for i, abs_idx in enumerate(self._exog_indices):
                if abs_idx in scaler.continuous_feature_indices:
                    stat_idx = scaler.continuous_feature_indices.index(abs_idx)
                    mean = scaler.mean_[stat_idx].to(self.device)
                    std = scaler.std_[stat_idx].to(self.device)
                    scaled_exog_tensor[:, i] = (scaled_exog_tensor[:, i] - mean) / (std + 1e-8)

        return scaled_exog_tensor

    @abstractmethod
    def forecast(self, *args, **kwargs) -> pd.DataFrame:
        """Abstract method for autoregressive or exogenous forecasting loops."""
        pass

    def plot_forecast(self,  
                      n_steps: int, 
                      save_dir: Union[str, Path], 
                      future_exogenous: Optional[pd.DataFrame],
                      filename: str = "forecast_plot.svg",
                      initial_sequence: Optional[Union[np.ndarray, torch.Tensor]] = None):
        """
        Runs a forecast and saves a visualization of the results.
        
        This method automatically handles plotting single or multiple target variables 
        on the same graph. It clearly distinguishes between the historical input sequence 
        and the forecasted future steps, separating them with a vertical boundary line. 
        The output is saved as an SVG file to ensure high-quality vector scalability.
        
        Args:
            n_steps (int): The number of future time steps to predict.
            save_dir (Union[str, Path]): The directory where the plot file will be saved.
                Parent directories will be created automatically if they do not exist.
            future_exogenous (pd.DataFrame | None): At least n_steps chronological rows
                of unscaled exogenous features with unique column names in any order.
                Extra columns are ignored. Pass None for a model without exogenous features.
            filename (str, optional): The name of the output plot file. If the provided 
                name does not end with the '.svg' extension, it will be automatically 
                enforced.
            initial_sequence (Union[np.ndarray, torch.Tensor], optional): The unscaled 
                historical sequence used to prime the model. If None, it will attempt 
                to use the default `initial_sequence` loaded from the model bundle.
        """
        forecast_df = self.forecast(n_steps=n_steps, 
                                    future_exogenous=future_exogenous,
                                    initial_sequence=initial_sequence)
        
        if initial_sequence is None:
            plot_initial_sequence = self.initial_sequence
            if plot_initial_sequence is None:
                 _LOGGER.error("Cannot plot: No 'initial_sequence' provided and no default found.")
                 return
        elif isinstance(initial_sequence, torch.Tensor):
            plot_initial_sequence = initial_sequence.cpu().numpy()
        else: 
            plot_initial_sequence = initial_sequence
        
        history_targets = plot_initial_sequence[:, self.target_indices]
            
        seq_len = len(plot_initial_sequence)
        history_x = np.arange(0, seq_len)
        forecast_x = np.arange(seq_len, seq_len + n_steps)

        sns.set_theme(style="darkgrid")
        plt.figure(figsize=(12, 6))

        color_cycle = cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])

        for i, target_name in enumerate(self.target_names):
            color = next(color_cycle)

            plt.plot(
                history_x,
                history_targets[:, i],
                label=f"History: {target_name}",
                color=color,
            )

            plt.plot(
                forecast_x,
                forecast_df[target_name],
                label=f"Forecast: {target_name}",
                linestyle="--",
                color=color,
            )

        plt.axvline(x=history_x[-1], color='red', linestyle=':', label='Forecast Start')

        plt.title(f"{n_steps}-Step Forecast")
        plt.xlabel("Time Step")
        plt.ylabel("Value")
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()

        if not filename.lower().endswith(".svg"):
            filepath = Path(filename).stem + ".svg"
        else:
            filepath = filename
        
        dir_path = make_fullpath(save_dir, make=True, enforce="directory")
        full_path = dir_path / sanitize_filename(filepath)
        
        try:
            plt.savefig(full_path, bbox_inches='tight')
            _LOGGER.info(f"📈 Forecast plot saved to '{full_path.name}'.")
        except Exception as e:
            _LOGGER.error(f"Failed to save plot:\n{e}")
        finally:
            plt.close()

    def __repr__(self) -> str:
        has_feature_scaler = self.feature_scaler is not None
        has_target_scaler = self.target_scaler is not None
        
        return (
            f"{self.__class__.__name__}(\n"
            f"  task='{self.task}',\n"
            f"  device={self.device},\n"
            f"  sequence_length={self.sequence_length},\n"
            f"  targets={self.target_names},\n"
            f"  target_types={list(self.target_types.values())},\n"
            f"  num_features={self._num_features},\n"
            f"  num_exogenous={self._num_exog},\n"
            f"  feature_scaler={has_feature_scaler},\n"
            f"  target_scaler={has_target_scaler}\n"
            f")"
        )
