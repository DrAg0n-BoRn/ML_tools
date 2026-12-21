from typing import Union, Any, Literal, Self
import torch
from abc import ABC, abstractmethod
from pathlib import Path
import pandas as pd

from ..models_diffusion import (DragonAutoencoder, 
                                DragonAutoencoderV2,
                                DragonDiT,
                                DragonDiTV2,
                                DragonDiTGuided,
                                DragonDiTGuidedV2)
from ..ML_finalize_handler import FinalizedFileHandler
from ..ML_finalize_handler._finalized_bundle import _validate_diffusion_dimensions
from ..keys._keys import MLTaskKeys, PyTorchCheckpointKeys, ScalerKeys
from ..scaler import DragonScaler
from ..ML_utilities import validate_torch_device
from ..data_exploration import plot_value_distributions, plot_numeric_overview_boxplot_macro

from ..path_manager import make_fullpath
from .._core import get_logger


_LOGGER = get_logger("DiT Generator")


__all__ = [
    "_BaseDiffusionGenerator",
]


_DiT = Union[DragonDiT, DragonDiTV2, DragonDiTGuided, DragonDiTGuidedV2]


class _BaseDiffusionGenerator(ABC):
    _diffusion_models: tuple[type[_DiT], ...] = ()

    def __init__(self,
                 diffusion_model: _DiT,
                 encoder: Union[DragonAutoencoder, DragonAutoencoderV2],
                 device: Union[torch.device, str]):
        """Base class for diffusion generators."""
        
        self.diffusion_model = diffusion_model
        self.encoder = encoder

        if isinstance(device, str):
            self.device = validate_torch_device(device)
        else:
            self.device = device
        
        # Move models to the specified device
        self.diffusion_model.to(self.device)
        self.encoder.to(self.device)
        # Set models to evaluation mode
        self.diffusion_model.eval()
        self.encoder.eval()

    @classmethod
    def from_finalizedfile(cls,
                           autoencoder_path: Union[str, Path],
                           diffusion_path: Union[str, Path],
                           device: Union[torch.device, str] = "cpu") -> Self:
        """
        Restores a generator from two version 2 FinalizedFiles.

        Each path may be a file or a trusted directory containing exactly one file
        whose name starts with "DragonFinalizedFile". If both prefixed files are in the
        same directory, supply their individual paths.

        Args:
            autoencoder_path (str | Path): Autoencoder used to train the DiT. Its
                bundle supplies the feature schema and optional feature scaler.
            diffusion_path (str | Path): DiT bundle matching this generator. Guided
                models also restore their target scaler when scaling was enabled.
            device (torch.device | str): Device for both models. Defaults to CPU.

        Returns:
            Self: A generator with both models in evaluation mode.

        Raises:
            ValueError: If the files are legacy artifacts, the tasks or guidance
                mode are incorrect, or the autoencoder and DiT are incompatible.
        """
        autoencoder_file = FinalizedFileHandler(autoencoder_path, require_bundle=True)
        if autoencoder_file.task != MLTaskKeys.AUTOENCODER:
            _LOGGER.error("autoencoder_path must point to an autoencoder FinalizedFile.")
            raise ValueError()
        diffusion_file = FinalizedFileHandler(diffusion_path, require_bundle=True)
        if diffusion_file.task != MLTaskKeys.DIFFUSION:
            _LOGGER.error("diffusion_path must point to a diffusion FinalizedFile.")
            raise ValueError()

        fingerprint = PyTorchCheckpointKeys.AUTOENCODER_FINGERPRINT
        if autoencoder_file.bundle[fingerprint] != diffusion_file.bundle[fingerprint]:
            _LOGGER.error("The supplied autoencoder differs from the one used to train this DiT.")
            raise ValueError()

        encoder = autoencoder_file.build_model()
        diffusion_model = diffusion_file.build_model()
        if not isinstance(encoder, (DragonAutoencoder, DragonAutoencoderV2)):
            _LOGGER.error("Expected a Dragon autoencoder.")
            raise ValueError()
        if not isinstance(diffusion_model, cls._diffusion_models):
            _LOGGER.error(f"'{type(diffusion_model).__name__}' cannot be loaded by '{cls.__name__}'.")
            raise ValueError()
        _validate_diffusion_dimensions(encoder, diffusion_model)
        try:
            encoder.load_state_dict(autoencoder_file.model_state_dict)
            diffusion_model.load_state_dict(diffusion_file.model_state_dict)
        except RuntimeError as e:
            _LOGGER.error(f"State dict mismatch: {e}")
            raise

        feature_state = autoencoder_file.bundle[PyTorchCheckpointKeys.SCALERS][ScalerKeys.FEATURE_SCALER]
        if feature_state is not None:
            encoder.set_scaler(DragonScaler.load(feature_state, verbose=False))
        target_state = diffusion_file.bundle[PyTorchCheckpointKeys.SCALERS][ScalerKeys.TARGET_SCALER]
        if isinstance(diffusion_model, (DragonDiTGuided, DragonDiTGuidedV2)) and target_state is not None:
            diffusion_model.set_target_scaler(DragonScaler.load(target_state, verbose=False))

        return cls(diffusion_model=diffusion_model, encoder=encoder, device=device)
    
    @abstractmethod
    def generate(self, *args, **kwargs) -> Any:
        pass
    
    def plot_metrics(self, 
                     df_generated: pd.DataFrame, 
                     save_dir: Union[Path, str],
                     plot_title: str = "Generated Data Distributions",
                     handle_zero_variance: Literal["constant", "drop"] = "constant",
                     show_means: bool = True,
                     font_scaling: float = 1.5,
                     palette: str = "husl") -> None:
        """
        Plots value distributions and numeric overview boxplots for the generated DataFrame.
        
        Args:
            df_generated (pd.DataFrame): The generated DataFrame for which to plot metrics.
            save_dir (Path | str): The directory where the plots will be saved.
            plot_title (str): The title for the boxplots.
            handle_zero_variance (Literal["constant", "drop"]): How to handle columns with zero variance.
            show_means (bool): Whether to display means on the plots.
            font_scaling (float): The scaling factor for font sizes on the plots.
            palette (str): The name of the matplotlib/seaborn color palette to use for differentiating categories.
        """
        # check if df_generated is empty
        if df_generated.empty:
            _LOGGER.warning("The provided DataFrame for plotting is empty. No plots will be generated.")
            return
        
        save_path = make_fullpath(save_dir, make=True, enforce="directory")
        
        
        plot_value_distributions(df=df_generated, 
                                 save_dir=save_path,
                                 font_scaling=font_scaling,
                                 palette=palette)

        plot_numeric_overview_boxplot_macro(df=df_generated, 
                                            save_dir=save_path, 
                                            plot_title=plot_title,
                                            handle_zero_variance=handle_zero_variance,
                                            show_means=show_means,
                                            font_scaling=font_scaling)
