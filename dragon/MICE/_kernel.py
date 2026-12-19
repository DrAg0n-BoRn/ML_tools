from collections.abc import Callable
import pandas as pd
import miceforest as mf

from .._core import get_logger


_LOGGER = get_logger("MICE")


def _complete_datasets(df: pd.DataFrame, df_name: str, resulting_datasets: int, iterations: int,
                       random_state: int, post_process: Callable[[pd.DataFrame], pd.DataFrame]
                       ) -> tuple[mf.ImputationKernel, list[pd.DataFrame], list[str]]:
    """Run MICE and verify alignment before returning each completed dataset."""
    if resulting_datasets < 1:
        _LOGGER.error("At least one imputed dataset must be requested.")
        raise ValueError()

    original_index = df.index.copy()
    kernel = mf.ImputationKernel(data=df, num_datasets=resulting_datasets, random_state=random_state)
    try:
        kernel.mice(iterations)
    except Exception:
        _LOGGER.exception("MICE imputation failed during execution.")
        raise

    datasets = []
    names = []
    for i in range(resulting_datasets):
        name = f"{df_name}_MICE" if resulting_datasets == 1 else f"{df_name}_MICE_{i+1}"
        completed = kernel.complete_data(dataset=i)
        if completed is None:
            _LOGGER.error(f"Failed to retrieve completed dataset '{name}'.")
            raise ValueError()
        processed = post_process(completed)
        if len(processed) != len(original_index) or not processed.index.equals(original_index):
            message = f"Row count or index mismatch in dataset '{name}'."
            _LOGGER.error(message)
            raise ValueError(message)
        datasets.append(processed)
        names.append(name)

    _LOGGER.info("MICE imputation complete.")
    return kernel, datasets, names
