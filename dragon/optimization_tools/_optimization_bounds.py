from typing import Union, Any
from pathlib import Path
from math import isfinite
from numbers import Real

from ..schema import FeatureSchema
from ..IO import save_json, load_json

from ..keys._keys import OptimizationToolsKeys
from ..path_manager import make_fullpath
from .._core import get_logger


_LOGGER = get_logger("Optimization Bounds")


__all__ = [
    "make_continuous_bounds_template",
    "load_continuous_bounds_template",
    "create_optimization_bounds",
    "parse_lower_upper_bounds",
]


class _OptimizationFeatures:
    """Map the searchable columns to their positions in the original model input."""

    def __init__(self, schema: FeatureSchema):
        schema._validate_feature_groups()
        self.dense_names: set[str] = set()
        if schema.embedding_features is not None:
            for source in schema.embedding_features.values():
                self.dense_names.update(source["embeddings"])

        self.input_width = len(schema.feature_names)
        self.indices = [i for i, name in enumerate(schema.feature_names) if name not in self.dense_names]
        self.names = [schema.feature_names[i] for i in self.indices]
        categories = set(schema.categorical_feature_names)
        self.numerical_names = [name for name in self.names if name not in categories]

        # Categorical positions refer to the candidate until it is expanded for prediction.
        cardinalities = schema._ordered_categorical_map()
        self.categorical_index_map = {j: cardinalities[i] for j, i in enumerate(self.indices) if i in cardinalities}

    def warn_if_embeddings(self) -> None:
        """Explain the model input assumption once before a search or template export."""
        if self.dense_names:
            _LOGGER.warning(f"Excluding {len(self.dense_names)} dense embedding columns from optimization "
                            "and results. Predictions use zeros for these inputs, which can affect the optimum.")


def make_continuous_bounds_template(
    directory: Union[str, Path],
    feature_schema: FeatureSchema,
    default_bounds: tuple[float, float] = (0, 1)
) -> None:
    """
    Creates a JSON template for manual entry of continuous feature optimization bounds.

    The template includes ordinary continuous features, lexical features and
    statistics in schema order. Dense embeddings are excluded and categorical
    bounds are calculated automatically. Edit the default limits before use.

    Args:
        directory (str | Path): The directory where the template will be saved.
        feature_schema (FeatureSchema): The loaded schema containing feature definitions.
        default_bounds (Tuple[float, float]): Default (min, max) values to populate the template.
    """
    # validate directory path
    dir_path = make_fullpath(directory, make=True, enforce="directory")
    
    features = _OptimizationFeatures(feature_schema)
    features.warn_if_embeddings()
    if not features.numerical_names:
        _LOGGER.warning("No numerical features require manual bounds. Skipping bounds template generation.")
        return

    # 2. Construct the dictionary: {feature_name: [min, max]}
    bounds_map = {
        name: list(default_bounds)
        for name in features.numerical_names
    }
    
    # use a fixed key for the filename
    filename = OptimizationToolsKeys.OPTIMIZATION_BOUNDS_FILENAME + ".json"

    # 3. Save to JSON using the IO tool
    save_json(
        data=bounds_map,
        directory=dir_path,
        filename=filename,
        verbose=False
    )
    
    _LOGGER.info(f"💾 Continuous bounds template saved to: '{dir_path.name}/{filename}'")
    

def load_continuous_bounds_template(directory: Union[str, Path]) -> dict[str, list[float]]:
    """
    Loads the continuous feature bounds template from JSON. Expected filename: `optimization_bounds.json`.

    Args:
        directory (str | Path): The directory where the template is located.

    Returns:
        Dictionary (Dict[str, List[float]]): A dictionary mapping feature names to [min, max] bounds.
    """
    dir_path = make_fullpath(directory, enforce="directory")
    full_path = dir_path / (OptimizationToolsKeys.OPTIMIZATION_BOUNDS_FILENAME + ".json")
    
    bounds_map = load_json(
        file_path=full_path,
        expected_type='dict',
        verbose=False
    )
    
    # validate loaded data
    if not all(
            isinstance(v, list) and     # Check type
            len(v) == 2 and     # Check length
            all(isinstance(i, (int, float)) for i in v) # Check contents are numbers
            for v in bounds_map.values()
        ):
        _LOGGER.error(f"Invalid format in bounds template at '{full_path}'. Each value must be a list of [min, max].")
        raise ValueError()
    
    _LOGGER.info(f"Continuous bounds template loaded from: '{dir_path.name}'")
    
    return bounds_map


def create_optimization_bounds(
    schema: FeatureSchema,
    continuous_bounds_map: Union[dict[str, tuple[float, float]], dict[str, list[float]]],
    start_at_zero: bool = True
) -> tuple[list[float], list[float]]:
    """
    Build lower and upper bounds in schema order, excluding dense coordinates.

    Dense embeddings never enter the search or its results. The Dragon optimizers
    restore zeros in those positions for prediction. Lexical and statistical
    features are numerical variables regardless of their scaling policy.

    Args:
        schema (FeatureSchema): Complete input schema used for inference.
        continuous_bounds_map (dict): Finite (minimum, maximum) bounds for each
            continuous, lexical and statistical feature. Dense entries are ignored.
        start_at_zero (bool): Use category codes from 0 through k-1 when True,
            or 1 through k otherwise. Bounds extend half a unit beyond both ends.

    Returns:
        tuple[list[float], list[float]]: Lower and upper bounds for the search variables.

    Raises:
        ValueError: If no variables remain, categorical positions are inconsistent,
            or the bounds are missing, unexpected, nonnumeric, nonfinite or reversed.
    """
    features = _OptimizationFeatures(schema)
    features.warn_if_embeddings()
    if not features.names:
        message = "Optimization requires at least one numerical or categorical feature after excluding dense embeddings."
        _LOGGER.error(message)
        raise ValueError(message)

    missing = set(features.numerical_names).difference(continuous_bounds_map)
    extra = set(continuous_bounds_map).difference(features.numerical_names, features.dense_names)
    if missing or extra:
        message = (f"Invalid continuous_bounds_map. Missing numerical features: {sorted(missing)}. "
                   f"Unexpected features: {sorted(extra)}.")
        _LOGGER.error(message)
        raise ValueError(message)

    lower_bounds: list[float] = []
    upper_bounds: list[float] = []
    for index, name in enumerate(features.names):
        if index in features.categorical_index_map:
            low = -0.5 if start_at_zero else 0.5
            high = low + features.categorical_index_map[index]
        else:
            bounds = continuous_bounds_map[name]
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                message = f"Bounds for '{name}' must be a list or tuple of length 2 (min, max)."
                _LOGGER.error(message)
                raise ValueError(message)
            if any(isinstance(value, bool) or not isinstance(value, Real) for value in bounds):
                message = f"Bounds for '{name}' must be numeric."
                _LOGGER.error(message)
                raise ValueError(message)
            low, high = float(bounds[0]), float(bounds[1])
            if not isfinite(low) or not isfinite(high) or low > high:
                message = f"Bounds for '{name}' must be finite and ordered. Received: {low}, {high}."
                _LOGGER.error(message)
                raise ValueError(message)
        lower_bounds.append(low)
        upper_bounds.append(high)

    _LOGGER.info(f"Generated optimization bounds for {len(features.numerical_names)} numerical and "
                 f"{len(features.categorical_index_map)} categorical features.")
    return lower_bounds, upper_bounds


def parse_lower_upper_bounds(source: dict[str,tuple[Any,Any]]):
    """
    Parse lower and upper boundaries, returning 2 lists:
    
    `lower_bounds`, `upper_bounds`
    """
    lower = [low[0] for low in source.values()]
    upper = [up[1] for up in source.values()]
    
    return lower, upper

