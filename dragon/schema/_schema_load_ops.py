from typing import Any, Optional

from .._core import get_logger

from ._dragon_embedding import DragonEmbedding
from ._schema_validation import _column_names


_LOGGER = get_logger("Schema Load")


__all__ = ["prepare_schema_from_json"]


def prepare_schema_from_json(data: dict[str, Any]) -> dict[str, Any]:
    """
    Processes a raw dictionary (loaded from JSON) into the clean arguments 
    required to instantiate a FeatureSchema.

    Performs the following restorations:
    1. Converts list fields back to tuples.
    2. Restores categorical positions in numeric feature order, independently
       of the order of the JSON keys.
    3. Restores the metadata for each embedding source.

    Args:
        data (dict): The raw dictionary from a JSON file (e.g. from 'schema_dict').

    Returns:
        dict: A dictionary of kwargs ready to be unpacked into FeatureSchema(**kwargs).
    """
    # 1. Restore Tuples (JSON loads them as lists)
    feature_names = _column_names(data.get("feature_names", ()), "feature_names", required=True)
    cont_names = _column_names(data.get("continuous_feature_names", ()), "continuous_feature_names")
    cat_names = _column_names(data.get("categorical_feature_names", ()), "categorical_feature_names")
    
    # 2. Restore Integer Keys for categorical_index_map
    raw_map = data.get("categorical_index_map")
    cat_index_map: Optional[dict[int, int]] = None
    if raw_map is not None:
        if not isinstance(raw_map, dict):
            message = "categorical_index_map must be a dictionary or None."
            _LOGGER.error(message)
            raise TypeError(message)

        cat_index_map = {}
        for key, cardinality in raw_map.items():
            index = int(key) if isinstance(key, str) and key.isdecimal() else key
            if type(index) is not int or index in cat_index_map:
                message = f"Invalid or repeated categorical index: {key!r}."
                _LOGGER.error(message)
                raise ValueError(message)
            cat_index_map[index] = cardinality
        cat_index_map = dict(sorted(cat_index_map.items()))

    metadata = data.get("embedding_features")

    return {
        "feature_names": feature_names,
        "continuous_feature_names": cont_names,
        "categorical_feature_names": cat_names,
        "categorical_index_map": cat_index_map,
        "categorical_mappings": data.get("categorical_mappings"),
        "embedding_features": DragonEmbedding(metadata) if metadata is not None else None
    }
