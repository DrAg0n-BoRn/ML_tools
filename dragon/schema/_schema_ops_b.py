import pandas as pd
from typing import Literal

from .._core import get_logger

from ._feature_schema import FeatureSchema
from ._schema_validation import _resolve_schema_columns


_LOGGER = get_logger("Schema Ops")


__all__ = [
    "validate_schema_match",
    "extract_continuous_features",
    "extract_categorical_features",
    "extract_embedding_features",
    "enforce_schema_dtypes",
]


def validate_schema_match(
    df: pd.DataFrame,
    schema: FeatureSchema,
    allow_extra_cols: bool = True,
    order: Literal["strict", "first", "any"] = "strict"
) -> bool:
    """
    Checks feature presence and column order without modifying the DataFrame.
    All schema features must be present and all column names must be unique.

    Args:
        df (pd.DataFrame): The input DataFrame to validate.
        schema (FeatureSchema): The schema to validate against.
        allow_extra_cols (bool): If True, allow additional columns such as targets
            wherever the selected order permits them. If False, reject all extras.
        order (Literal["strict", "first", "any"]): For a schema with N features,
            "strict" (default) requires the first N columns in schema order.
            "first" allows those N features in any order within the first N columns.
            "any" allows the features in any order and position.

    Returns:
        bool: True if validation passes. Otherwise, logs the reason and returns False.
    """
    result = _resolve_schema_columns(df.columns.to_list(), schema.feature_names, order)

    if result.missing_cols:
        _LOGGER.error(f"Validation failed. Missing required features: {result.missing_cols}")
        return False

    if result.duplicate_cols:
        _LOGGER.error(f"Validation failed. Duplicate column names: {result.duplicate_cols}")
        return False

    if not allow_extra_cols and result.unexpected_cols:
        _LOGGER.error(f"Validation failed. Extra columns found: {result.unexpected_cols}")
        return False

    if not result.order_matches:
        _LOGGER.error(f"Validation failed. Column order does not match the schema with order='{order}'.")
        return False

    return True


def extract_continuous_features(df: pd.DataFrame, schema: FeatureSchema) -> pd.DataFrame:
    """
    Returns a DataFrame containing only the continuous features defined in the schema.
    
    Args:
        df (pd.DataFrame): The input DataFrame.
        schema (FeatureSchema): The schema defining feature types.
        
    Returns:
        pd.DataFrame: A new DataFrame containing only the continuous features.
    """
    available_cols = [col for col in schema.continuous_feature_names if col in df.columns]
    return df[available_cols].copy()


def extract_categorical_features(df: pd.DataFrame, schema: FeatureSchema) -> pd.DataFrame:
    """
    Returns a DataFrame containing only the categorical features defined in the schema.
    
    Args:
        df (pd.DataFrame): The input DataFrame.
        schema (FeatureSchema): The schema defining feature types.
        
    Returns:
        pd.DataFrame: A new DataFrame containing only the categorical features.
    """
    available_cols = [col for col in schema.categorical_feature_names if col in df.columns]
    return df[available_cols].copy()


def extract_embedding_features(df: pd.DataFrame, schema: FeatureSchema) -> pd.DataFrame:
    """
    Returns a DataFrame containing only the embedding features defined in the schema.
    
    Args:
        df (pd.DataFrame): The input DataFrame.
        schema (FeatureSchema): The schema defining feature types.
        
    Returns:
        pd.DataFrame: A new DataFrame containing only the embedding features.
    """
    if not schema.embedding_feature_names:
        _LOGGER.info("No embedding features defined in the schema. returning an empty DataFrame.")
        return df.iloc[:, :0].copy()
    
    available_cols = [col for col in schema.embedding_feature_names if col in df.columns]
    return df[available_cols].copy()


def enforce_schema_dtypes(
    df: pd.DataFrame, 
    schema: FeatureSchema, 
    categorical_as: Literal["int", "str"] = "int"
) -> pd.DataFrame:
    """
    Explicitly casts continuous features to numeric, embedding features to numeric, and categorical features to 
    either int or str, preventing silent downstream type errors.
    
    Args:
        df (pd.DataFrame): The input DataFrame.
        schema (FeatureSchema): The schema defining feature types.
        categorical_as (Literal["int", "str"]): Target dtype for categorical features.
        
    Returns:
        pd.DataFrame: A new DataFrame with enforced data types.
    """
    df_out = df.copy()
    
    for col in schema.continuous_feature_names:
        if col in df_out.columns:
            df_out[col] = pd.to_numeric(df_out[col], errors='coerce')
    
    if schema.embedding_feature_names:
        for col in schema.embedding_feature_names:
            if col in df_out.columns:
                df_out[col] = pd.to_numeric(df_out[col], errors='coerce')
    
    for col in schema.categorical_feature_names:
        if col in df_out.columns:
            if categorical_as == "int":
                # Using Int64 allows for safe integer casting even if NaNs are present
                df_out[col] = pd.to_numeric(df_out[col], errors='coerce').astype("Int64")
            elif categorical_as == "str":
                df_out[col] = df_out[col].astype(str)
            else:
                _LOGGER.error(f"Invalid categorical_as value: {categorical_as}. Must be 'int' or 'str'.")
                raise ValueError()
                
    return df_out
