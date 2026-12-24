from typing import NamedTuple, Optional, Union, Any
from pathlib import Path
import json

from ..IO import save_list_strings
from .._core import get_logger
from ..path_manager import make_fullpath
from ..keys._keys import SchemaKeys, DatasetKeys, PytorchModelArchitectureKeys

from ._dragon_embedding import DragonEmbedding
from ._schema_load_ops import prepare_schema_from_json


_LOGGER = get_logger("Feature Schema")


__all__ = [
    "FeatureSchema",
]


class FeatureSchema(NamedTuple):
    """
    Defines the model's column order and feature groups.

    Each column belongs to exactly one group. Continuous features are ordinary
    numeric inputs. Generated numeric inputs retain their source, role and
    processing policies in embedding_features. Use scalable_feature_names
    to select columns for standardization across both groups. Categorical
    indices are absolute positions in feature_names. Model layers follow
    those positions in ascending order, regardless of dictionary key order.
    """
    
    # The final, ordered list of all feature names
    feature_names: tuple[str, ...]
    
    # List of all continuous feature names
    continuous_feature_names: tuple[str, ...]
    
    # List of all categorical feature names
    categorical_feature_names: tuple[str, ...]
    
    # Map of {column_index: cardinality} for categorical features
    categorical_index_map: Optional[dict[int, int]]
    
    # Map string-to-int category values (e.g., {'color': {'red': 0, 'blue': 1}})
    categorical_mappings: Optional[dict[str, dict[str, int]]]
    
    # Generated numeric features and their per-source processing policies
    embedding_features: Optional[DragonEmbedding] = None

    def _validate_feature_groups(self) -> None:
        """Check the same feature partition when building and restoring a schema."""
        if self.embedding_features is not None and not isinstance(self.embedding_features, DragonEmbedding):
            message = "embedding_features must be a DragonEmbedding or None."
            _LOGGER.error(message)
            raise TypeError(message)

        generated = self.embedding_features.feature_names if self.embedding_features else ()
        groups = self.continuous_feature_names + self.categorical_feature_names + generated
        if len(set(groups)) != len(groups):
            message = "Each feature must belong to only one of the continuous, categorical and embedding groups."
            _LOGGER.error(message)
            raise ValueError(message)

        mismatch = set(groups).symmetric_difference(self.feature_names)
        if mismatch:
            message = f"Feature groups must cover the schema exactly. Mismatched columns: {sorted(mismatch)}."
            _LOGGER.error(message)
            raise ValueError(message)

        self._ordered_categorical_map()

    def _ordered_categorical_map(self) -> dict[int, int]:
        """Validate category positions and return their cardinalities in model input order."""
        categories = set(self.categorical_feature_names)
        mappings = self.categorical_mappings if self.categorical_mappings is not None else {}
        if (not isinstance(mappings, dict) or not set(mappings).issubset(categories)
                or any(not isinstance(mapping, dict) for mapping in mappings.values())):
            message = "categorical_mappings must contain label dictionaries for declared categorical features only."
            _LOGGER.error(message)
            raise ValueError(message)

        positions = [i for i, name in enumerate(self.feature_names) if name in categories]
        counts = self.categorical_index_map
        if counts is None and categories == set(mappings):
            # A schema with label mappings alone also defines the cardinalities.
            counts = {i: len(mappings[self.feature_names[i]]) for i in positions}
        if (not isinstance(counts, dict) or any(type(i) is not int for i in counts)
                or set(counts) != set(positions)):
            message = f"categorical_index_map must match the categorical positions in feature_names: {positions}."
            _LOGGER.error(message)
            raise ValueError(message)

        ordered = {}
        for index in positions:
            name = self.feature_names[index]
            count = counts[index]
            if type(count) is not int or count < 1 or (name in mappings and len(mappings[name]) != count):
                message = f"Invalid categorical cardinality for '{name}' at position {index}: {count!r}."
                _LOGGER.error(message)
                raise ValueError(message)
            ordered[index] = count
        return ordered
    
    def to_json(self, directory: Union[str, Path], verbose: bool = True, save_description: bool = True) -> None:
        """
        Saves the schema as 'FeatureSchema.json' to the provided directory. 
        
        Includes the metadata for every embedding source.
        
        Args:
            directory: The directory where the JSON file will be saved.
            verbose: If True, prints a confirmation message upon saving.
            save_description: If True, also saves a summary description of the schema to a .txt file in the same directory.
        """
        # validate path
        dir_path = make_fullpath(directory, make=True, enforce="directory")
        file_path = dir_path / SchemaKeys.SCHEMA_FILENAME
        
        try:
            data = self.to_dict()
            
            # Write to disk
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4)
                
            if verbose:
                _LOGGER.info(f"{self} saved to '{dir_path.name}/{SchemaKeys.SCHEMA_FILENAME}'")
                
        except (OSError, TypeError) as e:
            _LOGGER.error(f"Failed to save FeatureSchema to JSON: {e}")
            raise
        
        # Optionally save a human-readable description
        if save_description:
            self.save_description(directory=dir_path, verbose=verbose)
    
    def to_dict(self) -> dict[str, Any]:
        """
        Converts the schema and its embedding metadata to plain dictionaries.

        Returns:
            dict: Feature tuples and integer category indices in feature order
                are preserved until JSON serialization.
        """
        data = self._asdict()
        if self.categorical_index_map is not None:
            data["categorical_index_map"] = self._ordered_categorical_map()
        if self.embedding_features is not None:
            data["embedding_features"] = self.embedding_features.to_dict()
        return data
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'FeatureSchema':
        """
        Restores feature tuples, integer indices and embedding metadata.
        Categorical positions must match the declared categorical columns.
        They are restored in numeric order even if JSON keys were sorted as text.

        Args:
            data: Schema dictionary from to_dict() or a JSON artifact.

        Returns:
            FeatureSchema: The restored schema with validated feature groups.
        """
        try:
            schema = cls(**prepare_schema_from_json(data))
            schema._validate_feature_groups()
            return schema
        except (TypeError, ValueError, KeyError) as e:
            _LOGGER.error(f"Failed to create FeatureSchema from dict: {e}")
            raise
        
    @classmethod
    def from_json(cls, directory: Union[str, Path], verbose: bool = True) -> 'FeatureSchema':
        """
        Loads a 'FeatureSchema.json' from the provided directory.
        
        Restores feature tuples, integer indices and embedding metadata.
        """
        # validate directory
        dir_path = make_fullpath(directory, enforce="directory")
        file_path = dir_path / SchemaKeys.SCHEMA_FILENAME
        
        if not file_path.exists():
            _LOGGER.error(f"FeatureSchema file not found at '{directory}'")
            raise FileNotFoundError()
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data: dict[str, Any] = json.load(f)
            
            schema = cls.from_dict(data)

            if verbose:
                _LOGGER.info(f"{schema} loaded from '{dir_path.name}/{SchemaKeys.SCHEMA_FILENAME}'")

            return schema

        except (OSError, ValueError, KeyError) as e:
            _LOGGER.error(f"Failed to load FeatureSchema from '{dir_path}': {e}")
            raise
    
    @classmethod
    def from_model_architecture(cls, file_or_dir: Union[str, Path], verbose: bool = True) -> 'FeatureSchema':
        """
        Extracts and loads the FeatureSchema embedded within a model's 'architecture.json' file.

        Args:
            file_or_dir: Path to the JSON file or the directory containing 'architecture.json'.
            verbose: If True, prints a confirmation message upon loading.
        
        Raises:
            KeyError: If the architecture file does not contain a FeatureSchema configuration.
        """
        user_path = make_fullpath(file_or_dir)
        
        # 1. Resolve Path
        if user_path.is_dir():
            json_filename = PytorchModelArchitectureKeys.SAVENAME + ".json"
            target_path = make_fullpath(user_path / json_filename, enforce="file")
        elif user_path.is_file():
            target_path = user_path
        else:
            _LOGGER.error(f"Invalid path: '{file_or_dir}'")
            raise OSError()

        # 2. Load Architecture JSON
        try:
            with open(target_path, 'r', encoding='utf-8') as f:
                arch_data: dict[str, Any] = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            _LOGGER.error(f"Failed to load architecture file from '{target_path}': {e}")
            raise

        # 3. Validate and Extract Schema Dict
        config = arch_data.get(PytorchModelArchitectureKeys.CONFIG, {})
        
        if SchemaKeys.SCHEMA_DICT not in config:
            error_msg = f"The model architecture at '{target_path.name}' does not contain a '{SchemaKeys.SCHEMA_DICT}' key. This model might not use a FeatureSchema."
            _LOGGER.error(error_msg)
            raise KeyError()

        schema = cls.from_dict(config[SchemaKeys.SCHEMA_DICT])
        if verbose:
            _LOGGER.info(f"{schema} extracted from architecture '{target_path.parent.name}/{target_path.name}'")
        return schema

    def _save_helper(self, artifact: tuple[str, ...], directory: Union[str,Path], filename: str, verbose: bool):
        to_save = list(artifact)
        
        # empty check
        if not to_save:
            _LOGGER.warning(f"Skipping save for '{filename}': The feature list is empty.")
            return
        
        save_list_strings(list_strings=to_save,
                          directory=directory,
                          filename=filename,
                          verbose=verbose)

    def save_all_features(self, directory: Union[str,Path], verbose: bool=True):
        """
        Saves all feature names to a text file.

        Args:
            directory: The directory where the file will be saved.
            verbose: If True, prints a confirmation message upon saving.
        """
        self._save_helper(artifact=self.feature_names,
                          directory=directory,
                          filename=DatasetKeys.FEATURE_NAMES,
                          verbose=verbose)
        
    def save_continuous_features(self, directory: Union[str,Path], verbose: bool=True):
        """
        Saves continuous feature names to a text file.

        Args:
            directory: The directory where the file will be saved.
            verbose: If True, prints a confirmation message upon saving.
        """
        self._save_helper(artifact=self.continuous_feature_names,
                          directory=directory,
                          filename=DatasetKeys.CONTINUOUS_NAMES,
                          verbose=verbose)
    
    def save_categorical_features(self, directory: Union[str,Path], verbose: bool=True):
        """
        Saves categorical feature names to a text file.

        Args:
            directory: The directory where the file will be saved.
            verbose: If True, prints a confirmation message upon saving.
        """
        self._save_helper(artifact=self.categorical_feature_names,
                          directory=directory,
                          filename=DatasetKeys.CATEGORICAL_NAMES,
                          verbose=verbose)
        
    def save_embedding_features(self, directory: Union[str,Path], verbose: bool=True):
        """
        Saves all generated column names in model order, including lexical
        features and statistics. The full metadata is saved by to_json().

        Args:
            directory: The directory where the file will be saved.
            verbose: If True, prints a confirmation message upon saving.
        """
        if self.embedding_features is None:
            _LOGGER.warning("No embedding feature names to save.")
            return
        generated = set(self.embedding_features.feature_names)
        self._save_helper(artifact=tuple(name for name in self.feature_names if name in generated),
                          directory=directory,
                          filename=DatasetKeys.EMBEDDING_NAMES,
                          verbose=verbose)
        
    def save_description(self, directory: Union[str, Path], verbose: bool = False) -> None:
        """
        Saves the schema's description to a .txt file.
        
        Args:
            directory: The directory where the file will be saved.
            verbose: If True, prints a confirmation message upon saving.
        """
        dir_path = make_fullpath(directory, make=True, enforce="directory")
        filename = "FeatureSchema-description.txt"
        file_path = dir_path / filename

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(str(self))
            
            if verbose:
                _LOGGER.info(f"Schema description saved to '{dir_path.name}/{filename}'")
        except OSError as e:
            _LOGGER.error(f"Failed to save schema description: {e}")
            raise
        
    def save_artifacts(self, directory: Union[str,Path], verbose: bool=True):
        """
        Saves all column names, each populated feature group and the schema description to text files.
        """
        self.save_all_features(directory=directory, verbose=False)
        if self.continuous_feature_names:
            self.save_continuous_features(directory=directory, verbose=False)
        if self.categorical_feature_names:
            self.save_categorical_features(directory=directory, verbose=False)
        if self.embedding_features is not None:
            self.save_embedding_features(directory=directory, verbose=False)
            
        self.save_description(directory=directory, verbose=False)
        
        if verbose:
            _LOGGER.info(f"All FeatureSchema artifacts saved to directory: '{directory}'")
    
    @property
    def number_of_features(self) -> int:
        """Returns the total number of features defined in the schema."""
        return len(self.feature_names)
    
    @property
    def number_of_continuous_features(self) -> int:
        """Count ordinary continuous features, excluding all generated columns."""
        return len(self.continuous_feature_names)

    @property
    def scalable_indices(self) -> tuple[int, ...]:
        """Return positions to standardize in the full, ordered feature tensor."""
        selected = set(self.continuous_feature_names)
        if self.embedding_features is not None:
            for source in self.embedding_features.values():
                selected.update(source["scale_features"])
        return tuple(index for index, name in enumerate(self.feature_names) if name in selected)

    @property
    def scalable_feature_names(self) -> tuple[str, ...]:
        """
        Return ordinary continuous features and the generated columns explicitly
        listed in each source's scale_features, in model input order.

        An empty tuple means that fitting a feature scaler is unnecessary.
        """
        return tuple(self.feature_names[index] for index in self.scalable_indices)

    @property
    def number_of_categorical_features(self) -> int:
        """Returns the number of categorical features defined in the schema."""
        return len(self.categorical_feature_names)
    
    @property
    def categorical_indices(self) -> tuple[int, ...]:
        """Return categorical positions in the order they appear in feature_names."""
        return tuple(self._ordered_categorical_map())
    
    @property
    def number_of_embedding_features(self) -> int:
        """Count all generated columns, including lexical features and statistics."""
        return len(self.embedding_features.feature_names) if self.embedding_features else 0

    def __repr__(self) -> str:
        """Returns a concise representation of the schema's contents."""
        total = len(self.feature_names)
        cont = len(self.continuous_feature_names)
        cat = len(self.categorical_feature_names)
        index_map = self.categorical_index_map is not None
        cat_map = self.categorical_mappings is not None
        emb = self.number_of_embedding_features
        return (
            f"FeatureSchema(total={total}, continuous={cont}, categorical={cat}, index_map={index_map}, categorical_map={cat_map}, embedding={emb})"
        )

