import joblib
from joblib.externals.loky.process_executor import TerminatedWorkerError
from typing import Any, Union, TypeVar, get_origin, Type, Optional
from pathlib import Path

from ..path_manager import make_fullpath, sanitize_filename
from .._core import get_logger
from .._helpers import atomic_output
from .._helpers._filenames import _validate_filename


_LOGGER = get_logger("SERDE")


__all__ = [
    "serialize_object_filename",
    "serialize_object",
    "deserialize_object",
]


# Base types that have a generic `type()` log.
_SIMPLE_TYPES = (list, dict, tuple, set, str, int, float, bool)


def serialize_object_filename(obj: Any, save_dir: Union[str,Path], filename: str, verbose: bool=True, raise_on_error: bool=False) -> None:
    """
    Serializes a Python object using joblib; suitable for Python built-ins, numpy, and pandas.

    Parameters:
        obj (Any) : The Python object to serialize.
        save_dir (str | Path) : Directory path where the serialized object will be saved.
        filename (str) : Base name without dots, optionally followed by '.joblib'.
        raise_on_error (bool) : If True, re-raises write errors. Invalid names always raise ValueError.
    """
    _validate_filename(filename, ".joblib")
    if obj is None:
        _LOGGER.warning(f"Attempted to serialize a None object. Skipping save for '{filename}'.")
        return
    
    try:
        full_path = Path(save_dir) / sanitize_filename(filename)
    except (IOError, OSError, TypeError) as e:
        _LOGGER.error(f"Failed to construct save path from dir='{save_dir}' and filename='{filename}'. Error: {e}")
        if raise_on_error:
            raise e
        return None
    
    # call serialize_object with the fully constructed path.
    serialize_object(obj=obj,
                     file_path=full_path,
                     verbose=verbose,
                     raise_on_error=raise_on_error)


def serialize_object(obj: Any, file_path: Path, verbose: bool = True, raise_on_error: bool = False) -> None:
    """
    Serializes a Python object using joblib to a specific file path.

    Suitable for Python built-ins, numpy, and pandas.

    Parameters:
        obj (Any) : The Python object to serialize.
        file_path (Path) : The full file path. Only the optional '.joblib' extension
                           may contain a dot in the filename. Parent directories may contain dots.
        raise_on_error (bool) : If True, re-raises write errors. Invalid names always raise ValueError.
    """
    file_path = Path(file_path)
    _validate_filename(file_path.name, ".joblib")
    if obj is None:
        _LOGGER.warning(f"Attempted to serialize a None object. Skipping save for '{file_path}'.")
        return
    
    _write_joblib(obj, file_path.with_suffix(".joblib"), verbose=verbose, raise_on_error=raise_on_error)


def _write_joblib(obj: Any, file_path: Path, *, verbose: bool, raise_on_error: bool) -> None:
    """Write to a validated destination without applying filename rules to the temporary file."""
    try:
        make_fullpath(file_path.parent, make=True, enforce="directory")
        with atomic_output(file_path, overwrite=True, suffix=".joblib") as temporary:
            joblib.dump(obj, temporary)

    except (IOError, OSError, TypeError, TerminatedWorkerError) as e:
        _LOGGER.error(f"Failed to serialize object of type '{type(obj)}' to '{file_path}'. Error: {e}")
        if raise_on_error:
            raise e
        return None
    else:
        if verbose:
            if type(obj) in _SIMPLE_TYPES:
                _LOGGER.info(f"Object of type '{type(obj)}' saved to '{file_path}'")
            else:
                _LOGGER.info(f"Object '{obj}' saved to '{file_path}'")

        return None


# Define a TypeVar to link the expected type to the return type of deserialization
T = TypeVar('T')

def deserialize_object(
    filepath: Union[str, Path],
    expected_type: Optional[Type[T]] = None,
    verbose: bool = True,
    ) -> T:
    """
    Loads a serialized object from a .joblib file.

    Parameters:
        filepath (str | Path): Full path to the serialized .joblib file.
        expected_type (Type[T] | None): The expected type of the object.
            If provided, the function raises a TypeError if the loaded object
            is not an instance of this type. It correctly handles generics
            like `list[str]` by checking the base type (e.g., `list`).
            Defaults to None, which skips the type check.
        verbose (bool): If True, logs success messages.

    Returns:
        (Any): The deserialized Python object, which will match the `expected_type` if provided.
    """
    true_filepath = make_fullpath(filepath, enforce="file")
    
    try:
        obj = joblib.load(true_filepath)
    except (IOError, OSError, EOFError, TypeError, ValueError) as e:
        _LOGGER.error(f"Failed to deserialize object from '{true_filepath}'.")
        raise e
    else:
        # --- Type Validation Step ---
        if expected_type:
            # get_origin handles generics (e.g., list[str] -> list)
            # If it's not a generic, get_origin returns None, so we use the type itself.
            type_to_check = get_origin(expected_type) or expected_type
            
            # Can't do an isinstance check on 'Any', skip it.
            if type_to_check is not Any and not isinstance(obj, type_to_check):
                error_msg = (
                    f"Type mismatch: Expected an instance of '{expected_type}', but found '{type(obj)}' in '{true_filepath}'."
                )
                _LOGGER.error(error_msg)
                raise TypeError()
        
        if verbose:
            # log special objects
            if type(obj) in _SIMPLE_TYPES:
                _LOGGER.info(f"Loaded object of type '{type(obj)}' from '{true_filepath}'.")
            else:
                _LOGGER.info(f"Loaded object '{obj}' from '{true_filepath}'.")
        
        return obj # type: ignore
