from typing import Optional, Union
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .._core import get_logger

from ._path_tools import make_fullpath, sanitize_filename


_LOGGER = get_logger("Path Ops")


__all__ = [
    "clean_directory",
    "safe_move",
]


def clean_directory(directory: Union[str, Path], verbose: bool = True) -> None:
    """
    ⚠️  DANGER: DESTRUCTIVE OPERATION ⚠️

    Deletes all files and subdirectories inside the specified directory. It is designed to empty a folder, not delete the folder itself.

    Safety: It skips hidden files and directories (those starting with a period '.'). This works for macOS/Linux hidden files and dot-config folders on Windows.

    Args:
        directory (str | Path): The directory path to clean.
        verbose (bool): If True, prints the name of each top-level item deleted.
    """
    target_dir = make_fullpath(directory, enforce="directory")

    if verbose:
        _LOGGER.warning(f"Starting cleanup of directory: '{target_dir}'")

    for item in target_dir.iterdir():
        # Safety Check: Skip hidden files/dirs
        if item.name.startswith("."):
            continue

        try:
            if item.is_file() or item.is_symlink():
                item.unlink()
                if verbose:
                    print(f"    🗑️  Deleted file: {item.name}")
            elif item.is_dir():
                shutil.rmtree(item)
                if verbose:
                    print(f"    🗑️  Deleted directory: {item.name}")
        except Exception as e:
            _LOGGER.warning(f"Failed to delete item '{item.name}': {e}")
            continue


def safe_move(
    source: Union[str, Path], 
    destination_directory: Union[str, Path], 
    rename: Optional[str] = None, 
    overwrite: bool = False
) -> Path:
    """
    Moves a file or directory to a destination directory with safety checks.

    Features:
    - Supports optional renaming (sanitized automatically).
    - PRESERVES file extensions during renaming (cannot be modified).
    - Prevents accidental overwrites unless explicit.

    Args:
        source (str | Path): The file or directory to move.
        destination_directory (str | Path): The destination DIRECTORY where the item will be moved. It will be created if it does not exist.
        rename (Optional[str]): If provided, the moved item will be renamed to this. Note: For files, the extension is strictly preserved.
        overwrite (bool): If True, overwrites the destination path if it exists.
    
    Returns:
        Path: The new absolute path of the moved item.
    """
    # 1. Validation and Setup
    src_path = make_fullpath(source, make=False)

    dest_dir_path = Path(destination_directory).expanduser().resolve()
    if src_path.is_dir() and dest_dir_path.is_relative_to(src_path):
        _LOGGER.error(f"Cannot move '{src_path}' into itself or its subdirectories.")
        raise ValueError()

    # 2. Determine Target Name
    if rename:
        # Prevent double extensions if the user proactively included it
        if src_path.is_file() and src_path.suffix and rename.lower().endswith(src_path.suffix.lower()):
            rename = rename[:-len(src_path.suffix)]
            
        sanitized_name = sanitize_filename(rename)
        if src_path.is_file():
            # Strict Extension Preservation
            final_name = f"{sanitized_name}{src_path.suffix}"
        else:
            final_name = sanitized_name
    else:
        final_name = src_path.name

    if final_name in (".", ".."):
        _LOGGER.error(f"Invalid destination name: '{final_name}'.")
        raise ValueError()

    final_path = dest_dir_path / final_name
    resolved = final_path.resolve()
    if (resolved == src_path or src_path.is_relative_to(resolved)
            or resolved.is_relative_to(src_path)
            or (final_path.exists() and src_path.samefile(final_path))):
        _LOGGER.error(f"Source and destination overlap: '{src_path}' and '{final_path}'.")
        raise ValueError()

    make_fullpath(dest_dir_path, make=True, enforce="directory")
    if final_path.is_symlink():
        _LOGGER.error(f"Cannot replace a symbolic link: '{final_path}'.")
        raise FileExistsError()

    if final_path.exists():
        if not overwrite:
            _LOGGER.error(f"Destination already exists: '{final_path}'. Use overwrite=True to force.")
            raise FileExistsError()
        if final_path.is_dir() and src_path.is_file():
            _LOGGER.error(f"Cannot overwrite directory '{final_path}' with a file.")
            raise IsADirectoryError()
        if final_path.is_file() and src_path.is_dir():
            _LOGGER.error(f"Cannot overwrite file '{final_path}' with a directory.")
            raise FileExistsError()

    try:
        if final_path.exists():
            _replace_destination(src_path, final_path)
        else:
            shutil.move(str(src_path), str(final_path))
        return final_path
    except Exception:
        _LOGGER.exception(f"Failed to move '{src_path}' to '{final_path}'")
        raise


def _replace_destination(source: Path, destination: Path) -> None:
    """Stage on the destination filesystem before replacing an existing item."""
    with TemporaryDirectory(dir=destination.parent, prefix=".dragon_move_") as directory:
        staged = Path(directory) / "replacement"
        if source.is_file():
            shutil.copy2(source, staged)
            staged.replace(destination)
            source.unlink()
            return

        shutil.copytree(source, staged, symlinks=True)
        # Keep the backup outside the temporary directory until rollback is possible.
        backup = Path(directory).with_suffix(".previous")
        destination.rename(backup)
        try:
            staged.rename(destination)
        except Exception:
            backup.rename(destination)
            raise
        shutil.rmtree(backup)
        shutil.rmtree(source)
