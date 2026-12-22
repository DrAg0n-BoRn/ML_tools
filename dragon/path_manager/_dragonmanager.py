import builtins
import sys
from pathlib import Path

from .._core import get_logger

from ._path_tools import make_fullpath, sanitize_filename


_LOGGER = get_logger("Path Manager")


__all__ = [
    "DragonPathManager"
]


class DragonPathManager:
    """
    Registers absolute project paths with attribute and dictionary access.

    The default ROOT is the working directory at initialization. In a notebook,
    this is the kernel's working directory, which may differ from the directory
    containing the notebook. Use root_directory for a specific workspace or
    anchor_file=__file__ for resources relative to a Python module.

    Registered paths stay fixed when the working directory changes. Use
    PM.ROOT / "name" when registering additional paths relative to ROOT.
    """
    def __init__(
        self,
        anchor_file: str | Path | None = None,
        base_directories: list[str] | None = None,
        strict_to_root: bool = True,
        root_directory: str | Path | None = None
    ):
        """
        Sets ROOT and registers optional subdirectories without creating them.
        Call make_dirs() to create the registered directories.

        Args:
            anchor_file (str | Path | None): Use the file's parent as ROOT. Pass
                __file__ in a module such as paths.py, including in PyInstaller
                and Nuitka applications. Bundled modules may have virtual paths.
            base_directories (list[str] | None): Subdirectory names to sanitize
                and register under ROOT.
            strict_to_root (bool): If True, reject paths outside ROOT.
            root_directory (str | Path | None): Existing directory to use as ROOT.
                Omit both root_directory and anchor_file to use Path.cwd().

        Raises:
            ValueError: Both anchor_file and root_directory were supplied.
            FileNotFoundError: The specified root_directory does not exist.
            TypeError: The specified root_directory is a file.
        """
        if anchor_file is not None and root_directory is not None:
            _LOGGER.error("Provide either anchor_file or root_directory. Omit both to use the working directory.")
            raise ValueError()

        if anchor_file is not None:
            root = Path(anchor_file).expanduser().resolve().parent
        elif root_directory is not None:
            root = make_fullpath(root_directory, enforce="directory")
        else:
            root = Path.cwd().resolve()

        self._bundle_root = self._get_bundle_root()
        self._is_bundled = self._bundle_root is not None
        self._paths: dict[str, Path] = {}
        self._strict_to_root = strict_to_root
        self.ROOT = root

        # Register all the base directories
        if base_directories:
            for dir_name in base_directories:
                sanitized_dir_name = self._sanitize_key(dir_name)
                self._check_underscore_key(sanitized_dir_name)
                setattr(self, sanitized_dir_name, root / sanitized_dir_name)
        
        # Signal that initialization is complete.
        self._initialized = True
    
    def _get_bundle_root(self) -> Path | None:
        """Locates bundled resources for make_dirs() independently of the project's ROOT."""
        bundle_root = getattr(sys, "_MEIPASS", None)
        if getattr(sys, "frozen", False) and bundle_root is not None:
            return Path(bundle_root).resolve()

        bundle_root = getattr(builtins, "__nuitka_binary_dir", None)
        if bundle_root is None:
            bundle_root = getattr(sys, "__nuitka_binary_dir", None)
        return Path(bundle_root).resolve() if bundle_root is not None else None
        
    def _check_underscore_key(self, key: str) -> None:
        if key.startswith("_"):
            _LOGGER.error(f"Path key '{key}' cannot start with underscores.")
            raise ValueError()

    def update(self, new_paths: dict[str, str | Path]) -> None:
        """
        Adds new paths in the manager.

        Args:
            new_paths (dict[str, Union[str, Path]]): A dictionary where keys are
                                    the identifiers and values are the
                                    Path objects to store.
        """
        # Pre-check
        for key in new_paths:
            sanitized_key = self._sanitize_key(key)
            self._check_underscore_key(sanitized_key)
            if hasattr(self, sanitized_key):
                _LOGGER.error(f"Cannot add path for key '{sanitized_key}' ({key}): an attribute with this name already exists.")
                raise KeyError()
        
        # If no conflicts, add new paths
        for key, value in new_paths.items():
            setattr(self, key, value)

    def _sanitize_key(self, key: str):
        base_sanitized = sanitize_filename(key)
        return base_sanitized.replace("-", "_").replace(".", "_")
        
    def make_dirs(self, 
                  keys: list[str] | None = None, 
                  verbose: bool = False) -> None:
        """
        Creates directory structures for registered paths in writable locations.

        This method identifies paths that are directories (no file suffix) and creates them on the filesystem.

        PyInstaller and Nuitka applications skip paths inside the bundle.
        An external ROOT can still be used for writable output directories.

        Args:
            keys (Optional[List[str]]): If provided, only the directories
                                        corresponding to these keys will be
                                        created. If None (default), all
                                        registered directory paths are used.
            verbose (bool): If True, prints a message for each action.
        """
        path_items = []
        if keys:
            for key in keys:
                if key in self._paths:
                    path_items.append((key, self._paths[key]))
                elif verbose:
                    _LOGGER.warning(f"Key '{key}' not found in DragonPathManager, skipping.")
        else:
            path_items = self._paths.items()

        for key, path in path_items:
            if path.suffix:  # It's a file, not a directory
                continue

            if self._bundle_root is not None and path.resolve().is_relative_to(self._bundle_root):
                if verbose:
                    _LOGGER.warning(f"Skipping internal directory '{key}' in bundled app (read-only).")
                continue

            if verbose:
                _LOGGER.info(f"📁 Ensuring directory exists for key '{key}': {path}")

            path.mkdir(parents=True, exist_ok=True)
            
    def status(self) -> None:
        """
        Checks the status of all registered paths on the filesystem and prints a formatted report.
        """
        # 1. Gather Data and determine max widths
        rows = []
        max_key_len = len("Key")  # Start with header width
        
        # Sort by key for readability
        for key, path in sorted(self.items()):
            if path.is_dir():
                stat_msg = "📁 Directory"
            elif path.is_file():
                stat_msg = "📄 File"
            elif not path.exists():
                stat_msg = "❌ Not Found"
            else:
                stat_msg = "❓ Unknown"
            
            rows.append((key, stat_msg, str(path)))
            max_key_len = max(max_key_len, len(key))

        # 2. Print Header
        mode_icon = "📦"
        mode_text = "Bundled Mode" if self._is_bundled else "Standard Mode"
        
        print(f"\n{'-'*80}")
        print(" 🐉 DragonPathManager Status Report")
        print(f"    Context: {mode_icon} {mode_text}")
        print(f"    Root:    {self.ROOT}")
        print(f"{'-'*80}")

        # 3. Print Table Header
        # {variable:<width} aligns text to the left within the padding
        print(f" {'Key':<{max_key_len}} | {'Status':<12} | Path")
        print(f" {'-'*max_key_len} | {'-'*12} | {'-'*40}")

        # 4. Print Rows
        for key, stat, p_str in rows:
            print(f" {key:<{max_key_len}} | {stat:<12} | {p_str}")
        
        print(f"{'-'*80}\n")

    def __repr__(self) -> str:
        """Provides a string representation of the stored paths."""
        path_list = "\n".join(f"  '{k}': '{v}'" for k, v in self._paths.items())
        return f"DragonPathManager(\n{path_list}\n)"
    
    # --- Dictionary-Style Methods ---
    def __getitem__(self, key: str) -> Path:
        """Allows dictionary-style getting, e.g., PM['my_key']"""
        return self.__getattr__(key)

    def __setitem__(self, key: str, value: str | Path):
        """Allows dictionary-style setting, e.g., PM['my_key'] = path"""
        setattr(self, key, value)

    def __contains__(self, key: str) -> bool:
        """Allows checking for a key's existence, e.g., if 'my_key' in PM"""
        sanitized_key = self._sanitize_key(key)
        true_false = sanitized_key in self._paths
        return true_false
    
    def __iter__(self):
        """Allows direct iteration over the registered path keys."""
        return iter(self._paths)

    def __len__(self) -> int:
        """Allows getting the number of paths, e.g., len(PM)"""
        return len(self._paths)

    def keys(self):
        """Returns all registered path keys."""
        return self._paths.keys()

    def values(self):
        """Returns all registered Path objects."""
        return self._paths.values()

    def items(self):
        """Returns all registered (key, Path) pairs."""
        return self._paths.items()
    
    def __getattr__(self, name: str) -> Path:
        """
        Allows attribute-style access to paths, e.g., PM.data.
        """
        # Block access to private attributes
        if name.startswith('_'):
            # Prevent log spam when debuggers/IDEs inspect magic methods
            if not (name.startswith('__') and name.endswith('__')):
                _LOGGER.error(f"Access to private attribute '{name}' is not allowed, remove leading underscore.")
            raise AttributeError()
        
        sanitized_name = self._sanitize_key(name)
        
        try:
            # Look for the key in our internal dictionary
            return self._paths[sanitized_name]
        except KeyError:
            # If not found, raise an AttributeError
            _LOGGER.error(f"'{type(self).__name__}' object has no attribute or path key '{sanitized_name}'")
            raise AttributeError()
    
    def __setattr__(self, name: str, value: str | Path | bool | dict | int | tuple | None):
        """Allows attribute-style setting of paths, e.g., PM.data = 'path/to/data'."""
        # Check for internal attributes, which are set directly on the object.
        if name.startswith('_'):
            # This check prevents setting new private attributes after __init__ is done.
            is_initialized = self.__dict__.get('_initialized', False)
            if is_initialized:
                _LOGGER.error(f"Cannot set private attribute '{name}' after initialization.")
                raise AttributeError()
            super().__setattr__(name, value)
            return

        # Sanitize the key for the public path.
        sanitized_name = self._sanitize_key(name)
        self._check_underscore_key(sanitized_name)

        ### Prevent overwriting existing methods adn paths (e.g., PM.status = 'foo').
        # This check looks at the class, not the instance therefore won't trigger __getattr__.
        if hasattr(self.__class__, sanitized_name):
            _LOGGER.error(f"Cannot overwrite existing attribute or method '{sanitized_name}' ({name}).")
            raise AttributeError()
        
        # Prevent overwriting already registered paths.
        if sanitized_name in self._paths:
            _LOGGER.error(f"Cannot overwrite existing path for key '{sanitized_name}' ({name}).")
            raise AttributeError()
        
        if not isinstance(value, (str, Path)):
            _LOGGER.error(f"Cannot assign type '{type(value).__name__}' to a path. Must be str or Path.")
            raise TypeError()
        
        # Resolve the new path
        new_path = Path(value).expanduser().resolve() # handles symlinks and relative paths

        if self._strict_to_root and sanitized_name != "ROOT" and not new_path.is_relative_to(self.ROOT):
            _LOGGER.error(f"Strict Mode Violation: '{name}' ({new_path}) is outside ROOT ({self.ROOT})")
            raise ValueError()

        # Store absolute Path.
        self._paths[sanitized_name] = new_path

    def __dir__(self) -> list[str]:
        """
        Enables autocomplete in IDEs and REPLs for dynamically registered paths.
        """
        # Get standard class and instance attributes
        attrs = set(super().__dir__())
        
        # Add dynamic path keys if the dictionary has been initialized
        if hasattr(self, '_paths'):
            attrs.update(self._paths.keys())
            
        return sorted(attrs)
    
    def __delitem__(self, key: str) -> None:
        """Prevents dictionary-style deletion of paths."""
        _LOGGER.error(f"Deletion of registered paths is not allowed (attempted to delete '{key}').")
        raise TypeError()

    def __delattr__(self, name: str) -> None:
        """Prevents attribute-style deletion of paths."""
        if name in self.__dict__ or name.startswith('_'):
            _LOGGER.error(f"Deletion of internal attributes is strictly prohibited ('{name}').")
            raise AttributeError()
            
        sanitized_name = self._sanitize_key(name)
        if sanitized_name in self._paths:
            _LOGGER.error(f"Deletion of registered paths is not allowed (attempted to delete '{sanitized_name}').")
            raise AttributeError()
            
        super().__delattr__(name)
