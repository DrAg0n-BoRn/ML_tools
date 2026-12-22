"""Resolve external embedding models without persisting extracted files."""

import json
import re
import stat
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .._core import get_logger

_LOGGER = get_logger("NLP Embedder")


def normalize_embedding_model(source: str | Path) -> str:
    """Preserve Hub IDs and resolve local sources once, including missing explicit paths."""
    if not isinstance(source, (str, Path)):
        _LOGGER.error("embedding_model must be a string or Path.")
        raise TypeError()
    if isinstance(source, str) and not source.strip():
        _LOGGER.error("embedding_model must be nonempty.")
        raise ValueError()

    path = Path(source).expanduser()
    if (isinstance(source, Path) or path.is_absolute() or source.startswith(("./", "../", "~"))
            or source.endswith(("/", "\\")) or path.suffix.lower() == ".zip" or path.exists()):
        return str(path.resolve())
    return source


def _extract_model(archive: ZipFile, directory: Path) -> Path:
    """Inspect all entries before writing and extract exactly one model to a private directory."""
    files = {}
    seen = set()
    entries = archive.infolist()
    if len(entries) > 10_000 or sum(entry.file_size for entry in entries) > 32 * 1024**3:
        message = "Model ZIP exceeds 10,000 entries or 32 GiB of uncompressed data."
        _LOGGER.error(message)
        raise ValueError(message)

    for entry in entries:
        name = entry.filename
        parts = name.removesuffix("/").split("/")
        kind = stat.S_IFMT(entry.external_attr >> 16)
        if (entry.orig_filename != name or "\\" in name or ":" in name
                or any(part in ("", ".", "..") for part in parts)
                or kind not in (0, stat.S_IFREG, stat.S_IFDIR) or entry.flag_bits & 1):
            message = f"Unsafe or encrypted model ZIP entry: {name!r}."
            _LOGGER.error(message)
            raise ValueError(message)
        key = name.removesuffix("/").casefold()
        if key in seen:
            message = f"Duplicate model ZIP entry: {name!r}."
            _LOGGER.error(message)
            raise ValueError(message)
        seen.add(key)
        if not entry.is_dir() and parts[0] != "__MACOSX":
            files[Path(*parts)] = entry

    # A SentenceTransformer can contain several modules with their own weights.
    roots = {path.parent for path in files if path.name == "modules.json"}
    if len(roots) != 1:
        message = f"Expected exactly one SentenceTransformer modules.json in the ZIP, found {len(roots)}."
        _LOGGER.error(message)
        raise ValueError(message)
    root = roots.pop()
    manifest = files[root / "modules.json"]
    if manifest.file_size > 4 * 1024**2:
        message = "Model ZIP modules.json exceeds 4 MiB."
        _LOGGER.error(message)
        raise ValueError(message)
    _validate_modules(archive.read(manifest))
    for path, entry in files.items():
        if path.is_relative_to(root):
            target = directory / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as src, target.open("xb") as dst:
                copyfileobj(src, dst, length=1024 * 1024)
    return directory


def _validate_modules(content: bytes) -> None:
    """Require a SentenceTransformer pipeline and relative module directories."""
    modules = json.loads(content)
    if not isinstance(modules, list) or not modules:
        message = "Expected a nonempty module list in modules.json."
        _LOGGER.error(message)
        raise ValueError(message)
    for module in modules:
        subdir = module.get("path") if isinstance(module, dict) else None
        if (not isinstance(subdir, str) or Path(subdir).is_absolute() or ".." in Path(subdir).parts
                or "\\" in subdir or ":" in subdir):
            message = f"Invalid path in modules.json: {subdir!r}."
            _LOGGER.error(message)
            raise ValueError(message)


def hub_revision(repo: str, revision: str | None) -> str | None:
    """Check the Hub manifest before downloading weights and pin its resolved snapshot."""
    from sentence_transformers.util import load_file_path

    manifest = load_file_path(repo, "modules.json", revision=revision)
    if manifest is None:
        message = f"Expected a SentenceTransformer repository with modules.json at '{repo}'."
        _LOGGER.error(message)
        raise ValueError(message)
    path = Path(manifest)
    _validate_modules(path.read_bytes())
    commit = path.parent.name
    return commit if is_commit(commit) else revision


@contextmanager
def embedding_directory(source: str) -> Generator[Path | None, None, None]:
    """Yield a local directory for initialization or None for a Hub identifier."""
    path = Path(source)
    if not path.is_absolute():
        yield None
    elif path.is_dir():
        manifest = path / "modules.json"
        if not manifest.is_file():
            message = f"Expected a SentenceTransformer directory with modules.json at '{path}'."
            _LOGGER.error(message)
            raise ValueError(message)
        _validate_modules(manifest.read_bytes())
        yield path
    elif not path.exists():
        message = f"Embedding model not found at '{path}'. Supply embedding_model to load()."
        _LOGGER.error(message)
        raise FileNotFoundError(message)
    elif not path.is_file() or path.suffix.lower() != ".zip":
        message = f"Expected an embedding model directory or ZIP archive, got '{path}'."
        _LOGGER.error(message)
        raise NotADirectoryError(message)
    else:
        with TemporaryDirectory(prefix="dragon-nlp-") as temporary:
            with ZipFile(path) as archive:
                directory = _extract_model(archive, Path(temporary))
            yield directory


def model_origin(directory: Path) -> tuple[str | None, str | None]:
    """Read optional download provenance. Model identity is checked independently."""
    path = directory / "MODEL_SOURCE.json"
    if not path.is_file():
        return None, None
    with path.open(encoding="utf-8") as stream:
        info = json.load(stream)
    if not isinstance(info, dict):
        message = "Expected a dictionary in MODEL_SOURCE.json."
        _LOGGER.error(message)
        raise ValueError(message)
    repo = info.get("repo_id")
    revision = info.get("revision")
    if not isinstance(repo, str) or not repo.strip():
        return None, None
    return repo, revision if is_commit(revision) else None


def is_commit(value: object) -> bool:
    """Only pin full Hugging Face commit IDs."""
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{40}", value) is not None
