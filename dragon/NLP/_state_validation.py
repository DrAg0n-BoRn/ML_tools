"""Validation for the fitted DragonNLP state stored in joblib files."""

import re
from collections.abc import Generator
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from .._core import get_logger
from ._embedding_source import is_commit

if TYPE_CHECKING:
    from ._dragon_nlp import DragonNLP


_LOGGER = get_logger("NLP Embedder")


def _statistic_names(columns) -> tuple[str, ...]:
    return tuple(
        f"{column}_{suffix}"
        for column in columns
        for suffix in ("char_count", "word_count", "punct_count")
    )


def _fitted_text_widths(state: dict) -> Generator[tuple[str, int, int], None, None]:
    """Yield each fitted group and its lexical and embedding widths in output order."""
    artifacts = state["artifacts"]
    groups = ("concat_text",) if state["config"]["strategy"] == "concat" else state["schema"]["text_columns"]
    for name in groups:
        mode = artifacts["lexical_modes"][name]
        if mode == "svd":
            lexical_width = artifacts["svd_transformers"][name].components_.shape[0]
        elif mode == "tfidf":
            lexical_width = len(artifacts["tf_idf_vectorizers"][name].vocabulary_)
        else:
            lexical_width = 0
        yield name, lexical_width, int(artifacts["embedding_dimensions"][name])


def validate_saved_state(cls: type["DragonNLP"], state: object) -> None:
    """Reject incomplete state or a schema inconsistent with fitted artifacts."""

    if not isinstance(state, dict):
        _LOGGER.error("Invalid DragonNLP state: expected a dictionary.")
        raise ValueError()

    config, artifacts, schema = state.get("config"), state.get("artifacts"), state.get("schema")
    if not isinstance(config, dict) or not isinstance(artifacts, dict) or not isinstance(schema, dict):
        _LOGGER.error("Invalid DragonNLP state: config, artifacts, and schema must be dictionaries.")
        raise ValueError()

    if "embedding_model_name" in config or "embedding_model_fingerprint" not in artifacts:
        message = "Missing encoder identity or legacy DragonNLP configuration. Refit DragonNLP with embedding_model."
        _LOGGER.error(message)
        raise ValueError(message)

    source = config.get("embedding_model")
    fingerprint = artifacts["embedding_model_fingerprint"]
    repo = artifacts.get("embedding_model_repo_id")
    revision = artifacts.get("embedding_model_revision")
    if not isinstance(source, str) or not source.strip():
        message = "embedding_model must be a nonempty string."
        _LOGGER.error(message)
        raise ValueError(message)
    if not isinstance(fingerprint, str) or not re.fullmatch("[0-9a-f]{64}", fingerprint):
        message = "Invalid embedding model fingerprint."
        _LOGGER.error(message)
        raise ValueError(message)
    if "embedding_model_repo_id" not in artifacts or (
        repo is not None and (not isinstance(repo, str) or not repo.strip())
    ):
        message = "Missing or invalid embedding model repository."
        _LOGGER.error(message)
        raise ValueError(message)
    if "embedding_model_revision" not in artifacts or (
        revision is not None and (repo is None or not is_commit(revision))
    ):
        message = "Missing or invalid embedding model revision."
        _LOGGER.error(message)
        raise ValueError(message)

    try:
        requested_components = config["svd_components"]
        cls._validate_svd_components(requested_components)
        cls._validate_columns(schema["text_columns"])
        if not isinstance(schema["feature_names"], (list, tuple)):
            _LOGGER.error("feature_names must be a list or tuple")
            raise ValueError()

        names = tuple(schema["feature_names"])
        if not names or len(set(names)) != len(names) or any(not isinstance(n, str) for n in names):
            _LOGGER.error("feature names must be nonempty and unique")
            raise ValueError()

        if (
            not isinstance(schema["raw_feature_names"], (list, tuple))
            or any(not isinstance(n, str) for n in schema["raw_feature_names"])
            or len(schema["raw_feature_names"]) != len(names)
        ):
            _LOGGER.error("raw feature names have the wrong length")
            raise ValueError()

        if tuple(schema["dtypes"]) != names:
            _LOGGER.error("feature dtypes names do not match the output order")
            raise ValueError()

        pl.DataFrame(schema=schema["dtypes"])

        # Validate scaler artifacts
        statistic_names = _statistic_names(schema["text_columns"])
        statistic_width = len(statistic_names)

        if (
            tuple(schema["raw_feature_names"][:statistic_width]) != statistic_names
            or names[:statistic_width] != statistic_names
        ):
            _LOGGER.error("Statistics feature order does not match the text columns")
            raise ValueError()

        scaling_enabled = config["scale_statistics"]
        if not isinstance(scaling_enabled, bool):
            _LOGGER.error("scale_statistics must be a boolean")
            raise ValueError()

        scaler = artifacts["statistics_scaler"]

        if scaling_enabled:
            if (
                not isinstance(scaler, StandardScaler)
                or not scaler.with_mean # type: ignore
                or not scaler.with_std # type: ignore
                or getattr(scaler, "n_features_in_", None) != statistic_width
            ):
                _LOGGER.error("missing or incompatible fitted statistics scaler")
                raise ValueError()

            for attribute in ("mean_", "var_", "scale_"):
                values = np.asarray(getattr(scaler, attribute))

                if (
                    values.shape != (statistic_width,)
                    or not np.isfinite(values).all()
                ):
                    _LOGGER.error(f"invalid statistics scaler attribute: {attribute}")
                    raise ValueError()

            if np.any(np.asarray(scaler.var_) < 0) or np.any(np.asarray(scaler.scale_) <= 0):
                _LOGGER.error("statistics scaler variance/scale must be nonnegative/positive")
                raise ValueError()

            sample_count = np.asarray(scaler.n_samples_seen_)
            if (
                sample_count.ndim != 0
                or not np.isfinite(sample_count)
                or sample_count.item() <= 0
            ):
                _LOGGER.error("invalid statistics scaler training sample count")
                raise ValueError()

            if any(
                schema["dtypes"][name] != pl.Float32
                for name in statistic_names
            ):
                _LOGGER.error("scaled statistics must have Float32 output dtypes")
                raise ValueError()

        elif scaler is not None:
            _LOGGER.error("scaler should be None when scaling is disabled")
            raise ValueError()

        groups = {"concat_text"} if config["strategy"] == "concat" else set(schema["text_columns"])
        modes, dimensions = artifacts["lexical_modes"], artifacts["embedding_dimensions"]
        vectorizers, svds = artifacts["tf_idf_vectorizers"], artifacts["svd_transformers"]
        if not all(isinstance(item, dict) for item in (modes, dimensions, vectorizers, svds)):
            _LOGGER.error("fitted artifacts must be dictionaries")
            raise ValueError()
        if set(modes) != groups or set(dimensions) != groups:
            _LOGGER.error("fitted text groups do not match the schema")
            raise ValueError()
        if any(mode not in ("disabled", "svd", "tfidf") for mode in modes.values()):
            _LOGGER.error("unknown lexical mode")
            raise ValueError()
        if set(vectorizers) != {name for name, mode in modes.items() if mode != "disabled"}:
            _LOGGER.error("missing or unexpected TF-IDF artifacts")
            raise ValueError()
        if set(svds) != {name for name, mode in modes.items() if mode == "svd"}:
            _LOGGER.error("missing or unexpected SVD artifacts")
            raise ValueError()
        for name in groups:
            cls._positive_integer("embedding dimension", dimensions[name])
            if name in vectorizers:
                vectorizer = vectorizers[name]
                if (
                    not isinstance(vectorizer, TfidfVectorizer)
                    or not hasattr(vectorizer, "vocabulary_")
                    or not hasattr(vectorizer, "idf_")
                ):
                    _LOGGER.error("unfitted TF-IDF artifact")
                    raise ValueError()
                vocabulary_size = len(vectorizer.vocabulary_)
                if modes[name] == "tfidf" and vocabulary_size != 1:
                    _LOGGER.error(f"Saved TF-IDF features for {name!r} require exactly one term. "
                                  "Refit DragonNLP to reduce a larger vocabulary with SVD.")
                    raise ValueError()
                idf = np.asarray(vectorizer.idf_)
                if (
                    vocabulary_size == 0
                    or set(vectorizer.vocabulary_.values()) != set(range(vocabulary_size))
                    or idf.shape != (vocabulary_size,)
                    or not np.isfinite(idf).all()
                ):
                    _LOGGER.error("inconsistent TF-IDF vocabulary or IDF weights")
                    raise ValueError()

            if name in svds:
                if not isinstance(svds[name], TruncatedSVD) or not hasattr(svds[name], "components_"):
                    _LOGGER.error("unfitted SVD artifact")
                    raise ValueError()
                components = np.asarray(svds[name].components_)
                vocabulary_width = len(vectorizers[name].vocabulary_)
                if (
                    components.ndim != 2
                    or not 1 <= components.shape[0] <= min(requested_components, vocabulary_width - 1)
                    or components.shape[0] != svds[name].n_components
                    or components.shape[1] != vocabulary_width
                    or not np.isfinite(components).all()
                ):
                    _LOGGER.error(f"Saved SVD dimensions for {name!r} disagree with the component "
                                  "limit or fitted vocabulary. Refit DragonNLP.")
                    raise ValueError()

        # Reconstruct the schema in the same order as fit_transform().
        expected_raw_names = list(statistic_names)
        expected_dtypes: list[Any] = [pl.Float32] * statistic_width
        float_dtypes = {
            np.dtype("float32"): pl.Float32,
            np.dtype("float64"): pl.Float64,
        }

        for name, lexical_width, embedding_width in _fitted_text_widths(state):
            mode = modes[name]

            # Reject oversized dimensions before allocating feature names.
            if len(expected_raw_names) + lexical_width + embedding_width > len(names):
                _LOGGER.error(f"Feature widths exceed the saved schema for {name!r}.")
                raise ValueError()

            if mode != "disabled":
                lexical_dtype = np.dtype(vectorizers[name].dtype)
                if mode == "svd":
                    lexical_dtype = np.result_type(
                        lexical_dtype, svds[name].components_.dtype
                    )
                    lexical_names = [f"{name}_svd_{i}" for i in range(lexical_width)]
                else:
                    lexical_names = [
                        f"{name}_tfidf_{term}"
                        for term in vectorizers[name].get_feature_names_out()
                    ]

                if lexical_dtype not in float_dtypes:
                    _LOGGER.error(f"Unsupported lexical dtype for {name!r}: {lexical_dtype}.")
                    raise ValueError()
                expected_raw_names.extend(lexical_names)
                expected_dtypes.extend([pl.Float32] * lexical_width)

            expected_raw_names.extend(
                f"{name}_emb_{i}" for i in range(embedding_width)
            )
            expected_dtypes.extend([pl.Float32] * embedding_width)

        if tuple(schema["raw_feature_names"]) != tuple(expected_raw_names):
            _LOGGER.error("Raw feature names or order do not match the fitted artifacts.")
            raise ValueError()

        expected_names = cls._unique_feature_names(expected_raw_names)
        if names != expected_names:
            _LOGGER.error("Feature names do not match the reconstructed unique names.")
            raise ValueError()

        expected_schema = dict(zip(expected_names, expected_dtypes, strict=True))
        if not isinstance(schema["dtypes"], dict) or schema["dtypes"] != expected_schema:
            _LOGGER.error("Feature dtypes do not match the fitted artifacts.")
            raise ValueError()

    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        _LOGGER.error(f"Incomplete or invalid DragonNLP fitted state: {exc}")
        raise ValueError() from exc
